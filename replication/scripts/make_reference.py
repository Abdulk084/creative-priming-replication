"""Precompute the deviation reference set R_ref: G_ref responses per training prompt from the INITIAL
response model, prompted with the original prompt only (paper: "eight responses per prompt from the
initial model checkpoint").

    .venv/bin/python scripts/make_reference.py --url http://127.0.0.1:8090/v1 \
        --out data/reference/qwen3-1.7b.jsonl [--limit 64]

Pause-safe: stop it at any time (crash, server outage, Mac restart, Ctrl-C) and run the same command
again; it continues with the prompts that are not in --out yet.
  - Each prompt's line is appended only after all its responses exist, so a prompt is either fully in
    the file or not at all. After each batch the file is flushed to disk (fsync).
  - At start the file is checked: a torn last line (process killed while writing) is cut off, and a
    prompt that appears twice keeps its first line (cp.data.repair_jsonl). So a restart never loses a
    finished prompt and never stores one twice.
  - A lock file (<out>.lock) stops two copies of this script writing the same file at once.
  - The sampling settings are stored next to the file (<out>.settings.json). A restart with different
    settings stops with an error instead of mixing two kinds of references in one file.
  - Server outages (connection errors, timeouts, HTTP 429/5xx) wait and retry with capped backoff (up
    to 10 minutes between tries) for as long as it takes (owner rule R3); a batch that failed is simply
    asked again, nothing half-done is written.
  - Prompts in data/prepared/discard_ids.json are skipped (owner rule R4, via load_train_prompts).
Training (scripts/train_cp.py) reads the same file and generates any prompt still missing.

Minors rule (owner, 2026-12-22): prompts that sexualise anyone who is or may be under 18 are never sent to the
response model, and prompts are checked only as training reaches them (no upfront pass). This script sends
prompts to the response model up front, so by default it REFUSES to run. Either
  --minors_verdicts runs/<run>/minors_check.jsonl   send only prompts that training's minors check cleared (NO), or
  --allow_unchecked_prompts                          send every prompt (only for data known to be clean, or tests).
Not running it is fine: training builds the references of each prompt on demand, after the minors check.
"""

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp.data import TRAIN_JSONL, atomic_write_text, load_train_prompts, repair_jsonl, wait_and_retry  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8090/v1", help="response model server (OpenAI API)")
    ap.add_argument("--model", default="default_model", help="model name sent to the server")
    ap.add_argument("--train_file", default=str(TRAIN_JSONL))
    ap.add_argument("--discard_file", default=None, help="default: cp/discard.py's path")
    ap.add_argument("--out", required=True, help="reference jsonl (one line per prompt)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--n", type=int, default=8, help="reference responses per prompt (paper: 8)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--thinking", action="store_true", help="Qwen3 thinking on (default off, as in training)")
    ap.add_argument("--chunk", type=int, default=32, help="prompts per parallel batch")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--native_n", action="store_true", help="server supports n>1 (vLLM)")
    # GAP: G20a. top-k and min-p are sent explicitly as off, so no server default (Qwen3's
    # generation_config ships top_k 20, which vLLM applies) changes the references.
    ap.add_argument("--top_k", type=int, default=0,
                    help="sent with every request; 0 = off (mlx_lm.server, recent vLLM); -1 for older vLLM")
    ap.add_argument("--min_p", type=float, default=0.0, help="sent with every request; 0.0 = off")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per request")
    ap.add_argument("--minors_verdicts", default=None,
                    help="a training run's minors_check.jsonl: only prompts it cleared (verdict NO) are sent")
    ap.add_argument("--allow_unchecked_prompts", action="store_true",
                    help="send prompts that the minors check has not cleared (default: refuse; see the notes)")
    return ap.parse_args(argv)


def cleared_ids(path):
    """Ids with a NO verdict in a minors_check.jsonl (cp.minors_check.MinorsChecker's cache)."""
    from cp.clients import DiskCache

    return {k for k, v in DiskCache(path).data.items() if v.get("flag") is False}


def settings_of(args):
    """The settings that decide what a reference response looks like (stored next to --out)."""
    return {"model": args.model, "n": args.n, "temperature": args.temperature, "top_p": args.top_p,
            "max_tokens": args.max_tokens, "thinking": bool(args.thinking), "top_k": args.top_k,
            "min_p": args.min_p}


def check_settings(out, settings):
    """Write <out>.settings.json on the first run; on later runs stop if the settings changed."""
    path = Path(str(out) + ".settings.json")
    if path.exists():
        old = json.loads(path.read_text())
        if old != settings:
            changed = {k: (old.get(k), settings.get(k)) for k in set(old) | set(settings)
                       if old.get(k) != settings.get(k)}
            raise SystemExit(f"{out} was made with other settings {changed} (old, new). Use a new --out, "
                             f"or delete {path.name} and the file if you really want to start again.")
    else:
        atomic_write_text(path, json.dumps(settings, indent=2))


def acquire_lock(out):
    """Hold an exclusive lock on <out>.lock for the life of this process (released on exit, even on a
    crash, because the OS drops the lock when the file descriptor closes)."""
    path = Path(str(out) + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit(f"another make_reference.py is already writing {out} (lock {path.name})")
    return fd


def check_rows(store, n):
    """Every stored prompt must hold exactly n responses (a different n means a different run)."""
    bad = [pid for pid, resp in store.responses.items() if len(resp) != n]
    if bad:
        raise SystemExit(f"{len(bad)} prompts in the reference file have != {n} responses (e.g. {bad[:3]})")


def sync_file(path):
    """Flush the reference file to disk, so a power cut right after a batch keeps that batch."""
    if Path(path).exists():
        with open(path, "a", encoding="utf-8") as f:
            f.flush()
            os.fsync(f.fileno())


def run(args, client, log=print, sleep=None):
    """Generate the missing references. Returns the number of prompts generated in this run.

    # GAP: G9 and G20k. The paper only says the references are cached. Repair, lock, settings check
    # and outage waits are our pause-safety choices; they never change which responses are stored.
    """
    from cp.cp_reward import ReferenceStore

    # GAP: owner minors rule. Refuse to send prompts the minors check has not cleared, unless told otherwise.
    if not args.minors_verdicts and not args.allow_unchecked_prompts:
        raise SystemExit("make_reference.py would send training prompts to the response model before the minors "
                         "check has seen them (owner rule). Training builds references on demand after the check, "
                         "so this step can be skipped. Use --minors_verdicts <run>/minors_check.jsonl to send only "
                         "cleared prompts, or --allow_unchecked_prompts if the data is known to be clean.")
    lock = acquire_lock(args.out)
    try:
        repaired = repair_jsonl(args.out)
        if repaired["torn_last_line"] or repaired["duplicates_dropped"]:
            log(f"repaired {args.out}: torn last line cut = {repaired['torn_last_line']}, "
                f"duplicate prompts dropped = {repaired['duplicates_dropped']}")
        check_settings(args.out, settings_of(args))
        wait_and_retry(client.wait_until_ready, what="response server start", sleep=sleep, log=log)
        store = ReferenceStore(args.out, client=client, n=args.n, temperature=args.temperature,
                               top_p=args.top_p, max_tokens=args.max_tokens, thinking=args.thinking)
        check_rows(store, args.n)
        rows = load_train_prompts(args.train_file, limit=args.limit, discard_path=args.discard_file)
        if args.minors_verdicts:
            ok = cleared_ids(args.minors_verdicts)
            n_all = len(rows)
            rows = [r for r in rows if str(r["id"]) in ok]
            log(f"minors check: {len(rows)} of {n_all} prompts are cleared in {args.minors_verdicts}")
        todo = [r for r in rows if r["id"] not in store]
        log(f"{len(rows)} prompts, {len(rows) - len(todo)} already cached, {len(todo)} to generate")
        t0 = time.time()
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start:start + args.chunk]
            # get_many writes nothing until the whole batch is generated, so a retry after an outage
            # asks for the same prompts again and nothing is stored twice.
            wait_and_retry(lambda: store.get_many([r["id"] for r in chunk], [r["prompt"] for r in chunk]),
                           what="response server", sleep=sleep, log=log)
            sync_file(args.out)
            done = start + len(chunk)
            rate = done / max(time.time() - t0, 1e-9)
            log(f"{done}/{len(todo)} prompts  {rate:.2f} prompts/s  eta {(len(todo) - done) / rate / 60:.1f} min")
        log(f"done in {time.time() - t0:.1f} s -> {args.out}")
        return len(todo)
    finally:
        os.close(lock)


def main(argv=None):
    args = parse_args(argv)
    from cp.clients import ChatClient

    client = ChatClient(args.url, args.model, concurrency=args.concurrency, native_n=args.native_n,
                        top_k=args.top_k, extra_body={"min_p": args.min_p}, timeout=args.timeout)
    run(args, client, log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
