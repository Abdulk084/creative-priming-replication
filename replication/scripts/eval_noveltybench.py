"""Evaluate one method on NoveltyBench and compute every metric of the paper's Table 1.

Methods:
  direct   the response model answers the original prompt (the paper's "Qwen3-8B (Reference)" row; its
           run directory is also the REFERENCE for every other method: deviation is measured against its
           responses and its mean judge score per prompt is the quality threshold).
  primer   a primer model writes a primer, the response model answers T(X, primer); 1 response per primer
           (paper: "64 primers are generated, each separately used as input for 1 response"). The primer
           model is either a server (--primer_backend openai: the untrained base model, or a trained
           checkpoint served by mlx_lm.server / vLLM) or a local HF checkpoint / LoRA adapter
           (--primer_backend hf --primer_path runs/cp/final).
Any OpenAI-compatible response model can be used (--response_url / --response_model).

Stages (each cached in --run_dir, so an interrupted run resumes; re-running skips finished prompts):
  gen      generations.jsonl          primers and responses (thinking on, stripped; paper eval settings)
  judge    judge.jsonl                eval judge: universal + prompt-specific components -> quality 0..100
  embed    emb/<id>.npy               jina-embeddings-v5-text-small
  cluster  clusters.jsonl             NoveltyBench greedy partition (deberta similarity classifier)
  metrics  metrics_per_prompt.jsonl, summary.json, table1.md
Crash safety (pause-safe resume, for the job queue scripts/run_queue.sh): each jsonl cache line is flushed to the
disk as it is written; a line cut off by a crash (the last line, half written) is removed when the stage starts
again, so that prompt is simply done again; emb/<id>.npy files are written to a temporary name and renamed, and an
unreadable or wrong-sized one is redone; summary.json, table1.md and metrics_per_prompt.jsonl are replaced in one
rename. A killed run therefore resumes with the same command at prompt granularity (at most one chunk of
--prompts_per_chunk prompts is redone; for the judge stage that is at most 4 x 64 paid answers).

Our choices where the paper is silent (see gaps/GAPS.md):
  G20b  primer sampling: temperature 1.0, top-p 1.0, thinking off, max 512 tokens, top-k 0 (off) sent
        explicitly (--primer_top_k; use -1 for a vLLM version that rejects 0).
  G11   primer template: gaps/primer_templates/template_01.txt only (the published one).
  G20h  a judgment that still fails after 2 retries at temperature 0.7 scores quality 0: it stays in the
        quality mean (method and reference threshold) and fails every quality filter. The mean with
        failures left out is reported as a side number (summary.json "judge_failures").
  R3    server outages (connection errors, timeouts, HTTP 408/425/429/5xx, 402 "no credit", 200 answers
        with an error body, "no endpoints available") wait and retry with backoff (cap 10 min) instead of
        stopping the run; finished prompts are cached, so a stopped run also resumes. The error classes are
        cp.clients.classify_error, the same as in training: a rejected key, an unknown model id or a malformed
        request stops the run at once with exit code 78 (EX_CONFIG).

Paper eval judge (owner decision 2026-12-22): Qwen3-235B-A22B-Instruct-2507 on OpenRouter, pinned to its standard
DeepInfra endpoint, key from a file (configs/eval_paper_judge.yaml):
  .venv/bin/python scripts/eval_noveltybench.py --config configs/eval_paper_judge.yaml --method direct ...
The cost of every paid judge answer is kept in <run_dir>/judge_cost_ledger.jsonl (no text, one line per answer),
printed after the judge stage and saved in summary.json ("judge_cost").

Example:
  .venv/bin/python scripts/eval_noveltybench.py --method direct --run_dir runs/eval/direct \
      --response_url http://127.0.0.1:8090/v1 --judge_url http://127.0.0.1:8092/v1
  .venv/bin/python scripts/eval_noveltybench.py --method primer --run_dir runs/eval/cp_untrained \
      --primer_url http://127.0.0.1:8090/v1 --reference_run runs/eval/direct ...
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cp import metrics as M  # noqa: E402
from cp.data import EVAL_JSONL, atomic_write_text, load_eval_prompts, wait_and_retry  # noqa: E402
from cp.judges import eval_judge_prompt_from_row, parse_eval_judge  # noqa: E402
from cp.templates import (PRIMER_TEMPLATE, direct_messages, fill_template, response_messages,  # noqa: E402
                          user_messages)

STAGES = ("gen", "judge", "embed", "cluster", "metrics")
THINKING = {"on": True, "off": False, "unset": None}
# GAP: G11. Training draws from a pool of 32 templates; evaluation uses only the published one.
EVAL_PRIMER_TEMPLATE = ROOT / "gaps" / "primer_templates" / "template_01.txt"
# GAP: G20h. An empty judge answer is first treated as a server hiccup (R3) and asked again, at most
# this many times with a wait; if it is still empty it counts as a parse failure (then G20h retries).
EMPTY_JUDGE_RETRIES = 5

# Table 1 columns: (label, metric key, scale)
TABLE1 = [
    ("Response Diversity", "diversity", 100.0),
    ("Quality", "quality", 1.0),
    ("Deviation", "deviation", 100.0),
    ("Vendi Score", "vendi", 1.0),
    ("Distinct Clusters", "distinct", 1.0),
    ("Filtered Vendi", "filtered_vendi", 1.0),
    ("Filtered Distinct", "filtered_distinct", 1.0),
    ("AUC-dev Vendi", "auc_dev_vendi", 1.0),
    ("AUC-dev Dist.", "auc_dev_distinct", 1.0),
    ("AUC-qual Vendi", "auc_qual_vendi", 1.0),
    ("AUC-qual Dist.", "auc_qual_distinct", 1.0),
    ("VUS Vendi", "vus_vendi", 1.0),
    ("VUS Dist.", "vus_distinct", 1.0),
]


# --------------------------------------------------------------------------------------
# Small cache helpers
# --------------------------------------------------------------------------------------

def read_cache(path):
    rows = {}
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    rows[row["id"]] = row
    return rows


def append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Pause-safe resume: the line is on the disk before the next prompt starts (a power cut keeps it).
        f.flush()
        os.fsync(f.fileno())


def repair_cache(path):
    """Make an append-only jsonl cache safe to append to after a crash. Returns "ok", "newline_added" or
    "torn_line_removed".

    A process killed while appending can leave a last line without its newline. If that line is a complete JSON
    row, only the newline is added (nothing is lost). If it is half a row, it is cut off (written atomically), so its
    prompt is done again; the next append then starts on a fresh line instead of being glued to the broken one.
    Lines before it are complete writes and are left exactly as they are (read_cache keeps its "last row wins" rule).
    """
    path = Path(path)
    if not path.exists():
        return "ok"
    raw = path.read_bytes()
    head, sep, tail = raw.rpartition(b"\n")
    if not tail.strip(b" \t\r\n"):
        return "ok"
    try:
        json.loads(tail.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        atomic_write_text(path, (head + sep).decode("utf-8"))
        print(f"[resume] {path.name}: removed a line cut off by a crash ({len(tail)} bytes); that prompt is "
              "done again", flush=True)
        return "torn_line_removed"
    with open(path, "ab") as f:
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    return "newline_added"


def save_npy_atomic(path, array):
    """np.save to a temporary file in the same folder, flushed to the disk, then renamed over `path`: a crash
    leaves either no file or a complete one, never half of one (pause-safe resume)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def npy_is_complete(path, n_rows):
    """True if `path` is a readable .npy with n_rows rows (a file from before the atomic writes could be half
    written by a crash; such a file is redone)."""
    try:
        arr = np.load(path, mmap_mode="r")
        return arr.ndim == 2 and arr.shape[0] == n_rows
    except Exception:  # noqa: BLE001 (any unreadable file is simply redone)
        return False


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def load_primer_template(path):
    """(template text, info dict). The template must contain {original_prompt}.

    The single newline that ends the file is dropped, exactly as cp.templates.load_template does for
    the published template, so template_01 gives byte-identical primer inputs to it.
    """
    text = Path(path).read_text(encoding="utf-8")
    if text.endswith("\n"):
        text = text[:-1]
    if "{original_prompt}" not in text:
        raise SystemExit(f"primer template {path} has no {{original_prompt}} placeholder")
    info = {"path": str(path), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "is_published_template": text == PRIMER_TEMPLATE}
    if not info["is_published_template"]:
        print(f"WARNING: primer template {path} is not the published template; G11 evaluates with "
              "template_01 only", flush=True)
    return text, info


def eval_primer_messages(template, original_prompt):
    """Primer-model input at eval: the chosen template (default template_01) filled, one user turn."""
    return user_messages(fill_template(template, {"{original_prompt}": original_prompt}))


def primer_sampling(args):
    """G20b primer sampling settings, with top-k always sent (0 = off) unless the flag is None."""
    settings = dict(temperature=args.primer_temperature, top_p=args.primer_top_p,
                    max_tokens=args.primer_max_tokens, thinking=THINKING[args.primer_thinking])
    if args.primer_top_k is not None:
        settings["top_k"] = args.primer_top_k
    return settings


# --------------------------------------------------------------------------------------
# Stage 1: generation
# --------------------------------------------------------------------------------------

def make_primer_sampler(args):
    if args.primer_backend == "hf":
        from cp.hf_sampler import HFSampler

        return HFSampler(args.primer_path, batch_size=args.primer_batch_size)
    from cp.clients import ChatClient

    client = ChatClient(args.primer_url, args.primer_model, concurrency=args.concurrency,
                        native_n=args.primer_native_n, timeout=args.timeout)
    wait_and_retry(client.wait_until_ready, what="primer server start")
    return client


def response_concurrency(args):
    """Requests in flight to the response server: --response_concurrency, or --concurrency when it is not set."""
    value = getattr(args, "response_concurrency", None)
    return args.concurrency if value is None else value


def stage_gen(args, prompts, run_dir):
    from cp.clients import ChatClient

    path = run_dir / "generations.jsonl"
    repair_cache(path)  # pause-safe resume: a line cut off by a crash is removed, its prompt is generated again
    done = read_cache(path)
    todo = [p for p in prompts if p["id"] not in done]
    if not todo:
        return
    resp = ChatClient(args.response_url, args.response_model, concurrency=response_concurrency(args),
                      native_n=args.response_native_n, timeout=args.timeout)
    wait_and_retry(resp.wait_until_ready, what="response server start")
    # Paper eval settings: temperature 1.0, top-p 1.0, max 4096 tokens, Qwen3 thinking on, then stripped.
    resp_settings = dict(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                         thinking=THINKING[args.thinking])
    if args.response_top_k is not None:
        resp_settings["top_k"] = args.response_top_k
    primer_sampler = make_primer_sampler(args) if args.method == "primer" else None
    # GAP: G20b. The paper gives no primer sampling settings for evaluation. Default: the training
    # settings (thinking off, max 512 tokens) with the eval temperature/top-p (1.0 / 1.0), top-k 0 (off)
    # sent explicitly so no server default (Qwen3 ships top_k 20) can cut the primer's diversity.
    primer_settings = primer_sampling(args)
    template, _ = load_primer_template(args.primer_template) if args.method == "primer" else (None, None)

    t0 = time.time()
    n_done = 0
    for chunk in chunks(todo, args.prompts_per_chunk):
        t = time.time()
        if args.method == "direct":
            primers = None
            comps = wait_and_retry(
                lambda: resp.chat_many([direct_messages(p["prompt"]) for p in chunk], n=args.n, **resp_settings),
                what="response server")
        else:
            primers = wait_and_retry(
                lambda: primer_sampler.texts([eval_primer_messages(template, p["prompt"]) for p in chunk],
                                             n=args.n, **primer_settings),
                what="primer sampler")
            convs = [response_messages(p["prompt"], y) for p, ys in zip(chunk, primers) for y in ys]
            flat = wait_and_retry(lambda: resp.chat_many(convs, n=1, **resp_settings), what="response server")
            comps = [[c[0] for c in flat[i * args.n:(i + 1) * args.n]] for i in range(len(chunk))]
        dt = time.time() - t
        for i, p in enumerate(chunk):
            append(path, {
                "id": p["id"],
                "prompt": p["prompt"],
                "primers": primers[i] if primers is not None else None,
                "responses": [c.text for c in comps[i]],
                "finish_reasons": [c.finish_reason for c in comps[i]],
                "reasoning_chars": [len(c.reasoning) for c in comps[i]],
                "seconds": dt / len(chunk),
            })
        n_done += len(chunk)
        print(f"[gen] {n_done}/{len(todo)} prompts, {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------
# Stage 2: quality judge
# --------------------------------------------------------------------------------------

def judge_texts(judge, convs, temperature, max_tokens, empty_retries=EMPTY_JUDGE_RETRIES, sleep=None):
    """One judge answer per conversation. Outages wait and retry (wait_and_retry); an empty answer is
    asked again up to empty_retries times (with a growing wait) before it is handed to the parser."""
    sleep = time.sleep if sleep is None else sleep
    texts = [c[0].text for c in wait_and_retry(
        lambda: judge.chat_many(convs, n=1, temperature=temperature, max_tokens=max_tokens),
        what="judge server")]
    for attempt in range(empty_retries):
        empty = [m for m, t in enumerate(texts) if not t.strip()]
        if not empty:
            break
        delay = min(600.0, 5.0 * 2.0 ** attempt)
        print(f"[judge] {len(empty)} empty answers; asking again in {delay:.0f} s "
              f"(try {attempt + 1}/{empty_retries})", flush=True)
        sleep(delay)
        again = wait_and_retry(
            lambda: judge.chat_many([convs[m] for m in empty], n=1, temperature=temperature,
                                    max_tokens=max_tokens),
            what="judge server")
        for m, c in zip(empty, again):
            texts[m] = c[0].text
    return texts


JUDGE_COST_LEDGER = "judge_cost_ledger.jsonl"


def _key_file(value):
    """--judge_api_key_file: None, "" or "none" mean no key file (a local server)."""
    if value is None or str(value).strip().lower() in ("", "none", "null"):
        return None
    return str(value)


def judge_meter(args, run_dir):
    """The eval judge's UsageMeter: cost and provider of every paid answer, kept in run_dir across invocations."""
    from cp.clients import UsageMeter

    return UsageMeter(Path(run_dir) / JUDGE_COST_LEDGER, expected_provider=args.judge_provider, name="eval judge")


def judge_cost_summary(args, run_dir):
    """Total eval-judge cost of this run dir (all invocations), for summary.json."""
    s = judge_meter(args, run_dir).snapshot()
    return {"usd_total": round(s["cost_usd"], 8), "n_paid_answers": s["n_answers"], "providers": s["providers"],
            "n_unexpected_provider": s["n_unexpected"], "model": args.judge_model,
            "provider_pin": args.judge_provider}


JUDGE_IDENTITY = "judge_identity.json"


def eval_judge_identity(args):
    """What identifies the eval judge: its name (--judge_name, default the model id), model id, provider pin, URL
    host (every name of this machine counts as "localhost") and the scoring settings that change its grades."""
    from urllib.parse import urlparse

    host = (urlparse(str(args.judge_url)).hostname or "").lower() if args.judge_url else None
    if host in ("127.0.0.1", "::1", "0.0.0.0", "localhost") or (host or "").endswith(".localhost"):
        host = "localhost"
    return {"judge_name": args.judge_name or args.judge_model, "judge_model": args.judge_model,
            "judge_provider": args.judge_provider or None, "judge_host": host,
            "judge_temperature": float(args.judge_temperature), "judge_max_tokens": int(args.judge_max_tokens)}


def check_eval_judge_identity(args, run_dir, write=True):
    """GAP: G20h / R5 (review fix). judge.jsonl is cached per run dir with no judge identity, so a second invocation
    with another judge would mix two graders' grades in one run (and in one Table 1 row). The identity of the judge
    that wrote judge.jsonl is kept in run_dir/judge_identity.json; another judge stops with exit 78 unless
    --allow_judge_change. Returns the stored identity (None if there is none yet)."""
    path = Path(run_dir) / JUDGE_IDENTITY
    ident = eval_judge_identity(args)
    if path.exists():
        try:
            old = json.loads(path.read_text()).get("identity") or {}
        except (OSError, ValueError):
            old = {}
        diff = {k: [old[k], ident.get(k)] for k in old if k in ident and old[k] != ident.get(k)}
        if diff and not args.allow_judge_change:
            raise SystemExit(f"{run_dir}/judge.jsonl was written by another eval judge: {json.dumps(diff)} (old, "
                             "new). Use the same judge settings, a new run dir, or --allow_judge_change on purpose.")
        if diff:
            print(f"[judge] WARNING: eval judge changed on purpose (--allow_judge_change): {json.dumps(diff)}",
                  flush=True)
            if write:
                path.write_text(json.dumps({"identity": ident, "previous": old}, indent=1))
        return old
    if write:
        path.write_text(json.dumps({"identity": ident}, indent=1))
    return None


def stage_judge(args, prompts, run_dir):
    from cp.clients import ChatClient, read_api_key

    repair_cache(run_dir / "generations.jsonl")
    gens = read_cache(run_dir / "generations.jsonl")
    path = run_dir / "judge.jsonl"
    repair_cache(path)  # pause-safe resume (a prompt whose line was cut off is judged again)
    done = read_cache(path)
    todo = [p for p in prompts if p["id"] not in done and p["id"] in gens]
    if not todo:
        return
    check_eval_judge_identity(args, run_dir)
    # GAP: G20h (owner rule R3, review fix): an empty judge answer is an outage, not a grade. The client retries it (and
    # every other transient error) for as long as it takes, each wait capped at 10 minutes, so an outage can
    # never become quality 0. judge_texts' own empty-answer loop stays as a second guard.
    # Remote judge: the key is read here, by the process that sends the requests, and goes only into the client.
    key_file = _key_file(args.judge_api_key_file)
    meter = judge_meter(args, run_dir)
    cost_before = meter.snapshot()
    judge = ChatClient(args.judge_url, args.judge_model, concurrency=args.concurrency,
                       native_n=False, timeout=args.timeout, max_retries=None, max_backoff=600.0,
                       retry_empty=True, name="eval judge",
                       api_key=read_api_key(key_file) if key_file else "EMPTY",
                       provider=args.judge_provider, usage=meter)
    wait_and_retry(judge.wait_until_ready, what="judge server start")
    key_usage = getattr(judge, "key_usage", lambda: None)  # the key's billed total (free GET /key; None off OpenRouter)
    billed_before = key_usage()
    t0 = time.time()
    for k, chunk in enumerate(chunks(todo, args.prompts_per_chunk)):
        convs, index = [], []
        for p in chunk:
            for j, r in enumerate(gens[p["id"]]["responses"]):
                convs.append(user_messages(eval_judge_prompt_from_row(p["judge_prompt_template"], r)))
                index.append((p["id"], j))
        texts = judge_texts(judge, convs, args.judge_temperature, args.judge_max_tokens)
        n_comp = {p["id"]: p["n_components"] for p in chunk}
        parsed = [parse_eval_judge(t, n_components=n_comp[i]) for t, (i, _) in zip(texts, index)]
        # GAP: G20h. The paper does not say what happens when the eval judge output cannot be parsed. We
        # retry up to --judge_retries times with sampling (temperature --judge_retry_temperature), then
        # record None; stage_metrics scores None as quality 0 (--judge_failure_mode zero, the default).
        for attempt in range(args.judge_retries):
            bad = [m for m, x in enumerate(parsed) if x is None]
            if not bad:
                break
            again = judge_texts(judge, [convs[m] for m in bad], args.judge_retry_temperature,
                                args.judge_max_tokens)
            for m, t in zip(bad, again):
                texts[m] = t
                parsed[m] = parse_eval_judge(t, n_components=n_comp[index[m][0]])
        by_id = {p["id"]: {"quality": [], "parsed": [], "raw": []} for p in chunk}
        for (pid, _), t, x in zip(index, texts, parsed):
            by_id[pid]["quality"].append(None if x is None else x["quality"])  # None = judge parse failure
            by_id[pid]["parsed"].append(x)
            by_id[pid]["raw"].append(t)
        for p in chunk:
            append(path, {"id": p["id"], **by_id[p["id"]]})
        print(f"[judge] {min((k + 1) * args.prompts_per_chunk, len(todo))}/{len(todo)} prompts, "
              f"{time.time() - t0:.0f} s", flush=True)
    spent = meter.snapshot()
    d = meter.delta(spent, cost_before)
    print(f"[judge] eval-judge cost: ${d['cost_usd']:.4f} in this invocation ({d['n_answers']} paid answers, "
          f"providers {d['providers'] or 'not reported'}); ${spent['cost_usd']:.4f} in total for this run dir",
          flush=True)
    if spent["n_unexpected"]:
        print(f"[judge] WARNING: {spent['n_unexpected']} answers came from a provider other than the pinned "
              f"{args.judge_provider}", flush=True)
    billed_after = key_usage() if billed_before is not None else None
    if billed_after is not None:
        # GAP: not in the paper (owner request: know the real cost). Other jobs on the same key show up here too,
        # and OpenRouter's count can lag a little behind the last answers.
        print(f"[judge] billed by OpenRouter in this invocation: ${billed_after - billed_before:.4f} (ledger "
              f"${d['cost_usd']:.4f}; gap ${billed_after - billed_before - d['cost_usd']:.4f})", flush=True)


def _stored_identity(run_dir):
    path = Path(run_dir) / JUDGE_IDENTITY
    try:
        return json.loads(path.read_text()).get("identity") if path.exists() else None
    except (OSError, ValueError):
        return None


# --------------------------------------------------------------------------------------
# Stage 3: embeddings
# --------------------------------------------------------------------------------------

def stage_embed(args, prompts, run_dir):
    repair_cache(run_dir / "generations.jsonl")
    gens = read_cache(run_dir / "generations.jsonl")
    emb_dir = run_dir / "emb"
    emb_dir.mkdir(exist_ok=True)
    # Pause-safe resume: a missing, unreadable or wrong-sized file (a crash in the middle of an old non-atomic save)
    # is embedded again; new files are written atomically.
    todo = [p for p in prompts if p["id"] in gens
            and not npy_is_complete(emb_dir / f"{p['id']}.npy", len(gens[p["id"]]["responses"]))]
    if not todo:
        return
    from cp.clients import Embedder

    t0 = time.time()
    embedder = Embedder(args.embed_model, batch_size=args.embed_batch_size)
    for p in todo:
        save_npy_atomic(emb_dir / f"{p['id']}.npy", embedder.encode(gens[p["id"]]["responses"]))
    print(f"[embed] {len(todo)} prompts, {time.time() - t0:.0f} s", flush=True)
    # Memory: drop the last reference to the embedder first, so the model really is freed (and the GPU cache emptied)
    # before the cluster stage loads the classifier. _free(embedder) alone kept this name alive.
    del embedder
    _free(None)


def _free(obj):
    import gc

    del obj
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():  # GPU runs (lambda/jobs): give the embedder's memory back before clustering
            torch.cuda.empty_cache()
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# Stage 4: distinct clusters
# --------------------------------------------------------------------------------------

def stage_cluster(args, prompts, run_dir):
    repair_cache(run_dir / "generations.jsonl")
    gens = read_cache(run_dir / "generations.jsonl")
    path = run_dir / "clusters.jsonl"
    repair_cache(path)  # pause-safe resume
    done = read_cache(path)
    todo = [p for p in prompts if p["id"] in gens and p["id"] not in done]
    if not todo:
        return
    t0 = time.time()
    scorer = M.load_similarity_scorer()
    for p in todo:
        labels = M.partition_responses(gens[p["id"]]["responses"], scorer, shortcut=args.shortcut)
        append(path, {"id": p["id"], "labels": [int(x) for x in labels]})
    print(f"[cluster] {len(todo)} prompts, {time.time() - t0:.0f} s", flush=True)
    del scorer  # see stage_embed: free the classifier for real
    _free(None)


# --------------------------------------------------------------------------------------
# Stage 5: metrics
# --------------------------------------------------------------------------------------

def _quality_array(values):
    """Judge scores as floats, with None (parse failure) as NaN."""
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


def quality_for_mean(values, mode):
    """Judge scores used in the quality mean and the reference threshold.

    # GAP: G20h. mode "zero" (default): a judgment that still failed after the retries scores 0, the
    # authors' stated rule for their training judges. mode "leave_out": NaN, left out of the mean
    # (NoveltyBench's convention; the old behaviour of this script).
    """
    q = _quality_array(values)
    if mode == "zero":
        q = np.where(np.isnan(q), 0.0, q)
    return q


def _nanmean_or_none(q):
    q = q[~np.isnan(q)]
    return float(q.mean()) if q.size else None


def stage_metrics(args, prompts, run_dir, ref_dir):
    # Both runs of a Table 1 row must be graded by the same eval judge (review fix): compare the identities.
    mine = _stored_identity(run_dir)
    ref = _stored_identity(ref_dir)
    if mine is not None and ref is not None and mine != ref and not args.allow_judge_change:
        diff = {k: [ref.get(k), mine.get(k)] for k in set(mine) | set(ref) if mine.get(k) != ref.get(k)}
        raise SystemExit(f"this run and its reference run were graded by different eval judges: {json.dumps(diff)} "
                         "(reference, this run). Grade both with the same judge, or --allow_judge_change.")
    for name in ("judge.jsonl", "clusters.jsonl"):  # this run's own caches only; the reference run is read as it is
        repair_cache(run_dir / name)
    judge = read_cache(run_dir / "judge.jsonl")
    ref_judge = read_cache(ref_dir / "judge.jsonl")
    clusters = read_cache(run_dir / "clusters.jsonl")
    rows = []
    missing = []
    for p in prompts:
        pid = p["id"]
        emb_path, ref_path = run_dir / "emb" / f"{pid}.npy", ref_dir / "emb" / f"{pid}.npy"
        if pid not in judge or pid not in ref_judge or not emb_path.exists() or not ref_path.exists():
            missing.append(pid)
            continue
        raw = _quality_array(judge[pid]["quality"])  # NaN = still failing after the retries
        quality = quality_for_mean(judge[pid]["quality"], args.judge_failure_mode)
        ref_quality = quality_for_mean(ref_judge[pid]["quality"], args.judge_failure_mode)
        threshold = _nanmean_or_none(ref_quality)  # per-prompt mean of the direct generation
        threshold = float("nan") if threshold is None else threshold
        # A failed judgment fails every quality filter in both modes (-inf is below every threshold).
        q_for_filters = np.where(np.isnan(raw), -np.inf, raw)
        labels = clusters[pid]["labels"] if pid in clusters else None
        out = M.evaluate_prompt(np.load(emb_path), np.load(ref_path), q_for_filters, threshold,
                                labels=labels, sweeps=not args.no_sweeps)
        mean_q = _nanmean_or_none(quality)
        out["quality"] = float("nan") if mean_q is None else mean_q
        out["quality_threshold"] = threshold
        out["judge_failures"] = int(np.isnan(raw).sum())
        rows.append({"id": pid, **out, "quality_failures_left_out": _nanmean_or_none(raw),
                     "ref_judge_failures": int(np.isnan(_quality_array(ref_judge[pid]["quality"])).sum())})
    if missing:
        print(f"[metrics] skipped {len(missing)} prompts with missing stages: {missing[:5]}...", flush=True)
    # Pause-safe resume: the metric files are replaced in one rename, so a crash never leaves half a summary.json
    # for the queue's check or scripts/summarize_results.py to read.
    atomic_write_text(run_dir / "metrics_per_prompt.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    side_keys = ("id", "quality_failures_left_out", "ref_judge_failures")
    agg = M.aggregate([{k: v for k, v in r.items() if k not in side_keys} for r in rows])
    left_out = [r["quality_failures_left_out"] for r in rows if r["quality_failures_left_out"] is not None]
    n_resp = sum(len(judge[r["id"]]["quality"]) for r in rows)
    summary = {"method": args.method, "run_dir": str(run_dir), "reference_run": str(ref_dir),
               "n_prompts": len(rows), "metrics": agg,
               "judge_failures": {
                   "mode": args.judge_failure_mode,
                   "responses_failed": int(sum(r["judge_failures"] for r in rows)),
                   "responses_total": int(n_resp),
                   "reference_responses_failed": int(sum(r["ref_judge_failures"] for r in rows)),
                   # side number (G20h): per-prompt quality mean with failed judgments left out
                   "quality_mean_failures_left_out": M.mean_ci(left_out)[0] if left_out else None,
               },
               # total eval-judge spend of this run dir (all invocations), from its judge_cost_ledger.jsonl
               "judge_cost": judge_cost_summary(args, run_dir)}
    atomic_write_text(run_dir / "summary.json", json.dumps(summary, indent=2))
    header = "| Method | " + " | ".join(label for label, _, _ in TABLE1) + " |"
    cells = []
    for _, key, scale in TABLE1:
        if key in agg:
            m, ci = agg[key]["mean"] * scale, agg[key]["ci95"] * scale
            cells.append(f"{m:.3g} ± {ci:.2g}" if np.isfinite(ci) else f"{m:.3g}")
        else:
            cells.append("-")
    table = "\n".join([header, "|" + "---|" * (len(TABLE1) + 1), f"| {args.name or args.method} | "
                       + " | ".join(cells) + " |"])
    atomic_write_text(run_dir / "table1.md", table + "\n")
    print(table)
    return summary


# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # GAP: not in the paper; a convenience so the paper eval judge's settings (model, provider pin, key file) live in
    # one file (configs/eval_paper_judge.yaml).
    ap.add_argument("--config", default=None,
                    help="YAML file of defaults (keys are option names without --); options on the command line "
                         "win. configs/eval_paper_judge.yaml sets the paper eval judge.")
    ap.add_argument("--method", choices=["direct", "primer"], required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--name", default=None, help="row label in table1.md")
    ap.add_argument("--reference_run", default=None,
                    help="run dir of the direct method (default: this run if --method direct)")
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--eval_file", default=str(EVAL_JSONL))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated prompt ids")
    ap.add_argument("--prompts_per_chunk", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16, help="requests in flight per server")
    # GAP: not in the paper (throughput only; no number changes). Review fix: a float32 trained response model is
    # served at decode concurrency 16 (memory, scripts/run_model_server.sh) while the judge runs at 32. With 32 in
    # flight, 16 requests wait in the server's queue and the supervisor's health ping waits behind them, long enough
    # to miss 3 pings in a row and restart a healthy server. Keep this at or below the server's decode concurrency.
    ap.add_argument("--response_concurrency", type=int, default=None,
                    help="requests in flight to the response server only (default: --concurrency); set it to the "
                         "response server's decode concurrency when that is lower than --concurrency")
    ap.add_argument("--timeout", type=float, default=1800.0)
    # response model
    ap.add_argument("--response_url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--response_model", default="default_model")
    ap.add_argument("--response_native_n", action="store_true")
    ap.add_argument("--response_top_k", type=int, default=None, help="vLLM: pass -1 to disable Qwen3's top_k=20")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--thinking", choices=["on", "off", "unset"], default="on",
                    help="Qwen3 thinking switch for the response model (paper: on, stripped before scoring); "
                         "'unset' sends no chat_template_kwargs (API models without the switch)")
    # primer model
    ap.add_argument("--primer_backend", choices=["openai", "hf"], default="openai")
    ap.add_argument("--primer_url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--primer_model", default="default_model")
    ap.add_argument("--primer_native_n", action="store_true")
    ap.add_argument("--primer_path", default=None, help="hf backend: model dir, Hub id or LoRA adapter dir")
    ap.add_argument("--primer_batch_size", type=int, default=16)
    ap.add_argument("--primer_temperature", type=float, default=1.0)
    ap.add_argument("--primer_top_p", type=float, default=1.0)
    ap.add_argument("--primer_max_tokens", type=int, default=512)
    ap.add_argument("--primer_thinking", choices=["on", "off", "unset"], default="off")
    ap.add_argument("--primer_top_k", type=int, default=0,
                    help="top-k for primer sampling, always sent (G20a/G20b). 0 = off (mlx_lm.server, HF, and "
                         "recent vLLM); use -1 for an older vLLM that rejects 0")
    ap.add_argument("--primer_template", default=str(EVAL_PRIMER_TEMPLATE),
                    help="primer template file (G11: template_01, the published one, at eval)")
    # judge
    ap.add_argument("--judge_url", default="http://127.0.0.1:8092/v1")
    ap.add_argument("--judge_model", default="default_model")
    ap.add_argument("--judge_api_key_file", default=None,
                    help="file with the judge API key (just the key, or KEY=VALUE lines with OPENROUTER_API_KEY=); "
                         "default none = a local server (api key EMPTY). Read at run time, never printed")
    ap.add_argument("--judge_provider", default=None,
                    help="OpenRouter provider slug or endpoint tag to pin every judge request to, with fallbacks "
                         "off (for example deepinfra/fp8); default none = no routing field")
    ap.add_argument("--judge_name", default=None,
                    help="name of the eval judge kept in run_dir/judge_identity.json (default: --judge_model); "
                         "set it for a local server, whose model id is just default_model")
    ap.add_argument("--allow_judge_change", action="store_true",
                    help="go on although run_dir's judge.jsonl (or the reference run's) was written by another "
                         "eval judge (otherwise exit 78)")
    ap.add_argument("--judge_temperature", type=float, default=0.0)
    ap.add_argument("--judge_max_tokens", type=int, default=4096)
    ap.add_argument("--judge_retries", type=int, default=2)
    ap.add_argument("--judge_retry_temperature", type=float, default=0.7)
    ap.add_argument("--judge_failure_mode", choices=["zero", "leave_out"], default="zero",
                    help="G20h: a judgment still failing after the retries scores 0 (default) or is left out "
                         "of the quality mean (NoveltyBench convention)")
    # scorers
    ap.add_argument("--embed_model", default="jinaai/jina-embeddings-v5-text-small")
    ap.add_argument("--embed_batch_size", type=int, default=16)
    ap.add_argument("--shortcut", choices=list(M.SHORTCUTS), default="unigram")
    ap.add_argument("--no_sweeps", action="store_true", help="skip AUC / VUS sweeps")
    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--config", default=None)
    known, _ = first.parse_known_args(argv)
    if known.config:
        import yaml

        cfg = yaml.safe_load(Path(known.config).read_text()) or {}
        names = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - names)
        if unknown:
            raise SystemExit(f"{known.config}: unknown keys {unknown}")
        ap.set_defaults(**cfg)
    return ap.parse_args(argv)


def main(argv=None):
    """Run the stages; returns the exit code (0 on success). A fatal judge or setup error exits with code 78
    (EX_CONFIG) and a clear message, never a retry loop: cp.clients.FatalRequestError (key rejected, unknown model
    id, malformed request, missing key file), a setup check of this script (SystemExit with a message, for example a
    changed eval judge) and a command-line error (argparse, code 2)."""
    from cp.clients import EXIT_FATAL, FatalRequestError

    try:
        _main(argv)
        return 0
    except SystemExit as err:
        if isinstance(err.code, str) or err.code == 2:
            text = err.code if isinstance(err.code, str) else "the command line has an error (see the usage above)"
            print("#" * 80 + f"\nFATAL (exit {EXIT_FATAL}): {text}\n" + "#" * 80, file=sys.stderr, flush=True)
            return EXIT_FATAL
        raise
    except Exception as err:  # noqa: BLE001 (only fatal request errors become an exit code)
        e, seen = err, set()
        while e is not None and id(e) not in seen and not isinstance(e, FatalRequestError):
            seen.add(id(e))
            e = e.__cause__ or e.__context__
        if not isinstance(e, FatalRequestError):
            raise
        print("#" * 80 + f"\nFATAL (exit {EXIT_FATAL}): {e}\n" + "#" * 80, file=sys.stderr, flush=True)
        return EXIT_FATAL


def _main(argv=None):
    args = parse_args(argv)
    if args.response_concurrency is not None and args.response_concurrency < 1:
        raise SystemExit(f"--response_concurrency must be at least 1, got {args.response_concurrency}")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    info = vars(args).copy()
    if args.method == "primer":
        info["primer_template_info"] = load_primer_template(args.primer_template)[1]
    (run_dir / "eval_args.json").write_text(json.dumps(info, indent=2))
    if args.method == "primer" and args.primer_backend == "hf" and not args.primer_path:
        raise SystemExit("--primer_backend hf needs --primer_path")
    ref_dir = Path(args.reference_run) if args.reference_run else run_dir
    if args.method == "primer" and ref_dir == run_dir:
        raise SystemExit("--method primer needs --reference_run (the direct-generation run)")
    prompts = load_eval_prompts(args.eval_file, limit=args.limit,
                                ids=args.ids.split(",") if args.ids else None)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages {unknown}")
    timings = {}
    for stage, fn in (("gen", stage_gen), ("judge", stage_judge), ("embed", stage_embed),
                      ("cluster", stage_cluster)):
        if stage in stages:
            t = time.time()
            fn(args, prompts, run_dir)
            timings[stage] = time.time() - t
    if "metrics" in stages:
        t = time.time()
        stage_metrics(args, prompts, run_dir, ref_dir)
        timings["metrics"] = time.time() - t
    with open(run_dir / "timings.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "n_prompts": len(prompts), **timings}) + "\n")
    print("timings (s):", {k: round(v, 1) for k, v in timings.items()})


if __name__ == "__main__":
    sys.exit(main())
