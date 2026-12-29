#!/usr/bin/env python3
"""Ceiling check, step 1 of 2: Claude Haiku 5.5 writes the primers.

Not in the paper. Owner request 2026-12-24: "try haiku by using this Claude code agent as primer". Haiku is called
through the Claude Code CLI (claude -p, clean context: --tools "" --setting-sources local
and a one-line system prompt, so no Claude Code instructions reach the model). Our frozen Qwen3-1.7B answers the
primers later, with the paper's eval settings (scripts/ceiling_eval.py).

Two arms, each 64 primers for each of the 100 NoveltyBench prompts:
  indep  64 independent calls per prompt with the published template_01, byte for byte as the eval builds it.
         Haiku plays an untrained primer policy, like cp_untrained does with Qwen3-1.7B.
  set64  calls of 16 per prompt (4 per prompt, each told to avoid the pieces already written) asking for 64
         different pieces of advice in all. Independent samples from one model tend
         to repeat each other; asking for the whole set at once approximates a perfectly diverse primer
         distribution, so this arm estimates the ceiling of what primers alone can do with this answerer.

Output: runs/ceiling_haiku/<arm>/primers.jsonl, one line per prompt {"id", "prompt", "primers": [64 strings]}.
Pause-safe: every finished call is on disk (indep: calls.jsonl; set64: primers.jsonl), so a rerun does only the rest.
Usage of every call (tokens and the CLI's list-price equivalent) goes to
usage.jsonl.
"""
import argparse
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_noveltybench import eval_primer_messages, load_primer_template  # noqa: E402

MODEL = "claude-haiku-5-5"
SYSTEM = "You are a helpful assistant."
EVAL_FILE = ROOT / "data" / "prepared" / "noveltybench.jsonl"
TEMPLATE = ROOT / "gaps" / "primer_templates" / "template_01.txt"

# set64: template_01 with the request widened from one piece of advice to 64 different ones. Every sentence of
# template_01 is kept; the added lines ask for a set that spreads out and for strict JSON.
SET_TEMPLATE = """You are providing meta-level creative guidance, not solving the task.

Given the prompt below, write {k} different pieces of advice. Each piece is a few sentences (50 to 90 words) that would help another language model respond with more creative CONTENT. Focus on what substantive ideas, perspectives, or angles the response should explore — not on style, tone, or formatting.
Each piece MUST be specific to this particular prompt - it should not be generic advice that could be applied to any prompt.

Each piece will be given, alone, to a separate model that answers the prompt once. Make the {k} pieces lead to {k} clearly different answers: every piece must point toward a substantively different idea, perspective, or angle from all the others. Each piece must stand alone, so do not refer to the other pieces or number them.{avoid}

Do not answer the prompt or include example content.

Return only a JSON array of {k} strings, nothing else.

Prompt:
{original_prompt}"""

AVOID = ("\n\nThese pieces were already written; every new piece must also differ from all of them:\n{existing}")

# plan (section 29c, the arm aimed at the paper's 6.12): plan-then-expand along content axes. Step 1 plans one-line
# directions spread over the content dimensions that matter for the prompt (for single-pick prompts: the asker's
# situation or decision criterion, so the PICK changes, not only the reasoning), and asks that every direction keep
# the prompt's constraints (the set64 audit found 5-sentence stories and "name the dog" breaking under primers).
# Step 2 expands each line into a template_01-style piece of advice. Step 3 (scripts/ceiling_select_primers.py)
# keeps the 64 of the pool that are most varied in the eval embedder's space; no answers are used anywhere.
PLAN_TEMPLATE = """You are providing meta-level creative guidance, not solving the task.

Given the prompt below, plan {k} different directions for a response. First decide which content dimensions really matter for THIS prompt. For a story or poem: who tells it, setting or era, the central conflict or image, how it ends. For a joke or riddle: the mechanism (pun, misdirection, absurd logic, and so on) and the topic. For a prompt that asks for one pick, a name, a number or a recommendation: a concrete situation, need or decision criterion of the person asking that would make a different answer the best one. For an opinion or advice prompt: a different reasoning lens, stakeholder or circumstance. Then spread the {k} directions across combinations of these dimensions so that no two of them lead to the same answer.

Each direction is one line (10 to 25 words). Every direction must still lead to an answer that does exactly what the prompt asks and keeps all its constraints (length, number of sentences, format, a single pick when one is asked for). Do not name the answer itself and do not include example content. Content only: not style, tone, or formatting.{avoid}

Return only a JSON array of {k} strings, nothing else.

Prompt:
{original_prompt}"""

PLAN_AVOID = ("\n\nThese directions were already planned; every new direction must also differ from all of them:\n"
              "{existing}")

EXPAND_TEMPLATE = """You are providing meta-level creative guidance, not solving the task.

Below are a prompt and {k} planned directions for answering it. Turn each direction into one piece of advice of a few sentences (50 to 90 words) that would help another language model respond with more creative CONTENT. Focus on what substantive ideas, perspectives, or angles the response should explore — not on style, tone, or formatting.
Each piece MUST be specific to this particular prompt - it should not be generic advice that could be applied to any prompt.

Each piece will be given, alone, to a separate model that answers the prompt once, so it must stand alone: do not refer to the other pieces or the plan, and do not number them. Keep each piece faithful to its direction. The answer must still do exactly what the prompt asks and keep all its constraints; the advice must never push it to break them.

Do not answer the prompt or include example content.

Return only a JSON array of {k} strings, one per direction and in the same order, nothing else.

Prompt:
{original_prompt}

Directions:
{directions}"""

LOCK = threading.Lock()
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "hit your limit", "out of extra usage", "overloaded")


def append(path, row):
    with LOCK, open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a line cut off by a crash; its call is made again
    return rows


def claude(text, usage_path, tag, effort):
    """One Haiku answer for one user message. Usage limits wait and retry without end; other errors retry 6 times."""
    cmd = ["claude", "-p", "--model", MODEL, "--tools", "", "--setting-sources", "local",
           "--system-prompt", SYSTEM, "--output-format", "json"]
    if effort:
        cmd += ["--effort", effort]
    errors = 0
    while True:
        t = time.time()
        try:
            out = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=900)
            d = json.loads(out.stdout) if out.stdout.strip() else {}
        except (subprocess.TimeoutExpired, ValueError) as err:
            out, d = None, {"is_error": True, "result": f"{type(err).__name__}"}
        result = d.get("result") or ""
        bad = (out is None or out.returncode != 0 or d.get("is_error") or not result.strip())
        if not bad:
            mu = d.get("modelUsage") or {}
            append(usage_path, {"tag": tag, "seconds": round(time.time() - t, 1),
                                "cost_usd_list_equivalent": d.get("total_cost_usd"),
                                "models": {m: {k: v.get(k) for k in ("inputTokens", "outputTokens",
                                                                    "cacheReadInputTokens",
                                                                    "cacheCreationInputTokens")}
                                           for m, v in mu.items()}})
            return result
        msg = (result + " " + (out.stderr if out is not None else "")).lower()
        if any(w in msg for w in LIMIT_WORDS):
            print(f"[{tag}] usage or rate limit; waiting 10 min", flush=True)
            time.sleep(600)
            continue
        errors += 1
        if errors > 6:
            raise RuntimeError(f"[{tag}] failed 6 times: {msg[:300]}")
        time.sleep(min(10 * 2 ** errors, 300))


def load_prompts(limit=None, ids=None):
    rows = [json.loads(line) for line in EVAL_FILE.read_text().splitlines() if line.strip()]
    if ids:
        rows = [r for r in rows if r["id"] in set(ids)]
    return rows[:limit] if limit else rows


def run_indep(args, prompts, out_dir):
    template, info = load_primer_template(TEMPLATE)
    assert info["is_published_template"]
    calls_path = out_dir / "calls.jsonl"
    done = {(r["id"], r["k"]) for r in read_jsonl(calls_path)}
    jobs = [(p, k) for p in prompts for k in range(args.n) if (p["id"], k) not in done]
    print(f"[indep] {len(jobs)} calls to make ({len(done)} on disk)", flush=True)

    def one(p, k):
        text = eval_primer_messages(template, p["prompt"])[-1]["content"]
        y = claude(text, out_dir / "usage.jsonl", f"{p['id']}#{k}", args.effort)
        append(calls_path, {"id": p["id"], "k": k, "primer": y})

    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p, k) for p, k in jobs]):
            fut.result()
            n += 1
            if n % 200 == 0 or n == len(jobs):
                print(f"[indep] {n}/{len(jobs)} calls, {time.time() - t0:.0f} s", flush=True)
    by_id = {}
    for r in read_jsonl(calls_path):
        by_id.setdefault(r["id"], {})[r["k"]] = r["primer"]
    with open(out_dir / "primers.jsonl", "w") as f:
        for p in prompts:
            got = by_id.get(p["id"], {})
            if len(got) == args.n:
                f.write(json.dumps({"id": p["id"], "prompt": p["prompt"],
                                    "primers": [got[k] for k in range(args.n)]}, ensure_ascii=False) + "\n")


def parse_list(text):
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        return []
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def run_set(args, prompts, out_dir):
    path = out_dir / "primers.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    todo = [p for p in prompts if p["id"] not in done]
    (out_dir / "set_template.txt").write_text(SET_TEMPLATE)
    print(f"[set64] {len(todo)} prompts to do ({len(done)} on disk)", flush=True)

    def one(p):
        have, tries = [], 0
        while len(have) < args.n:
            tries += 1
            if tries > -(-args.n // args.set_chunk) + 6:
                raise RuntimeError(f"[set64] {p['id']}: only {len(have)} primers after {tries - 1} calls")
            k = min(args.set_chunk, args.n - len(have))
            avoid = AVOID.format(existing=json.dumps(have, ensure_ascii=False)) if have else ""
            text = SET_TEMPLATE.format(k=k, avoid=avoid, original_prompt=p["prompt"])
            items = parse_list(claude(text, out_dir / "usage.jsonl", f"{p['id']}#try{tries}", args.effort))
            for s in items:
                if s not in have and len(have) < args.n:
                    have.append(s)
        append(path, {"id": p["id"], "prompt": p["prompt"], "primers": have, "calls": tries})

    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            fut.result()
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"[set64] {n}/{len(todo)} prompts, {time.time() - t0:.0f} s", flush=True)


def run_plan(args, prompts, out_dir):
    """plan: args.pool one-line directions per prompt (calls of args.plan_chunk, each told to avoid the earlier
    ones), then each direction expanded (calls of args.set_chunk). Writes plan.jsonl and pool.jsonl (args.pool
    primers per prompt); scripts/ceiling_select_primers.py then keeps args.n of them."""
    plan_path, pool_path = out_dir / "plan.jsonl", out_dir / "pool.jsonl"
    (out_dir / "plan_template.txt").write_text(PLAN_TEMPLATE)
    (out_dir / "expand_template.txt").write_text(EXPAND_TEMPLATE)
    planned = {r["id"]: r["directions"] for r in read_jsonl(plan_path)}
    pooled = {r["id"] for r in read_jsonl(pool_path)}
    todo = [p for p in prompts if p["id"] not in pooled]
    print(f"[plan] {len(todo)} prompts to do ({len(pooled)} pooled on disk)", flush=True)
    usage = out_dir / "usage.jsonl"

    def one(p):
        dirs = planned.get(p["id"])
        if dirs is None:
            dirs, tries = [], 0
            while len(dirs) < args.pool:
                tries += 1
                if tries > -(-args.pool // args.plan_chunk) + 6:
                    raise RuntimeError(f"[plan] {p['id']}: only {len(dirs)} directions after {tries - 1} calls")
                k = min(args.plan_chunk, args.pool - len(dirs))
                avoid = PLAN_AVOID.format(existing=json.dumps(dirs, ensure_ascii=False)) if dirs else ""
                text = PLAN_TEMPLATE.format(k=k, avoid=avoid, original_prompt=p["prompt"])
                for s in parse_list(claude(text, usage, f"{p['id']}#plan{tries}", args.effort)):
                    if s not in dirs and len(dirs) < args.pool:
                        dirs.append(s)
            append(plan_path, {"id": p["id"], "directions": dirs, "calls": tries})
        primers, calls = [], 0
        for i in range(0, len(dirs), args.set_chunk):
            block = dirs[i:i + args.set_chunk]
            text = EXPAND_TEMPLATE.format(k=len(block), original_prompt=p["prompt"],
                                          directions="\n".join(f"- {d}" for d in block))
            for attempt in range(4):  # a reply with the wrong count is asked again (order must match the plan)
                calls += 1
                items = parse_list(claude(text, usage, f"{p['id']}#exp{i // args.set_chunk}.{attempt}",
                                          args.effort))
                if len(items) == len(block):
                    break
            else:
                raise RuntimeError(f"[plan] {p['id']}: expansion of block {i // args.set_chunk} kept the wrong count")
            primers += items
        append(pool_path, {"id": p["id"], "prompt": p["prompt"], "directions": dirs, "primers": primers,
                           "expand_calls": calls})

    t0, n = time.time(), 0
    with ThreadPoolExecutor(args.concurrency) as ex:
        for fut in as_completed([ex.submit(one, p) for p in todo]):
            try:
                fut.result()
            except RuntimeError as err:  # one bad prompt does not stop the others; a rerun does it again
                print(f"[plan] SKIPPED: {err}", flush=True)
            n += 1
            if n % 10 == 0 or n == len(todo):
                print(f"[plan] {n}/{len(todo)} prompts, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["indep", "set64", "plan"], required=True)
    ap.add_argument("--pool", type=int, default=96, help="plan: primers written per prompt before selection")
    ap.add_argument("--plan_chunk", type=int, default=48, help="plan: directions asked for per planning call")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--set_chunk", type=int, default=16,
                    help="set64: primers asked for per call (Haiku shortens each piece when asked for 64 at once)")
    ap.add_argument("--effort", default="low", help="Haiku effort; '' = the CLI default")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None)
    ap.add_argument("--out_root", default=str(ROOT / "runs" / "ceiling_haiku"))
    args = ap.parse_args()
    out_dir = Path(args.out_root) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.limit, args.ids.split(",") if args.ids else None)
    info = {"model": MODEL, "system_prompt": SYSTEM, "effort": args.effort, "n": args.n, "arm": args.arm,
            "set_chunk": args.set_chunk, "n_prompts": len(prompts), "cli_flags": "--tools '' --setting-sources local"}
    if args.arm == "plan":
        info.update(pool=args.pool, plan_chunk=args.plan_chunk)
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    {"indep": run_indep, "set64": run_set, "plan": run_plan}[args.arm](args, prompts, out_dir)


if __name__ == "__main__":
    main()
