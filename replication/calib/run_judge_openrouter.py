"""Grade calib/primers_100.jsonl with a model on OpenRouter (default: the paper's exact Llama-3.3-70B-Instruct).
Same authors' judge template and parser. Greedy (temperature 0). Key read at runtime from a file, never printed.
Usage: run_judge_openrouter.py <model> <tag> [workers] [key_file]
"""
import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
ROOT = "."
sys.path.insert(0, ROOT)
from cp.judges import primer_judge_messages, parse_primer_judge_scores

model, tag = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
key_file = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser("~/.config/openrouter/key")
KEY = [l.split("=", 1)[1].strip().strip("'\"") for l in open(key_file) if l.startswith("OPENROUTER_API_KEY=")][-1]
outp = f"{ROOT}/calib/judge_{tag}.jsonl"
done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
rows = [r for r in (json.loads(l) for l in open(f"{ROOT}/calib/primers_100.jsonl")) if r["id"] not in done]

def call(msgs, tries=6):
    body = json.dumps({"model": model, "messages": msgs, "temperature": 0, "max_tokens": 2048, "usage": {"include": True}, **({"provider": {"order": [os.environ["OR_PROVIDER"]], "allow_fallbacks": False}} if os.environ.get("OR_PROVIDER") else {})}).encode()
    for t in range(tries):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=300))
            if "error" in d: raise RuntimeError(str(d["error"])[:200])
            return d
        except Exception as e:
            print("retry", t, str(e)[:120], flush=True); time.sleep(min(60, 2 ** t))
    raise RuntimeError("gave up")

def grade(r):
    d = call(primer_judge_messages(r["prompt"], r["primer"]))
    raw = d["choices"][0]["message"]["content"] or ""
    return {"id": r["id"], "scores": parse_primer_judge_scores(raw), "raw": raw,
            "provider": d.get("provider"), "cost": (d.get("usage") or {}).get("cost")}

t0, cost = time.time(), 0.0
with open(outp, "a") as f, ThreadPoolExecutor(workers) as ex:
    for i, res in enumerate(ex.map(grade, rows)):
        cost += res["cost"] or 0
        f.write(json.dumps(res) + "\n"); f.flush()
print(tag, "done", len(rows), f"{time.time()-t0:.0f}s", f"cost ${cost:.4f}")
