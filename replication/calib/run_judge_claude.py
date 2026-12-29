"""Grade calib/primers_100.jsonl with a Claude model through `claude -p`.
Same authors' judge template and parser as the local graders. Resumable. Usage: run_judge_claude.py <model> <tag> [workers]
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = "."
sys.path.insert(0, ROOT)
from cp.judges import primer_judge_messages, parse_primer_judge_scores

model, tag = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
outp = f"{ROOT}/calib/judge_{tag}.jsonl"
done = {json.loads(l)["id"] for l in open(outp)} if os.path.exists(outp) else set()
rows = [r for r in (json.loads(l) for l in open(f"{ROOT}/calib/primers_100.jsonl")) if r["id"] not in done]

def grade(r):
    text = primer_judge_messages(r["prompt"], r["primer"])[-1]["content"]
    t0 = time.time()
    p = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--setting-sources", "local"],
                       input=text, capture_output=True, text=True, timeout=600, cwd="/tmp")
    raw = p.stdout
    return {"id": r["id"], "scores": parse_primer_judge_scores(raw), "raw": raw, "sec": round(time.time() - t0, 1), "rc": p.returncode}

t0 = time.time()
with open(outp, "a") as f, ThreadPoolExecutor(workers) as ex:
    for i, res in enumerate(ex.map(grade, rows)):
        f.write(json.dumps(res) + "\n"); f.flush()
        if i % 10 == 0: print(tag, i, f"{time.time()-t0:.0f}s", "parsed" if res["scores"] else "PARSE_FAIL", flush=True)
print(tag, "done", f"{time.time()-t0:.0f}s")
