"""Exp 3 judging (PROPOSAL.md frozen 02aaedd + A1/N1/C1). Adapted from stage2/judge.py, which is unchanged.
Judges every JUDGEABLE row (parsed, not truncated; R5) of results/gen3.jsonl with the 3-Claude Fig 17 panel, blind to arm.
--k 6 (N1) judges samples 0-5 only. Resume retries only pairs with no successful record (the Stage 2 resume bug is fixed),
with backoff 30/120/300 s. Output: results/judgments3.jsonl in the Stage 2 schema. Prints counts only."""
import json, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage2"))
import judge as S2   # reuse PROMPT fill and ask(); judge.py itself is not modified
DATA = HERE / "results" / "gen3.jsonl"
OUT = HERE / "results" / "judgments3.jsonl"
JUDGES = S2.JUDGES

def judgeable(r):
    return (not r.get("parse_error")) and isinstance(r.get("blend"), dict) and isinstance(r["blend"].get("generic_space"), str) and not r.get("truncated")

def main(k_use, workers):
    rows = [json.loads(l) for l in open(DATA)]
    arts = [r for r in rows if judgeable(r) and r["sample"] < k_use]
    ok = set()
    if OUT.exists():
        for l in open(OUT):
            d = json.loads(l)
            if d["result"] is not None: ok.add((d["pair_id"], d["arm"], d["sample"], d["judge"]))
    jobs = [(a, j) for a in arts for j in JUDGES if (a["pair_id"], a["arm"], a["sample"], j) not in ok]
    random.Random(7).shuffle(jobs)
    print(f"rows={len(rows)} judgeable(k<{k_use})={len(arts)} jobs_left={len(jobs)}", flush=True)
    lock = threading.Lock(); n = [0]
    def work(job):
        a, j = job
        res = err = None
        for wait in (30, 120, 300, None):
            res, err = S2.ask(j, S2.fill(a))
            if res is not None or wait is None: break
            time.sleep(wait)
        rec = {"pair_id": a["pair_id"], "arm": a["arm"], "sample": a["sample"], "judge": j, "result": res, "error": err, "fill_pass": False}
        with lock:
            with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
            n[0] += 1
            if n[0] % 40 == 0: print(f"{n[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(workers) as ex: list(ex.map(work, jobs))
    print("DONE", flush=True)

if __name__ == "__main__":
    k = 8; w = 3
    if "--k" in sys.argv: k = int(sys.argv[sys.argv.index("--k") + 1])
    assert k in (6, 8)
    if "--dry" in sys.argv:
        rows = [json.loads(l) for l in open(DATA)]
        arts = [r for r in rows if judgeable(r) and r["sample"] < k]
        print(len(rows), len(arts), len(arts) * 3); print(S2.fill(arts[0])[:300])
    else: main(k, w)
