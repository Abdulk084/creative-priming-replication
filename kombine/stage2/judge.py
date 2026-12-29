"""Stage 2 judge run (plan: PLAN.md, commit 99c1a54). Resumable: skips (artifact, judge) pairs already in judgments.jsonl."""
import json, random, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent
DATA = HERE.parent / "results/gen.jsonl"
PROMPT = (HERE.parent / "paper/fig17_blend_judge.txt").read_text()
OUT = HERE / "judgments.jsonl"
ARMS = ("direct", "cp_untrained", "cp_trained")
JUDGES = ("claude-haiku-4-5", "claude-sonnet-5-5", "claude-opus-5-5")
LEAK = {"018"}

def parsed(r):
    b = r.get("blend")
    return (not r.get("parse_error")) and isinstance(b, dict) and isinstance(b.get("generic_space"), str)

def sample():
    rows = [json.loads(l) for l in open(DATA)]
    cells = {}
    for r in rows:
        if r["pair_id"] in LEAK or r["arm"] not in ARMS or not parsed(r): continue
        cells.setdefault((r["pair_id"], r["arm"]), []).append(r)
    rng = random.Random(20261229); out = []
    for key in sorted(cells):
        c = sorted(cells[key], key=lambda r: r["sample"])
        out += rng.sample(c, min(4, len(c)))
    return out

def fill(r):
    b = r["blend"]; s = b.get("structure") or []
    struct = "\n".join(json.dumps(t, ensure_ascii=False) for t in s) if isinstance(s, list) else str(s)
    p = PROMPT
    for k, v in (("{u}", r["u"]), ("{v}", r["v"]), ("{concept}", str(b.get("concept", ""))),
                 ("{generic_space}", b["generic_space"]), ("{structure}", struct)):
        p = p.replace(k, v)
    return p

def ask(model, prompt):
    for _ in range(3):
        try:
            p = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--setting-sources", "local",
                                "--output-format", "json"], input=prompt, capture_output=True, text=True, timeout=300, cwd="/tmp")
            res = json.loads(p.stdout)["result"]
            m = re.search(r"\{.*\}", res, re.S)
            j = json.loads(m.group(0))
            if isinstance(j.get("generic_ok"), bool) and isinstance(j.get("coherent"), bool) and j.get("scope") in (1, 2, 3):
                return j, None
            err = "bad_fields"
        except Exception as e:
            err = type(e).__name__
    return None, err

def main():
    arts = sample()
    done = set()
    if OUT.exists():
        for l in open(OUT):
            d = json.loads(l); done.add((d["pair_id"], d["arm"], d["sample"], d["judge"]))
    jobs = [(a, j) for a in arts for j in JUDGES if (a["pair_id"], a["arm"], a["sample"], j) not in done]
    random.Random(7).shuffle(jobs)
    print(f"artifacts={len(arts)} jobs_left={len(jobs)}", flush=True)
    lock = threading.Lock(); n = [0]
    def work(job):
        a, j = job
        res, err = ask(j, fill(a))
        rec = {"pair_id": a["pair_id"], "arm": a["arm"], "sample": a["sample"], "judge": j, "result": res, "error": err}
        with lock:
            with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")
            n[0] += 1
            if n[0] % 20 == 0: print(f"{n[0]}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        list(ex.map(work, jobs))
    print("DONE", flush=True)

if __name__ == "__main__":
    if sys.argv[1:2] == ["--dry"]:
        a = sample(); print(len(a)); print(fill(a[0])[-900:])
    else: main()
