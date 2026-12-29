"""Fill-in pass, run only AFTER judge.py prints DONE. It reruns (artifact, judge) pairs with no successful
record, using backoff, and appends to judgments.jsonl. Prints only counts, never judgment content."""
import json, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import judge as J
def main():
    ok = set(); attempted = set()
    for l in open(J.OUT):
        d = json.loads(l); k = (d["pair_id"], d["arm"], d["sample"], d["judge"]); attempted.add(k)
        if d["result"] is not None: ok.add(k)
    arts = J.sample()
    todo = [(a, j) for a in arts for j in J.JUDGES if (a["pair_id"], a["arm"], a["sample"], j) not in ok]
    print(f"missing successful pairs: {len(todo)}", flush=True)
    for a, j in todo:
        res = err = None
        for wait in (30, 120, 300):
            res, err = J.ask(j, J.fill(a))
            if res is not None: break
            time.sleep(wait)
        with open(J.OUT, "a") as f:
            f.write(json.dumps({"pair_id": a["pair_id"], "arm": a["arm"], "sample": a["sample"], "judge": j,
                                "result": res, "error": err, "fill_pass": True}) + "\n")
        print("filled" if res is not None else f"still failing: {err}", flush=True)
    print("FILL DONE", flush=True)
if __name__ == "__main__": main()
