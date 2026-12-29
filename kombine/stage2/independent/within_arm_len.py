import json, sys
from collections import defaultdict
import numpy as np
J = defaultdict(dict)
for l in open("judgments.jsonl"):
    d = json.loads(l)
    if d["result"] is not None: J[(d["pair_id"], d["arm"], d["sample"])].setdefault(d["judge"], d["result"])
gen = {}
for l in open("../results/gen.jsonl"):
    r = json.loads(l)
    if isinstance(r.get("blend"), dict): gen[(r["pair_id"], r["arm"], r["sample"])] = r["blend"]
rows = []
for k, v in J.items():
    b = gen[k]; w = len(b["generic_space"].split()); nt = len(b.get("structure") or [])
    V = sum(bool(x["coherent"]) for x in v.values()) >= 2
    rows.append((k[0], k[1], w, nt, float(V)))
arms = ["direct", "cp_untrained", "cp_trained"]
print("WITHIN-ARM (descriptive): coherent-majority rate by generic_space words, split at the arm's own median")
for a in arms:
    R = [r for r in rows if r[1] == a]; med = np.median([r[2] for r in R])
    lo = [r[4] for r in R if r[2] <= med]; hi = [r[4] for r in R if r[2] > med]
    print(f"  {a:13s} median {med:.0f} words: short V {np.mean(lo):.3f} (n={len(lo)})  long V {np.mean(hi):.3f} (n={len(hi)})")
print("LPM V ~ arm dummies + log(words) + n_triples + item FE (OLS, descriptive)")
items = sorted({r[0] for r in rows}); pos = {i: n for n, i in enumerate(items)}
def fit(rs, extra):
    X = np.zeros((len(rs), 2 + extra + len(items)))
    for n, (it, a, w, nt, v) in enumerate(rs):
        X[n, 0] = a == "cp_untrained"; X[n, 1] = a == "cp_trained"
        if extra >= 1: X[n, 2] = np.log(w)
        if extra >= 2: X[n, 3] = nt
        X[n, 2 + extra + pos[it]] = 1
    y = np.array([r[4] for r in rs]); return np.linalg.lstsq(X, y, rcond=None)[0][:2 + extra]
print("  no length:            untrained %+.3f trained %+.3f" % tuple(fit(rows, 0)))
b = fit(rows, 1); print("  + log(words):         untrained %+.3f trained %+.3f  logw %+.3f" % tuple(b))
b = fit(rows, 2); print("  + log(words)+triples: untrained %+.3f trained %+.3f  logw %+.3f  triples %+.3f" % tuple(b))
