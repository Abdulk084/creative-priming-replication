"""Independent Stage 2 recompute, written from PLAN.md without reading aggregate.py's code paths."""
import json, sys
from collections import defaultdict
from math import comb
import numpy as np
J = defaultdict(dict)
for l in open(sys.argv[1]):
    d = json.loads(l)
    if d["result"] is not None:
        J[(d["pair_id"], d["arm"], d["sample"])].setdefault(d["judge"], d["result"])
judges = sorted({j for v in J.values() for j in v})
arms = ["direct", "cp_untrained", "cp_trained"]
art = {}
for k, v in J.items():
    if len(v) != 3: print("incomplete", k); continue
    G = sum(bool(x["generic_ok"]) for x in v.values()) >= 2
    V = sum(bool(x["coherent"]) for x in v.values()) >= 2
    Q = float(np.median([x["scope"] for x in v.values()]))
    art[k] = dict(G=G, V=V, VALID=G and V, Q=Q)
print("artifacts", len(art), {a: sum(1 for k in art if k[1] == a) for a in arms})
for a in arms:
    vs = [art[k] for k in art if k[1] == a]
    print(f"{a:13s} G {np.mean([v['G'] for v in vs]):.3f} V {np.mean([v['V'] for v in vs]):.3f} VALID {np.mean([v['VALID'] for v in vs]):.3f} Q {np.mean([v['Q'] for v in vs]):.2f}")
items = sorted({k[0] for k in art})
def cell(i, a, m): return np.mean([float(art[k][m]) for k in art if k[0] == i and k[1] == a])
def two(k, n): return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
for t, c in (("cp_untrained", "direct"), ("cp_trained", "direct"), ("cp_trained", "cp_untrained")):
    for m in ("VALID", "G", "V", "Q"):
        d = np.array([cell(i, t, m) - cell(i, c, m) for i in items])
        p, q = int((d > 0).sum()), int((d < 0).sum())
        print(f"{m:5s} {t} - {c}: mean {d.mean():+.3f} sd {d.std(ddof=1):.3f} sign {p}+/{q}-/{len(d)-p-q} p={two(p, p+q):.4f}")
for j in judges:
    r = {a: np.mean([bool(J[k][j]["generic_ok"]) and bool(J[k][j]["coherent"]) for k in art if k[1] == a]) for a in arms}
    rv = {a: np.mean([bool(J[k][j]["coherent"]) for k in art if k[1] == a]) for a in arms}
    print(f"{j:18s} VALID {', '.join(f'{a} {v:.3f}' for a, v in r.items())} | coherent {', '.join(f'{a} {v:.3f}' for a, v in rv.items())}")
