"""POST HOC, descriptive: which part of VALID fails? Majority generic_ok (G) and majority coherent (V), per arm, ITT (144 rows per arm; unjudged rows count as fail), plus per-item sign counts."""
import json
from collections import defaultdict
from math import comb
import numpy as np
J = defaultdict(dict)
for l in open("results/judgments3.jsonl"):
    d = json.loads(l)
    if d["result"] is not None: J[(d["pair_id"], d["arm"], d["sample"])].setdefault(d["judge"], d["result"])
rows = [json.loads(l) for l in open("results/gen3.jsonl")]
def maj(k, f): return k in J and len(J[k]) == 3 and sum(bool(x[f]) for x in J[k].values()) >= 2
two = lambda k, n: 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)
items = sorted({r["pair_id"] for r in rows})
for f in ("generic_ok", "coherent"):
    rate = {a: np.mean([maj((r["pair_id"], a, r["sample"]), f) for r in rows if r["arm"] == a]) for a in ("direct", "cp_trained")}
    d = np.array([np.mean([maj((it, "cp_trained", s), f) for s in range(8)]) - np.mean([maj((it, "direct", s), f) for s in range(8)]) for it in items])
    p, q = int((d > 0).sum()), int((d < 0).sum())
    print(f"{f:10s} direct {rate['direct']:.3f} cp_trained {rate['cp_trained']:.3f} | per-item d {d.mean():+.3f} sign {p}+/{q}-/{18-p-q} p={two(p, p+q):.4f}")
