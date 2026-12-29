"""POST HOC vacuous-opening count. Plan: VACUOUS_COUNT_PLAN.md (commit 379b689)."""
import json, sys
from collections import defaultdict
from math import comb
LEAK = {"018"}
def gs(r):
    b = r.get("blend")
    if not isinstance(b, dict): return None
    g = b.get("generic_space")
    return g.strip().lower() if isinstance(g, str) else None
def tail(k, n): return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
def run(path, arms, pair):
    rows = [json.loads(l) for l in open(path)]
    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        if r["pair_id"] in LEAK: continue
        g = gs(r)
        if g is None or r.get("parse_error"): continue
        c = per[r["arm"]][r["pair_id"]]; c[1] += 1; c[0] += g.startswith("both ")
    print(f"== {path}")
    for a in arms:
        k = sum(v[0] for v in per[a].values()); n = sum(v[1] for v in per[a].values())
        it = sum(1 for v in per[a].values() if v[0])
        print(f"  {a:13s} both-openings {k:3d}/{n} = {100*k/n:5.1f}%  items with >=1: {it}")
    t, c = pair; plus = minus = 0
    for i in per[c]:
        rt = per[t][i][0] / per[t][i][1] if per[t][i][1] else 0
        rc = per[c][i][0] / per[c][i][1]
        plus += rt > rc; minus += rt < rc
    print(f"  per-item share {t} > {c}: {plus}+/{minus}- (ties dropped), one-sided p={tail(plus, plus+minus):.4f}  [POST HOC]")
run("exp2/results/gen2.jsonl", ["original", "no_example", "swapped"], ("no_example", "original"))
run("results/gen.jsonl", ["direct", "cp_untrained", "cp_trained"], ("cp_trained", "direct"))
