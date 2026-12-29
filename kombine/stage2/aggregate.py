"""Stage 2 aggregation, per PLAN.md (99c1a54, corrected 948136c). OWNER-DIRECTED, EXPLORATORY."""
import json, statistics as st, sys
from collections import defaultdict
from itertools import combinations
from math import comb
JUDGES = ("claude-haiku-4-5", "claude-sonnet-5-5", "claude-opus-5-5")
ARMS = ("direct", "cp_untrained", "cp_trained")
from pathlib import Path
GEN = Path(__file__).parent.parent / "results/gen.jsonl"
def two_sided(k, n):
    if n == 0: return 1.0
    t = sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * t)
def main(path=sys.argv[1] if len(sys.argv) > 1 else "judgments.jsonl"):
    J = defaultdict(dict); failed = set()
    for l in open(path):
        d = json.loads(l); key = (d["pair_id"], d["arm"], d["sample"])
        if d["result"] is None: failed.add(key + (d["judge"],))
        else: J[key][d["judge"]] = d["result"]
    errs = defaultdict(int)
    for (i, a, s, j) in failed:
        if j not in J[(i, a, s)]: errs[(a, j)] += 1
    print("=== OWNER-DIRECTED, EXPLORATORY, NOT PREREG-ELIGIBLE (Stage 2, 3-Claude Fig 17 panel) ===")
    print("judge failures (after retries):", dict(errs) or "none")
    arts = {}; incomplete = defaultdict(int)
    for key, r in J.items():
        if len(r) < 3: incomplete[key[1]] += 1; continue
        G = sum(r[j]["generic_ok"] for j in JUDGES) >= 2
        V = sum(r[j]["coherent"] for j in JUDGES) >= 2
        Q = st.median(r[j]["scope"] for j in JUDGES)
        arts[key] = dict(G=G, V=V, VALID=G and V, Q=Q, raw=r)
    print("incomplete artifacts dropped:", dict(incomplete) or "none")
    cell = defaultdict(lambda: defaultdict(list))
    for (i, a, s), v in arts.items():
        for m in ("G", "V", "VALID", "Q"): cell[(i, a)][m].append(float(v[m]))
    items = sorted({i for i, _ in cell})
    short = {(i, a): len(cell[(i, a)]["VALID"]) for i in items for a in ARMS if len(cell[(i, a)]["VALID"]) != 4}
    print("cells with complete-panel n != 4:", short or "none")
    print(f"\n=== per-arm rates (artifacts) ===")
    for a in ARMS:
        vs = [v for (i, aa, s), v in arts.items() if aa == a]
        n = len(vs)
        print(f"  {a:13s} n={n:3d}  G {sum(v['G'] for v in vs)/n:.3f}  V {sum(v['V'] for v in vs)/n:.3f}  "
              f"VALID {sum(v['VALID'] for v in vs)/n:.3f}  mean Q {st.mean(v['Q'] for v in vs):.2f}  "
              f"Q=3 share {sum(v['Q']==3 for v in vs)/n:.3f}")
    def compare(t, c, m, label, only_full=False):
        diffs = []
        for i in items:
            if only_full and ((i, t) in short or (i, c) in short): continue
            if (i, t) in cell and (i, c) in cell:
                diffs.append(st.mean(cell[(i, t)][m]) - st.mean(cell[(i, c)][m]))
        p = sum(d > 0 for d in diffs); q = sum(d < 0 for d in diffs); z = len(diffs) - p - q
        pv = two_sided(p, p + q)
        sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
        verdict = ""
        if label:
            verdict = ("BETTER" if p > q else "WORSE") if pv < 0.05 else "NO DETECTABLE DIFFERENCE"
            verdict = f"  -> {verdict} (exploratory label)"
        print(f"  {m:5s} {t} - {c}: mean {st.mean(diffs):+.3f} sd {sd:.3f}  sign {p}+/{q}-/{z} ties (n={len(diffs)})  two-sided p={pv:.4f}{verdict}")
    print("\n=== PRIMARY (exploratory): share VALID, cp_untrained vs direct ===")
    compare("cp_untrained", "direct", "VALID", True)
    if short:
        print("  complete-pair sensitivity (items with 4 and 4):"); compare("cp_untrained", "direct", "VALID", False, True)
    print("=== SECONDARY (separate nominal test, descriptive, no claim): share VALID, cp_trained vs direct ===")
    compare("cp_trained", "direct", "VALID", False)
    print("\n=== reported, no verdict ===")
    for t, c in (("cp_untrained", "direct"), ("cp_trained", "direct"), ("cp_trained", "cp_untrained")):
        for m in ("G", "V", "Q") + (("VALID",) if t == "cp_trained" and c == "cp_untrained" else ()):
            compare(t, c, m, False)
    print("\n=== inter-judge agreement (pairwise % agree; chance = p1p2 + (1-p1)(1-p2) from each judge's own rate) ===")
    keys = [k for k in J if len(J[k]) == 3]
    for f in ("generic_ok", "coherent"):
        for a, b in combinations(JUDGES, 2):
            xa = [J[k][a][f] for k in keys]; xb = [J[k][b][f] for k in keys]
            agree = sum(x == y for x, y in zip(xa, xb)) / len(keys)
            pa, pb = sum(xa) / len(keys), sum(xb) / len(keys)
            print(f"  {f:10s} {a} vs {b}: agree {agree:.3f}  chance {pa*pb+(1-pa)*(1-pb):.3f}  (rates {pa:.2f}, {pb:.2f})")
    print("\n=== per-judge view (no verdict; Haiku 4.5 is the paper's own judge) ===")
    for j in JUDGES:
        pc = defaultdict(list)
        for key in keys:
            r = J[key][j]; pc[key[:2]].append(float(r["generic_ok"] and r["coherent"]))
        rates = " ".join(f"{a} {st.mean([x for (i, aa), v in pc.items() if aa == a for x in v]):.3f}" for a in ARMS)
        d = [st.mean(pc[(i, "cp_untrained")]) - st.mean(pc[(i, "direct")]) for i in items if (i, "cp_untrained") in pc and (i, "direct") in pc]
        p_, q_ = sum(x > 0 for x in d), sum(x < 0 for x in d)
        print(f"  {j:18s} VALID(own G and V): {rates} | cp_untrained - direct {st.mean(d):+.3f} sign {p_}+/{q_}-/{len(d)-p_-q_} p={two_sided(p_, p_+q_):.4f}")
    print("\n=== verbosity check (no verdict) ===")
    meta = {}
    for l in open(GEN):
        r = json.loads(l); b = r.get("blend")
        if isinstance(b, dict) and isinstance(b.get("generic_space"), str):
            s_ = b.get("structure") if isinstance(b.get("structure"), list) else []
            meta[(r["pair_id"], r["arm"], r["sample"])] = (len(b["generic_space"].split()), len(s_))
    for a in ARMS:
        ks = [k for k in arts if k[1] == a]
        print(f"  {a:13s} mean generic_space words {st.mean(meta[k][0] for k in ks):.1f}  mean structure triples {st.mean(meta[k][1] for k in ks):.2f}")
    ks = sorted(arts, key=lambda k: meta[k][0]); t = len(ks) // 3
    for name, grp in (("short", ks[:t]), ("middle", ks[t:2*t]), ("long", ks[2*t:])):
        print(f"  pooled {name:6s} tercile (words {meta[grp[0]][0]}-{meta[grp[-1]][0]}): n={len(grp)} VALID {st.mean(arts[k]['VALID'] for k in grp):.3f}  mean Q {st.mean(arts[k]['Q'] for k in grp):.2f}")
    print("  note: terciles pool arms, so arm and length are entangled; descriptive only.")
    print("\nScope: one 1.7B response model, 18 items, 4 artifacts per cell, all-Claude panel (not the paper's). No Table 7 comparison.")
if __name__ == "__main__": main()
