"""POST HOC, descriptive only (written 2026-12-29, after the Exp 3 verdict; not pre-registered).

Question: did the trained primer (the "advice") already contain the answer?
For each parsed cp_trained blend, is its concept name found in its OWN primer, versus in any of the
other 7 primers for the same pair? Null for "same input, same obvious name": plain (direct) concept
names searched in all 8 trained primers of the same pair.

Match rule: case-sensitive whole-name match, (?<!\\w) + re.escape(concept) + (?!\\w), all 8 primers
per pair (including primers whose answers failed to parse). A case-insensitive count is also shown.
VALID uses the same panel rule as score3.py (majority of 3 on generic_ok AND on coherent).
No causal or novelty claim: with 1/144 primed answers VALID there is no within-arm contrast to test.
Proposed by the Codex agent; counts independently reproduced by this script.
"""
import json, re
from collections import defaultdict

rows = [json.loads(l) for l in open("results/gen3.jsonl")]
J = defaultdict(dict)
for l in open("results/judgments3.jsonl"):
    d = json.loads(l)
    if d["result"] is not None:
        J[(d["pair_id"], d["arm"], d["sample"])].setdefault(d["judge"], d["result"])

def valid(r):
    k = (r["pair_id"], r["arm"], r["sample"])
    if len(J.get(k, {})) != 3: return False
    v = J[k].values()
    return sum(bool(x["generic_ok"]) for x in v) >= 2 and sum(bool(x["coherent"]) for x in v) >= 2

def has(name, text, flags=0):
    return bool(text) and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, flags) is not None

tr = [r for r in rows if r["arm"] == "cp_trained"]
dr = [r for r in rows if r["arm"] == "direct"]
prim = defaultdict(list)
for r in tr: prim[r["pair_id"]].append(r)
parsed = lambda R: [r for r in R if r.get("blend") and r["blend"].get("concept")]

pt = parsed(tr)
own = [r for r in pt if has(r["blend"]["concept"], r["primer"])]
own_ci = [r for r in pt if has(r["blend"]["concept"], r["primer"], re.I)]
other = [r for r in pt if any(has(r["blend"]["concept"], x["primer"]) for x in prim[r["pair_id"]] if x is not r)]
pairs_own = {r["pair_id"] for r in own}
pd = parsed(dr)
null = [r for r in pd if any(has(r["blend"]["concept"], x["primer"]) for x in prim[r["pair_id"]])]
gs_word = [r for r in tr if re.search(r"generic\s+space", r["primer"] or "", re.I)]
lit = lambda r, ci: (g := r["blend"].get("generic_space") or "") and ((g.lower() in (r["primer"] or "").lower()) if ci else (g in (r["primer"] or "")))
gs_cs = [r for r in pt if lit(r, False)]
gs_ci = [r for r in pt if lit(r, True)]
v_own = sum(valid(r) for r in own); v_not = sum(valid(r) for r in pt if r not in own)

print("POST HOC, descriptive. Exp 3, cp_trained vs direct, 18 pairs x 8.")
print(f"parsed cp_trained blends:                           {len(pt)}/{len(tr)}")
print(f"concept name in OWN primer (case-sensitive):        {len(own)}/{len(pt)}   pairs with any: {len(pairs_own)}/18")
print(f"concept name in OWN primer (case-insensitive):      {len(own_ci)}/{len(pt)}")
print(f"concept name in ANY OTHER primer of the same pair:  {len(other)}/{len(pt)}")
print(f"NULL: direct names in any trained primer, same pair:{len(null)}/{len(pd)}")
print(f"primers containing the phrase 'generic space':     {len(gs_word)}/{len(tr)}")
print(f"whole generic_space literal in own primer:          {len(gs_cs)}/{len(pt)} case-sensitive, {len(gs_ci)}/{len(pt)} case-insensitive")
print(f"VALID among own-name hits: {v_own}/{len(own)};  among the rest: {v_not}/{len(pt)-len(own)}  (direct: {sum(valid(r) for r in dr)}/{len(dr)})")

# Scored-text level (added the same day): the 8-word generic_space prefix that E2 actually scores,
# using score3's prefix rule (str.split, first 8 words, single spaces). Same whole-phrase match rule.
def prefix(g, w=8): return " ".join((g or "").split()[:w])
pre = {id(r): prefix(r["blend"].get("generic_space")) for r in pt}
name_in_pre = sum(has(r["blend"]["concept"], pre[id(r)], re.I) for r in pt)
pre_own = [r for r in pt if pre[id(r)] and has(pre[id(r)], r["primer"])]
pre_full = sum(len(pre[id(r)].split()) == 8 for r in pre_own)
pre_other = sum(bool(pre[id(r)]) and any(has(pre[id(r)], x["primer"]) for x in prim[r["pair_id"]] if x is not r) for r in pt)
print(f"concept name inside the scored 8-word prefix (case-insensitive): {name_in_pre}/{len(pt)}")
print(f"whole scored prefix verbatim in OWN primer:         {len(pre_own)}/{len(pt)}  (full 8-word {pre_full}, shorter {len(pre_own)-pre_full})")
print(f"whole scored prefix verbatim in ANY OTHER primer:   {pre_other}/{len(pt)}")
print("Keep apart: 'primer already named the concept' vs 'primer already contained the scored text'.")
