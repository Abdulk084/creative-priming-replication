"""POST HOC (after the Exp 3 verdict was read). Does E2 depend on the 17 cp_trained generic spaces under 8 words?
(a) drop every row whose generic space is under 8 words, then rerun score3.e2_analysis unchanged;
(b) rerun with a 5-word prefix, where fewer texts fall short. Descriptive; it does not change the registered verdict."""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import score3 as S
from sentence_transformers import SentenceTransformer
rows = S.load_rows(HERE / "results" / "gen3.jsonl", {"018"}, k_use=8)
items = sorted({r["pair_id"] for r in rows})
model = SentenceTransformer(S.M.EMBEDDER)
def show(tag, e):
    t = e["prefix"]["test"]
    print(f"{tag}: eligible {len(e['eligible'])}/18, excluded {list(e['excluded'])}, prefix-M3 {t}")
keep = [r for r in rows if not (S.parsed_ok(r) and len(r["blend"]["generic_space"].split()) < S.PREFIX_WORDS)]
print("rows dropped as under 8 words:", {a: sum(1 for r in rows if r['arm'] == a) - sum(1 for r in keep if r['arm'] == a) for a in S.ARMS3})
show("(a) under-8-word rows dropped", S.e2_analysis(keep, items, model))
S.PREFIX_WORDS = 5
_p = S.prefix
S.prefix = lambda g, w=5: _p(g, 5)
e = S.e2_analysis(rows, items, model)
print("(b) 5-word prefix, under-5 counts:", e["under8"])
show("(b) 5-word prefix", e)
print("short cp_trained generic spaces (under 8 words):")
for r in rows:
    if r["arm"] == "cp_trained" and S.parsed_ok(r) and len(r["blend"]["generic_space"].split()) < 8:
        print("  ", r["pair_id"], r["sample"], repr(r["blend"]["generic_space"]))
