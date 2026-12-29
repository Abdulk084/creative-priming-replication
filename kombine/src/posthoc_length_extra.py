"""ADDED AFTER SEEING L1/L4 RESULTS, NOT IN PLAN 559fae4. POST-HOC EXPLORATORY.
Why: L4 found shorter generic spaces are MORE dispersed (log(words) coef < 0), and L1 left 18-19
primed responses under 8 words whole, so L1's pass could come from those short responses.
Check: drop every response under 8 words (no direct response is that short), rerun the registered
equal-n test on full-text and on first-8-word embeddings. Items where an arm falls below 6 parsed
are excluded (R1); n != 18 uses the registered R2 fallback (exact one-sided p < 0.05)."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402

W = 8
PAIRS = (("cp_trained", "direct", "PRIMARY"), ("cp_untrained", "direct", "SECONDARY"),
         ("cp_trained", "cp_untrained", "TRAINING CONTRAST"))


def main(path="results/gen.jsonl"):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(M.EMBEDDER)
    rows = M.load_rows(path)
    leak = M.load_leak_ids(str(HERE / "fig4_items.json"))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("blend") and r["arm"] in M.ARMS and len(r["blend"]["generic_space"].split()) >= W:
            by[str(r["pair_id"])][r["arm"]].append(r)
    items = sorted(i for i in by if i not in leak)
    keys, full, trunc = [], [], []
    for it in items:
        for arm in M.ARMS:
            for r in by[it][arm]:
                g = r["blend"]["generic_space"]
                keys.append((it, arm)); full.append(g); trunc.append(" ".join(g.split()[:W]))
    enc = lambda xs: np.asarray(model.encode(xs, normalize_embeddings=True, show_progress_bar=False),
                                dtype=np.float32)
    Ef, Et = enc(full), enc(trunc)
    idx = defaultdict(list)
    for n, k in enumerate(keys):
        idx[k].append(n)
    print("ADDED AFTER SEEING RESULTS, NOT IN PLAN. POST-HOC EXPLORATORY. Responses under 8 words dropped.\n")
    for arm in M.ARMS:
        print(f"  {arm:13s} kept {sum(len(by[i][arm]) for i in items)}")
    for label, E in (("full text", Ef), (f"first {W} words", Et)):
        print(f"\n=== equal-n test, {label}, short responses dropped ===")
        for t, c, name in PAIRS:
            elig = [i for i in items if len(idx[(i, t)]) >= M.MIN_SAMPLES and len(idx[(i, c)]) >= M.MIN_SAMPLES]
            s = M.equal_n_sensitivity(t, elig, idx, E, control=c)["test"]
            print(f"  {name:17s} items={len(elig)} mean={s['mean']:+.4f} sign {s['positive']}+/{s['negative']}-/"
                  f"{s['ties']} p={s['p_one_sided']:.4f}  rule: {s['rule']}  effect={s['effect']}")


if __name__ == "__main__":
    main(*sys.argv[1:])
