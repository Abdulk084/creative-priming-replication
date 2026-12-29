"""POST-HOC EXPLORATORY length check. Plan: POSTHOC_LENGTH_PLAN.md (commit 559fae4, written before
this ran). Cannot change any registered verdict. Owner: session bf0dff. Imports the frozen scorer
unchanged and reuses its rho and equal-n functions."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402

W = 8
BOOT, SEED = 2000, 20261228
PAIRS = (("cp_trained", "direct", "PRIMARY"), ("cp_untrained", "direct", "SECONDARY"),
         ("cp_trained", "cp_untrained", "TRAINING CONTRAST"))


def fit(rho, item, arm, logw, with_len):
    items = sorted(set(item))
    cols = [(item == i).astype(float) for i in items]
    cols += [(arm == "cp_untrained").astype(float), (arm == "cp_trained").astype(float)]
    if with_len:
        cols.append(logw)
    X = np.column_stack(cols)
    b = np.linalg.lstsq(X, rho, rcond=None)[0]
    k = len(items)
    out = {"U": b[k], "T": b[k + 1]}
    out["T-U"] = out["T"] - out["U"]
    if with_len:
        out["len"] = b[k + 2]
    return out


def main(path="results/gen.jsonl"):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(M.EMBEDDER)
    rows = M.load_rows(path)
    leak = M.load_leak_ids(str(HERE / "fig4_items.json"))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("blend") and r["arm"] in M.ARMS:
            by[str(r["pair_id"])][r["arm"]].append(r)
    items = sorted(i for i in by if i not in leak)
    assert len(items) == 18 and all(len(by[i][a]) >= M.MIN_SAMPLES for i in items for a in M.ARMS)

    keys, full, trunc, words = [], [], [], []
    for it in items:
        for arm in M.ARMS:
            for r in by[it][arm]:
                g = r["blend"]["generic_space"]
                w = g.split()
                keys.append((it, arm)); full.append(g); trunc.append(" ".join(w[:W])); words.append(len(w))
    enc = lambda xs: np.asarray(model.encode(xs, normalize_embeddings=True, show_progress_bar=False),
                                dtype=np.float32)
    Ef, Et = enc(full), enc(trunc)
    words = np.asarray(words)
    idx = defaultdict(list)
    for n, k in enumerate(keys):
        idx[k].append(n)
    arm_of = np.asarray([k[1] for k in keys]); item_of = np.asarray([k[0] for k in keys])

    print("POST-HOC EXPLORATORY length check (plan 559fae4). Cannot change any registered verdict.\n")
    print("=== Reproduction check: registered equal-n test on original embeddings ===")
    for t, c, name in PAIRS[:2]:
        s = M.equal_n_sensitivity(t, items, idx, Ef, control=c)["test"]
        print(f"  {name:9s} {t} - {c}: mean={s['mean']:+.4f} sign {s['positive']}+/{s['negative']}-/{s['ties']}")
    print("  (must equal registered PRIMARY +0.2059 17+/1-, SECONDARY +0.0881 15+/3-)\n")

    print(f"=== Length before and after truncation to W={W} words ===")
    for arm in M.ARMS:
        m = arm_of == arm
        print(f"  {arm:13s} n={m.sum():3d} mean words full={words[m].mean():5.1f} "
              f"truncated={np.minimum(words[m], W).mean():4.1f}  shorter than {W}: {(words[m] < W).sum()}")
    print()

    print(f"=== L1 truncation: registered equal-n test on first-{W}-word embeddings ===")
    for t, c, name in PAIRS:
        s = M.equal_n_sensitivity(t, items, idx, Et, control=c)["test"]
        surv = "SURVIVES (>=13/18)" if s["positive"] >= M.PREREG_K and s["n"] == M.PREREG_N else "does not survive"
        print(f"  {name:17s} {t} - {c}: mean={s['mean']:+.4f} sd={s['sd']:.4f} "
              f"sign {s['positive']}+/{s['negative']}-/{s['ties']} p={s['p_one_sided']:.4f}  -> {surv}")
    print()

    rho = np.asarray([M.rho(i, idx[keys[i]], Ef) for i in range(len(keys))], dtype=float)
    logw = np.log(words.astype(float))
    print("=== L4 regression: per-response within-arm rho ~ item FE + arm + log(words) ===")
    print(f"  item-cluster bootstrap, {BOOT} reps, seed {SEED}; 95% percentile CI")
    rng = np.random.default_rng(SEED)
    pos = {it: np.where(item_of == it)[0] for it in items}
    boots = {True: [], False: []}
    for _ in range(BOOT):
        draw = rng.choice(len(items), len(items), replace=True)
        sel = np.concatenate([pos[items[d]] for d in draw])
        lab = np.concatenate([np.full(len(pos[items[d]]), f"b{j}") for j, d in enumerate(draw)])
        for wl in (False, True):
            boots[wl].append(fit(rho[sel], lab, arm_of[sel], logw[sel], wl))
    for wl in (False, True):
        est = fit(rho, item_of, arm_of, logw, wl)
        print(f"  {'WITH' if wl else 'WITHOUT'} log(words):")
        for key, lbl in (("T", "cp_trained - direct"), ("U", "cp_untrained - direct"),
                         ("T-U", "cp_trained - cp_untrained"), ("len", "log(words) coefficient")):
            if key not in est:
                continue
            lo, hi = np.percentile([b[key] for b in boots[wl]], [2.5, 97.5])
            tag = "" if key == "len" else ("  -> SURVIVES (CI excludes 0)" if (lo > 0 or hi < 0) else "  -> CI includes 0")
            print(f"    {lbl:27s} {est[key]:+.4f}  [{lo:+.4f}, {hi:+.4f}]{tag}")
    print("\nInterpretation rule (fixed in the plan): L1 survives AND L4 CI excludes 0 -> not explained by"
          " length by two routes; both fail -> consistent with length; split -> ambiguous.")


if __name__ == "__main__":
    main(*sys.argv[1:])
