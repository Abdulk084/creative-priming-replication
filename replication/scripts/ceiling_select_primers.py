#!/usr/bin/env python3
"""Plan arm, step 3: keep the n most varied primers of each prompt's pool (section 29c). CPU only.

Embeds the pool with the eval's embedder (jina-embeddings-v5-text-small) and greedily picks n primers that maximise
the primer-set Vendi score (the same kernel as the eval: K = 1 - min(1, 1 - cos)): start with the primer least
similar to the rest, then add, one at a time, the candidate that gives the largest Vendi. Only primer texts are
used: no answers, embeddings of answers, or eval metrics, so this is extra compute on the primer side only.

  .venv/bin/python scripts/ceiling_select_primers.py --pool runs/ceiling_haiku/plan/pool.jsonl \\
      --out runs/ceiling_haiku/plan/primers.jsonl --n 64
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceiling_primer_diversity import cpu_only  # noqa: E402


def vendi_of_kernel(K):
    w = np.linalg.eigvalsh(K / K.shape[0])
    w = w[w > 0]
    return float(np.exp(-(w * np.log(w)).sum()))


def greedy_select(emb, n):
    K = 1.0 - np.minimum(1.0, 1.0 - emb @ emb.T)
    chosen = [int(np.argmin(K.sum(1)))]
    rest = set(range(len(emb))) - set(chosen)
    while len(chosen) < n:
        best, best_v = None, -1.0
        for c in sorted(rest):
            idx = chosen + [c]
            v = vendi_of_kernel(K[np.ix_(idx, idx)])
            if v > best_v:
                best, best_v = c, v
        chosen.append(best)
        rest.remove(best)
    return chosen, K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--embed_model", default="jinaai/jina-embeddings-v5-text-small")
    args = ap.parse_args()
    cpu_only(args.threads)
    from cp.clients import Embedder

    rows = [json.loads(line) for line in Path(args.pool).read_text().splitlines() if line.strip()]
    emb_model = Embedder(args.embed_model, batch_size=32)
    out, stats = [], {}
    for r in rows:
        if len(r["primers"]) < args.n:
            print(f"{r['id']}: pool of {len(r['primers'])} < {args.n}, skipped", flush=True)
            continue
        emb = emb_model.encode(r["primers"]).astype(np.float64)
        chosen, K = greedy_select(emb, args.n)
        first = list(range(args.n))
        stats[r["id"]] = {"pool": len(r["primers"]), "vendi_selected": vendi_of_kernel(K[np.ix_(chosen, chosen)]),
                          "vendi_first_n": vendi_of_kernel(K[np.ix_(first, first)]),
                          "vendi_pool": vendi_of_kernel(K), "chosen": chosen}
        out.append({"id": r["id"], "prompt": r["prompt"], "primers": [r["primers"][i] for i in chosen],
                    "directions": [r["directions"][i] for i in chosen]})
        s = stats[r["id"]]
        print(f"{r['id']}: primer Vendi first {args.n} {s['vendi_first_n']:.2f} -> selected {s['vendi_selected']:.2f}",
              flush=True)
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    sel = [s["vendi_selected"] for s in stats.values()]
    fst = [s["vendi_first_n"] for s in stats.values()]
    summary = {"n_prompts": len(stats), "mean_vendi_selected": float(np.mean(sel)),
               "mean_vendi_first_n": float(np.mean(fst)), "per_prompt": stats}
    Path(args.out).with_name("selection.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(stats)} prompts: primer Vendi first {args.n} {np.mean(fst):.2f} -> selected {np.mean(sel):.2f}")


if __name__ == "__main__":
    main()
