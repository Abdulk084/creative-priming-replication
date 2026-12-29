#!/usr/bin/env python3
"""How varied are the primers themselves? Vendi of each prompt's 64 primers, with the eval's embedder (CPU only),
for the primers saved in eval generations (cp_untrained, cp_dev_s200, ...) and the Haiku primer files.

  .venv/bin/python scripts/ceiling_primer_diversity.py --out results/adhoc/ceiling_primer_diversity.json \\
      cp_untrained=runs/eval/cp_untrained/generations.jsonl cp_dev_s200=runs/eval/cp_dev_s200/generations.jsonl \\
      haiku_set64=runs/ceiling_haiku/set64/primers.jsonl haiku_indep=runs/ceiling_haiku/indep/primers.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cpu_only(threads):
    import torch

    def _off(orig):
        def no():
            return False
        no.__wrapped__ = orig
        return no

    torch.backends.mps.is_available = _off(torch.backends.mps.is_available)
    torch.cuda.is_available = _off(torch.cuda.is_available)
    torch.set_num_threads(threads)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="name=jsonl with id and primers per line")
    ap.add_argument("--embed_model", default="jinaai/jina-embeddings-v5-text-small")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cpu_only(args.threads)
    from cp import metrics as M
    from cp.clients import Embedder

    srcs = {}
    for s in args.sources:
        name, path = s.split("=", 1)
        rows = {}
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("primers") and len(r["primers"]) == 64:
                    rows[r["id"]] = r["primers"]
        srcs[name] = rows
    common = sorted(set.intersection(*[set(v) for v in srcs.values()]))
    emb = Embedder(args.embed_model, batch_size=32)
    per = {name: {} for name in srcs}
    words = {}
    for name, rows in srcs.items():
        for pid in common:
            per[name][pid] = M.vendi_score(emb.encode(rows[pid]))
        words[name] = float(np.mean([len(t.split()) for pid in common for t in rows[pid]]))
    table = {name: dict(zip(("mean", "ci95"), M.mean_ci([per[name][p] for p in common]))) for name in srcs}
    print(f"common prompts: {len(common)}")
    for name in srcs:
        print(f"{name:<16} primer Vendi {table[name]['mean']:6.2f} ± {table[name]['ci95']:.2f}   words {words[name]:5.1f}")
    if args.out:
        Path(args.out).write_text(json.dumps({"n_common": len(common), "table": table, "mean_words": words,
                                              "per_prompt": per}, indent=2))


if __name__ == "__main__":
    main()
