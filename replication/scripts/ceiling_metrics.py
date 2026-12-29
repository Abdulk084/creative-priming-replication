#!/usr/bin/env python3
"""Judge-free metrics for the ceiling check: Vendi, diversity, deviation and distinct from the saved embeddings and
clusters, with the same functions as the eval (cp.metrics), for any set of run dirs, on the prompts they all share.

Paired comparisons use per-prompt differences (mean and 95% CI over prompts, cp.metrics.mean_ci), so a subset of
prompts still gives a fair head-to-head. A check recomputes each finished run's Vendi from its files and compares it
with that run's own metrics_per_prompt.jsonl, so the free path is tied to the official numbers.

  .venv/bin/python scripts/ceiling_metrics.py --out results/adhoc/ceiling_haiku_metrics.json \\
      direct=runs/eval/direct cp_untrained=runs/eval/cp_untrained cp_dev_s200=runs/eval/cp_dev_s200 \\
      haiku_set64=runs/ceiling_haiku/eval_set64 haiku_indep=runs/ceiling_haiku/eval_indep
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cp import metrics as M  # noqa: E402

# Paper Table 1 (Qwen3-8B primer and answerer), Vendi; ours use Qwen3-1.7B. Source: results/EXPERIMENT_LOG.md.
PAPER_VENDI = {"direct": 2.12, "cp_untrained": 3.10, "cp_dev_s200": 6.12, "cp_nodev_s200": 5.39}


def read_jsonl(path):
    rows = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def per_prompt(run_dir, ref_dir):
    run_dir, ref_dir = Path(run_dir), Path(ref_dir)
    clusters = read_jsonl(run_dir / "clusters.jsonl")
    out = {}
    for emb_path in sorted((run_dir / "emb").glob("*.npy")):
        pid = emb_path.stem
        ref_path = ref_dir / "emb" / f"{pid}.npy"
        if not ref_path.exists():
            continue
        emb = np.load(emb_path).astype(np.float64)
        dist = M.pairwise_distances(emb)
        row = {"vendi": M.vendi_from_distances(dist), "diversity": M.diversity_from_distances(dist),
               "deviation": float(M.deviation(emb, np.load(ref_path)).mean())}
        if pid in clusters:
            row["distinct"] = M.count_distinct(clusters[pid]["labels"])
        out[pid] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=run_dir")
    ap.add_argument("--ref", default=str(ROOT / "runs" / "eval" / "direct"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = dict(x.split("=", 1) for x in args.runs)
    data = {name: per_prompt(d, args.ref) for name, d in runs.items()}

    # Tie to the official numbers: recomputed Vendi vs the run's own metrics_per_prompt.jsonl.
    checks = {}
    for name, d in runs.items():
        official = read_jsonl(Path(d) / "metrics_per_prompt.jsonl")
        both = [pid for pid in data[name] if pid in official]
        if both:
            diff = max(abs(data[name][p]["vendi"] - official[p]["vendi"]) for p in both)
            checks[name] = {"n": len(both), "max_abs_vendi_diff": diff}

    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    keys = ["vendi", "distinct", "diversity", "deviation"]
    table = {}
    for name in runs:
        table[name] = {}
        for k in keys:
            vals = [data[name][p][k] for p in common if k in data[name][p]]
            if len(vals) == len(common):
                m, ci = M.mean_ci(vals)
                table[name][k] = {"mean": m, "ci95": ci}
    paired = {}
    names = list(runs)
    for a in names:
        for b in names:
            if a == b:
                continue
            d = [data[a][p]["vendi"] - data[b][p]["vendi"] for p in common]
            m, ci = M.mean_ci(d)
            paired[f"{a} - {b}"] = {"vendi_mean_diff": m, "ci95": ci,
                                    "prompts_up": int(sum(x > 0 for x in d)), "n": len(d)}
    res = {"n_common_prompts": len(common), "common_ids": common, "table": table, "paired_vendi": paired,
           "checks_vs_official": checks, "paper_vendi_full_100": PAPER_VENDI}
    print(f"common prompts: {len(common)}")
    print(f"{'run':<16}" + "".join(f"{k:>18}" for k in keys))
    for name in runs:
        cells = "".join(f"{table[name][k]['mean']:>11.3f} ±{table[name][k]['ci95']:<5.2f}" if k in table[name]
                        else f"{'-':>18}" for k in keys)
        print(f"{name:<16}{cells}")
    print("checks vs official:", json.dumps(checks))
    for k, v in paired.items():
        if not k.startswith(("direct", "cp_")):
            print(f"{k:<32} {v['vendi_mean_diff']:+.3f} ± {v['ci95']:.3f}  up on {v['prompts_up']}/{v['n']}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
