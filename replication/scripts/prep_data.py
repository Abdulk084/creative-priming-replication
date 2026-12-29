"""Prepare the training and evaluation prompt files.

    .venv/bin/python scripts/prep_data.py

Writes data/prepared/train_cp.jsonl (Infinite-Chats prompts kept by the paper's filter, minus the
prompts that overlap NoveltyBench and the discarded ids), data/prepared/noveltybench.jsonl (100 eval
prompts with judge components) and data/prepared/prep_report.json (counts, dropped ids, column names).

Steps after the paper's filter (both are our choices, see the GAP comments in cp/data.py):
  1. G20m overlap check: drop training prompts that match a NoveltyBench prompt exactly (after case and
     whitespace normalisation) or nearly (character ratio >= 0.9). Optional: --overlap_embed_model
     also drops prompts with embedding cosine > 0.95 (loads a model, so it is off by default).
  2. Owner rule R4: drop ids listed in data/prepared/discard_ids.json (read through cp/discard.py).
Only ids and counts are printed, never prompt texts. No model is loaded unless --overlap_embed_model
is given. All three files are written atomically (temp file, then rename).
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp import data  # noqa: E402


def wait_for(directory, timeout_s=600, interval_s=10):
    """Poll until the dataset's parquet files exist (the download may still be running)."""
    deadline = time.time() + timeout_s
    while True:
        try:
            return data._parquet_files(directory)
        except FileNotFoundError:
            if time.time() > deadline:
                raise
            print(f"waiting for {directory} ...", flush=True)
            time.sleep(interval_s)


def overlap_step(rows, eval_rows, embed_model=None, embed_threshold=data.EMBED_DUP_COS):
    """G20m: (kept rows, report dict). See cp.data.find_overlap for the rule."""
    ov = data.find_overlap(rows, eval_rows)
    drop = set(ov["drop_ids"])
    emb_report = {"run": False, "note": "skipped: no --overlap_embed_model given (needs a model)"}
    if embed_model:
        from cp.clients import Embedder

        embedder = Embedder(embed_model)
        hits, best = data.embedding_overlap(
            [r["id"] for r in rows], embedder.encode([r["prompt"] for r in rows]),
            [r["id"] for r in eval_rows], embedder.encode([r["prompt"] for r in eval_rows]),
            threshold=embed_threshold)
        drop |= {h["train_id"] for h in hits}
        emb_report = {"run": True, "model": embed_model, "threshold": embed_threshold,
                      "matches": hits, "max_cos": best}
    kept = [r for r in rows if r["id"] not in drop]
    report = {
        "rule": (f"exact after NFKC + casefold + whitespace collapse, or character ratio >= "
                 f"{data.NEAR_DUP_RATIO} after also removing punctuation"),
        "exact_matches": ov["exact"],
        "near_matches": ov["near"],
        "near_misses_not_dropped": {"ratio_range": [data.NEAR_MISS_RATIO, data.NEAR_DUP_RATIO],
                                    "pairs": ov["near_misses"]},
        "closest_ratios": ov["closest"],
        "embedding": emb_report,
        "contains_eval_prompt_reported_not_dropped": {
            "count": len(ov["contains"]), "min_eval_chars": data.CONTAIN_MIN_CHARS,
            "pairs": ov["contains"][:50]},
        "dropped_ids": sorted(drop),
        "dropped_count": len(drop),
    }
    return kept, report


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlap_embed_model", default=None,
                    help="also drop training prompts with embedding cosine > --overlap_embed_threshold to an "
                         "eval prompt (e.g. Qwen/Qwen3-Embedding-0.6B; loads the model). Default: off")
    ap.add_argument("--overlap_embed_threshold", type=float, default=data.EMBED_DUP_COS)
    ap.add_argument("--discard_file", default=None, help="default: cp/discard.py's path")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    wait_for(data.INFINITE_CHATS_DIR)
    wait_for(data.NOVELTYBENCH_DIR)

    # ---- eval prompts (first, so the overlap check can use them) ----
    nb = data.load_noveltybench_df()
    eval_rows = data.noveltybench_rows(nb)

    # ---- training prompts ----
    df = data.load_infinite_chats()
    combined = df[list(data.AXES)].sum(axis=1)
    sum_matches_column = bool((combined == df["filter_score"]).all())
    n_sum_only = int((combined >= data.MIN_SCORE).sum())
    kept = data.filter_creative(df)
    rows = data.training_rows(kept)
    n_paper_filter = len(rows)
    n_unique = len({r["prompt"] for r in rows})
    rows, overlap_report = overlap_step(rows, eval_rows, args.overlap_embed_model, args.overlap_embed_threshold)
    rows, discarded = data.drop_discarded(rows, args.discard_file)

    data.write_jsonl_atomic(data.TRAIN_JSONL, rows)
    data.write_jsonl_atomic(data.EVAL_JSONL, eval_rows)

    report = {
        "infinite_chats": {
            "rows": len(df),
            "columns": list(df.columns),
            "sum_of_axes_equals_filter_score": sum_matches_column,
            "kept_sum_ge_6_only": n_sum_only,
            "kept_sum_ge_6_and_well_formed": n_paper_filter,
            "paper_count": data.PAPER_TRAIN_COUNT,
            "matches_paper": n_paper_filter == data.PAPER_TRAIN_COUNT,
            "unique_prompt_texts": n_unique,
            "dropped_eval_overlap": overlap_report["dropped_count"],
            "dropped_discarded": len(discarded),
            "discarded_ids": discarded,
            "written_training_prompts": len(rows),
            "multi_turn_rows_kept": sum(r["n_turns"] > 2 for r in rows),
            "output": str(data.TRAIN_JSONL),
        },
        "eval_overlap_G20m": overlap_report,
        "noveltybench": {
            "rows": len(nb),
            "columns": list(nb.columns),
            "n_components_histogram": {
                str(k): sum(r["n_components"] == k for r in eval_rows) for k in (1, 2, 3)
            },
            "output": str(data.EVAL_JSONL),
        },
    }
    data.atomic_write_text(data.PREPARED_DIR / "prep_report.json", json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
