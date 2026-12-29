"""Collect every NoveltyBench eval (runs/eval/*/summary.json) into results/RESULTS.md, in the style of the paper's
Table 1, with the paper's published numbers for the same method next to ours and a list of our deviations.

    .venv/bin/python scripts/summarize_results.py [--eval_root runs/eval] [--out results/RESULTS.md]

The paper's numbers are read from its LaTeX source (paper/source/main.tex) at the cited lines, so nothing is copied
by hand: Table 1 ("tab:eval-comparison", lines 495 to 507) and, for DARLING at the CP data budget, the 2-epoch rows
of Table "tab:darling-epochs" (lines 1987 and 1994). Each cited line is checked to hold the expected row label.
Our numbers use the paper's scale: diversity and deviation x 100 (paper line 476), everything else as computed.
95% CIs are shown for the atomic and filtered metrics, as in the paper; AUC and VUS have none (GAP: G19). For the
direct (reference) run, deviation and every deviation-filtered metric are 0 by construction and shown as "-".
Only ids, counts and metrics are read; no prompt or response text.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAPER_TEX = ROOT / "paper" / "source" / "main.tex"
GAPS_MD = ROOT / "gaps" / "GAPS.md"

# (metric key in summary.json, column label, scale, decimals, the paper shows a CI)
COLUMNS = [
    ("diversity", "Resp. Diversity", 100.0, 1, True),
    ("quality", "Quality", 1.0, 1, True),
    ("deviation", "Deviation", 100.0, 1, True),
    ("vendi", "Vendi", 1.0, 2, True),
    ("distinct", "Distinct Clusters", 1.0, 1, True),
    ("filtered_vendi", "Filt. Vendi", 1.0, 2, True),
    ("filtered_distinct", "Filt. Distinct", 1.0, 2, True),
    ("auc_dev_vendi", "AUC-dev Vendi", 1.0, 3, False),
    ("auc_dev_distinct", "AUC-dev Dist.", 1.0, 2, False),
    ("auc_qual_vendi", "AUC-qual Vendi", 1.0, 1, False),
    ("auc_qual_distinct", "AUC-qual Dist.", 1.0, 1, False),
    ("vus_vendi", "VUS Vendi", 1.0, 1, False),
    ("vus_distinct", "VUS Dist.", 1.0, 1, False),
]
COMPOUND = [c[0] for c in COLUMNS[5:]]
DEVIATION_DERIVED = {"deviation", *COMPOUND}  # 0 by construction for the direct run itself

# Paper rows: key -> (table label, main.tex line, text the line must contain, row label as in the paper)
PAPER_ROWS = {
    "reference": ("Table 1", 495, "Reference", "Qwen3-8B (Reference)"),
    "cp_untrained": ("Table 1", 497, "Untrained", "CP (Untrained)"),
    "dgrpo": ("Table 1", 500, "DGRPO", "DGRPO"),
    "darling": ("Table 1", 501, "DARLING", "DARLING (10 epochs)"),
    "cp": ("Table 1", 502, "\\cp", "CP"),
    "dgrpo_dev": ("Table 1", 505, "DGRPO", "DGRPO + Deviation"),
    "darling_dev": ("Table 1", 506, "DARLING", "DARLING + Deviation (10 epochs)"),
    "cp_dev": ("Table 1", 507, "\\cp", "CP + Deviation"),
    "darling_2ep": ("Table darling-epochs", 1987, "& 2 ", "DARLING, 2 epochs"),
    "darling_dev_2ep": ("Table darling-epochs", 1994, "& 2 ", "DARLING + Deviation, 2 epochs"),
}

# Our eval runs (runs/eval/<name>), in the order of the report. paper: the paper rows to compare with; a
# (no deviation, with deviation) pair is resolved from the training config's use_deviation setting.
# GAP: our choice of comparison rows. DARLING at step 200 has the CP data budget, so it is set next to the paper's
# 2-epoch DARLING rows (tab:darling-epochs); DARLING at step 1000 (5x budget) next to Table 1's 10-epoch rows. The CP
# checkpoints at steps 100 and 175 have no paper row of their own; they are shown next to the final CP + Deviation row.
OUR_RUNS = [
    {"name": "direct", "label": "Direct (reference)", "block": "Untrained", "paper": "reference"},
    {"name": "cp_untrained", "label": "CP untrained", "block": "Untrained", "paper": "cp_untrained"},
    {"name": "dgrpo_s200", "label": "DGRPO, step 200", "block": "Baselines", "paper": ("dgrpo", "dgrpo_dev"),
     "config": "configs/dgrpo_small_lora.yaml"},
    {"name": "dgrpo_seed1_s200", "label": "DGRPO, step 200, second seed (seed 1)", "block": "Baselines",
     "paper": ("dgrpo", "dgrpo_dev"), "config": "configs/dgrpo_small_lora.yaml"},
    {"name": "darling_s200", "label": "DARLING, step 200 (CP data budget)", "block": "Baselines",
     "paper": ("darling_2ep", "darling_dev_2ep"), "config": "configs/darling_small_lora.yaml"},
    {"name": "darling_s1000", "label": "DARLING, step 1000 (5x budget)", "block": "Baselines",
     "paper": ("darling", "darling_dev"), "config": "configs/darling_small_lora.yaml"},
    {"name": "cp_nodev_s200", "label": "CP no deviation, step 200", "block": "CP", "paper": "cp",
     "config": "configs/cp_small_lora_nodev.yaml"},
    {"name": "cp_dev_s200", "label": "CP + deviation, step 200", "block": "CP", "paper": "cp_dev",
     "config": "configs/cp_small_lora_fallback.yaml"},
    {"name": "cp_dev_s175", "label": "CP + deviation, step 175", "block": "CP checkpoints", "paper": "cp_dev",
     "config": "configs/cp_small_lora_fallback.yaml"},
    {"name": "cp_dev_s100", "label": "CP + deviation, step 100", "block": "CP checkpoints", "paper": "cp_dev",
     "config": "configs/cp_small_lora_fallback.yaml"},
]

# Deviations from the paper that hold for every row (plus every GAPS.md item marked high sensitivity, added below).
FIXED_DEVIATIONS = [
    ("Model size", "Qwen3-1.7B primer and response models; the paper uses Qwen3-8B for both (first planned for a 48 GB "
     "Mac, kept on the GPUs for the budget). The reward model (Skywork-Reward-V2-Llama-3.1-8B), training embedder, "
     "graders and eval scorers are the paper's."),
    ("Full fine-tuning (the paper does not say)", "every trained model in this table (CP, DGRPO, DARLING) is fully "
     "fine-tuned on H100 GPUs at the paper's lr 1e-6: fp32 master weights, bf16 mixed precision (autocast). The paper "
     "does not state full fine-tuning vs LoRA; full fine-tuning is our assumption. A separate LoRA run on the Mac "
     "(r 64, lr 1e-5) is not in this table."),
    ("Batch B = 8 prompts per step instead of 256", "8 prompts x 8 primers x 8 responses per step, 200 steps (about "
     "1,600 training prompts, each seen once) against the paper's 2 epochs over 21,075 prompts (about 165 updates). "
     "DARLING: 1000 steps (5x, as the paper's 10 vs 2 epochs). The per-step learning signal is about 5.7x noisier."),
    ("Eval serving of trained models", "the fp32 exports are served by vLLM in bf16, like the base model. Checked on "
     "DGRPO step 200 (lambda_manual/checks/bf16_behaviour.py, 32 of its own answers, 10,025 tokens): the bf16 model "
     "matches the training-time forward pass (fp32 weights under bf16 autocast) at KL 0.001 nats/token with 99.1% "
     "of top-1 tokens equal, so the eval measures the policy that training sampled from and optimised. About 90% of "
     "the fp32 weight update is below bf16 resolution (checks/bf16_survival.py) and never reached that forward pass; "
     "the same weights run in pure fp32 would be a different policy (KL 0.15 from the bf16 one) that training never "
     "sampled."),
    ("Graders", "the paper's Llama-3.3-70B (training) and Qwen3-235B-A22B-2507 (eval) through OpenRouter, each "
     "pinned to one DeepInfra fp8 endpoint (G21): greedy but not bit-repeatable."),
    ("Training data", "owner rules: prompts flagged by the minors check (G22) or refused by the grader are swapped "
     "out; adult content is not filtered (as in the paper)."),
]


# --------------------------------------------------------------------------------------------------------------
# The paper's numbers, parsed from the LaTeX source
# --------------------------------------------------------------------------------------------------------------

def _strip_bold(cell):
    """Remove \\textbf{...} (the paper's best-value marks), inside a \\stat{...}{...} or around a whole cell."""
    prev = None
    while prev != cell:
        prev, cell = cell, re.sub(r"\\textbf\{([^{}]*)\}", r"\1", cell).strip()
        if cell.startswith("\\textbf{") and cell.endswith("}"):
            cell = cell[len("\\textbf{"):-1].strip()
    return cell


def parse_cell(cell):
    """'\\stat{12.3}{1.6}' -> {"mean": 12.3, "ci": 1.6, "text": "12.3 ± 1.6"}; '0.819' -> ci None; '-' -> None.
    "text" is the number exactly as the paper prints it."""
    cell = _strip_bold(cell.strip())
    if cell in ("-", ""):
        return None
    m = re.fullmatch(r"\\stat\{([-0-9.]+)\}\{([-0-9.]+)\}", cell)
    if m:
        return {"mean": float(m.group(1)), "ci": float(m.group(2)), "text": f"{m.group(1)} ± {m.group(2)}"}
    if not re.fullmatch(r"[-0-9.]+", cell):
        raise ValueError(f"cannot read the table cell {cell!r}")
    return {"mean": float(cell), "ci": None, "text": cell}


def parse_paper_row(lines, line_no, must_contain):
    """The 13 metric cells of one table row of main.tex (1-based line number), checked against its label."""
    text = lines[line_no - 1]
    if must_contain not in text:
        raise ValueError(f"main.tex line {line_no} does not hold the expected row ({must_contain!r})")
    body = text.strip()
    if body.endswith("\\\\"):
        body = body[:-2]
    cells = [c.strip() for c in body.split("&")]
    values = cells[-13:]
    if len(values) != 13:
        raise ValueError(f"main.tex line {line_no}: expected 13 metric cells, found {len(values)}")
    return {key: parse_cell(v) for (key, *_), v in zip(COLUMNS, values)}


def load_paper_rows(tex_path=PAPER_TEX):
    lines = Path(tex_path).read_text(encoding="utf-8").splitlines()
    return {key: {"table": t, "line": n, "label": label, "values": parse_paper_row(lines, n, must)}
            for key, (t, n, must, label) in PAPER_ROWS.items()}


# --------------------------------------------------------------------------------------------------------------
# Our runs
# --------------------------------------------------------------------------------------------------------------

def load_run(run_dir):
    run_dir = Path(run_dir)
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    try:
        eval_args = json.loads((run_dir / "eval_args.json").read_text())
    except (OSError, ValueError):
        eval_args = {}
    return {"dir": run_dir, "summary": summary, "eval_args": eval_args,
            "mtime": (run_dir / "summary.json").stat().st_mtime}


def use_deviation_of(config_path):
    """True / False from a training config (use_deviation, or deviation), None if unknown."""
    try:
        import yaml

        cfg = yaml.safe_load((ROOT / config_path).read_text()) or {}
    except (OSError, ValueError):
        return None
    except Exception:  # noqa: BLE001 (a YAML error: unknown)
        return None
    for key in ("use_deviation", "deviation", "with_deviation"):
        if key in cfg and isinstance(cfg[key], bool):
            return cfg[key]
    return None


def paper_keys_for(spec):
    """The paper rows to show under our run, and a note when the deviation variant is not known."""
    p = spec["paper"]
    if isinstance(p, str):
        return [p], None
    dev = use_deviation_of(spec["config"]) if spec.get("config") else None
    if dev is None:
        return list(p), f"deviation setting of {spec.get('config')} unknown: both paper variants shown"
    return [p[1] if dev else p[0]], None


def fmt(value, ci, decimals, show_ci):
    if value is None:
        return "-"
    s = f"{value:.{decimals}f}"
    if show_ci and ci is not None and ci == ci:  # ci == ci is False for NaN
        s += f" ± {ci:.{decimals}f}"
    return s


def our_cells(run, is_reference):
    metrics = run["summary"].get("metrics") or {}
    cells = []
    for key, _, scale, dec, show_ci in COLUMNS:
        m = metrics.get(key)
        if m is None or (is_reference and key in DEVIATION_DERIVED):
            cells.append("-")
        else:
            ci = m.get("ci95")
            cells.append(fmt(m["mean"] * scale, None if ci is None else ci * scale, dec, show_ci))
    return cells


def paper_cells(row):
    return ["-" if row["values"][key] is None else row["values"][key]["text"] for key, *_ in COLUMNS]


def high_sensitivity_gaps(gaps_path=GAPS_MD):
    """(gap, final choice) for every row of the GAPS.md summary table whose sensitivity is "high"."""
    out = []
    for line in Path(gaps_path).read_text(encoding="utf-8").splitlines():
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) == 4 and re.match(r"^G\d+[a-z]?\b", cols[0]) and cols[3].lower() == "high":
            out.append((cols[0], cols[1]))
    return out


def headline_checks(runs_by_name, paper):
    """Per block of Table 1: among the trained methods we have evaluated, is the method with the highest value of
    each compound metric the same one as in the paper (for the same methods)? A baseline goes into the block of the
    deviation variant its training config uses (both blocks if unknown)."""
    dev = {"dgrpo": use_deviation_of("configs/dgrpo_small_lora.yaml"),
           "darling": use_deviation_of("configs/darling_small_lora.yaml")}
    lines = []
    for title, want_dev, cp_run, cp_row in (("No deviation", False, "cp_nodev_s200", "cp"),
                                            ("With deviation", True, "cp_dev_s200", "cp_dev")):
        members = [("CP", cp_run, cp_row)]
        for lab, run, base in (("DGRPO", "dgrpo_s200", "dgrpo"), ("DARLING", "darling_s1000", "darling")):
            if dev[base] is None or dev[base] == want_dev:
                members.append((lab, run, base + ("_dev" if want_dev else "")))
        present = [(lab, runs_by_name[r], row) for lab, r, row in members if r in runs_by_name]
        if len(present) < 2:
            lines.append(f"- {title}: fewer than two trained methods of this block are evaluated yet.")
            continue

        def ours_value(item, key):
            m = (item[1]["summary"].get("metrics") or {}).get(key)
            return float("-inf") if m is None else m["mean"]

        agree, detail = 0, []
        for key in COMPOUND:
            ours_best = max(present, key=lambda x: ours_value(x, key))[0]
            paper_best = max(present, key=lambda x: paper[x[2]]["values"][key]["mean"])[0]
            agree += ours_best == paper_best
            detail.append(f"{key} {ours_best}{'' if ours_best == paper_best else ' (paper: ' + paper_best + ')'}")
        lines.append(f"- {title}, {' vs '.join(p[0] for p in present)} (paper lines "
                     f"{', '.join(str(paper[p[2]]['line']) for p in present)}): the best method is the paper's on "
                     f"{agree} of {len(COMPOUND)} compound metrics. Best per metric: {'; '.join(detail)}.")
    return lines


def build_report(eval_root, tex_path=PAPER_TEX, gaps_path=GAPS_MD):
    eval_root = Path(eval_root)
    paper = load_paper_rows(tex_path)
    runs = {}
    if eval_root.exists():
        for d in sorted(p for p in eval_root.iterdir() if p.is_dir()):
            r = load_run(d)
            if r is not None:
                runs[d.name] = r
    header = "| Run | Source | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|" + "---|" * (len(COLUMNS) + 2)
    out = ["# Creative Priming replication: NoveltyBench results", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M')} by scripts/summarize_results.py from "
           f"{eval_root.relative_to(ROOT) if eval_root.is_relative_to(ROOT) else eval_root}/*/summary.json.", "",
           "Each of our rows (**ours**) is followed by the paper's published row for the same method (*paper*, with "
           "its table and the line of paper/source/main.tex). The paper's models are Qwen3-8B, ours Qwen3-1.7B, so "
           "compare orderings and gaps between methods, not absolute values. Diversity and deviation are x 100; "
           "cells show mean ± 95% CI over the 100 prompts where the paper shows one. Metric definitions: paper "
           "section 5 and appendix (main.tex lines 432-460, 1140-1165).", "",
           "## Table 1 style results", ""]
    known = {s["name"] for s in OUR_RUNS}
    pending = []
    block = None
    table_rows = []
    for spec in OUR_RUNS:
        run = runs.get(spec["name"])
        if run is None:
            pending.append(spec)
            continue
        if spec["block"] != block:
            block = spec["block"]
            table_rows.append(f"| **{block}** | | " + " | ".join("" for _ in COLUMNS) + " |")
        name = run["eval_args"].get("name") or spec["label"]
        n = run["summary"].get("n_prompts")
        table_rows.append(f"| **{spec['label']}** ({name}; n = {n}) | ours | "
                          + " | ".join(our_cells(run, spec["name"] == "direct")) + " |")
        keys, note = paper_keys_for(spec)
        for k in keys:
            row = paper[k]
            table_rows.append(f"| *{row['label']}*{' (' + note + ')' if note else ''} | *paper, {row['table']}, "
                              f"main.tex line {row['line']}* | " + " | ".join(paper_cells(row)) + " |")
    extra = sorted(set(runs) - known)
    for name in extra:
        run = runs[name]
        table_rows.append(f"| **{name}** (not a planned run) | ours | " + " | ".join(our_cells(run, False)) + " |")
    if table_rows:
        out += [header, sep, *table_rows, ""]
    else:
        out += ["No eval run has a summary.json yet.", ""]
    if pending:
        out += ["Not evaluated yet: " + ", ".join(f"{s['name']} ({s['label']})" for s in pending) + ".", ""]

    out += ["## Run details", "", "| Run | Prompts | Judge failures (scored 0) | Reference failures | Eval-judge cost "
            "| Judge | Summary written |", "|---|---|---|---|---|---|---|"]
    for name, run in runs.items():
        s = run["summary"]
        jf = s.get("judge_failures") or {}
        cost = (s.get("judge_cost") or {}).get("usd_total")
        judge = run["eval_args"].get("judge_name") or run["eval_args"].get("judge_model") or "-"
        out.append(f"| {name} | {s.get('n_prompts')} | {jf.get('responses_failed')}/{jf.get('responses_total')} | "
                   f"{jf.get('reference_responses_failed')} | {'-' if cost is None else f'${cost:.2f}'} | {judge} | "
                   f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(run['mtime']))} |")
    out += ["", "## Headline check (the paper's claim: CP leads the compound metrics)", "",
            *headline_checks(runs, paper), ""]

    out += ["## Deviations from the paper", "",
            "Every number above comes from a smaller and cheaper setup than the paper's. The main differences:", ""]
    out += [f"- **{title}:** {text}" for title, text in FIXED_DEVIATIONS]
    out += ["", "Gaps the paper leaves open whose choice matters most (sensitivity \"high\" in gaps/GAPS.md):", ""]
    out += [f"- **{gap}:** {choice}" for gap, choice in high_sensitivity_gaps(gaps_path)]
    out += ["", "Every other choice is in gaps/GAPS.md and gaps/chosen_config.json.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_root", default=str(ROOT / "runs" / "eval"))
    ap.add_argument("--out", default=str(ROOT / "results" / "RESULTS.md"))
    args = ap.parse_args(argv)
    from cp.data import atomic_write_text

    text = build_report(args.eval_root)
    atomic_write_text(args.out, text)
    n = text.count("| ours |")
    print(f"wrote {args.out} ({n} evaluated runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
