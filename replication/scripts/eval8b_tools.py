#!/usr/bin/env python3
"""Small helpers for the 8B test driver (runs/eval8b/run_8b.sh; EXPERIMENT_LOG section 29g).

  sanity RUN_DIR [MIN_PROMPTS]  checks a run's answers: every prompt has 64, at most 5% empty, at most 5% cut at
                                max_tokens (earlier runs: 0.0-0.6%), and thinking really on (at least 95% of answers
                                have reasoning_chars > 0; MLX runs so far: 100%). Exit 0 = ok, 3 = failed.
  choose                        the PRE-REGISTERED primer choice for the 8B set arm (logged before any 8B answer
                                existed): the arm with the higher official filtered Vendi on the 1.7B answerer
                                (runs/ceiling_haiku/eval_plan vs eval_set64 summary.json, each counted only with all
                                100 prompts); set64 if either is missing or tied. Written ONCE to
                                runs/eval8b/primer_choice.json; later calls reuse it, so a rerun can never switch arms.
  checkset RUN_DIR PRIMERS      exit 3 if any answered row in RUN_DIR/generations.jsonl used other primers than the file.
  cost RUN_DIR                  judge spend so far from RUN_DIR/judge_cost_ledger.jsonl (plain reader, read-only; a
                                half-written last line is skipped). Prints dollars.
  peak LOG                      peak MB in a footprint log written by run_8b.sh (lines "date time MB").
  validate RUN_DIR [REF]        exit 3 unless summary.json covers 100 prompts on every metric (and its reference_run
                                is REF when given).
  compare                       writes results/adhoc/eval8b_comparison.{json,md}: the two 8B runs' official summaries
                                next to the paper's Table 1 rows, with a calibration line and the disclosures.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "runs" / "ceiling_haiku"
OUT = ROOT / "runs" / "eval8b"
CHOICE = OUT / "primer_choice.json"

# Paper Table 1 (main.tex lines 495-507), Qwen3-8B answers every row. Diversity and deviation are printed x100.
# Tuples are (mean, 95% CI half-width) where the paper gives one and we use it for the calibration line.
PAPER = {
    "paper: Qwen3-8B direct": {"quality": (90.5, 1.4), "diversity": 12.3, "vendi": (2.12, 0.19),
                               "distinct": (18.1, 3.4)},
    "paper: CP untrained": {"quality": 91.7, "diversity": 20.6, "deviation": 13.1, "vendi": 3.10, "distinct": 20.0,
                            "filtered_vendi": 1.48, "filtered_distinct": 4.53, "vus_vendi": 69.3},
    "paper: CP (no deviation)": {"quality": 88.2, "diversity": 31.2, "deviation": 21.2, "vendi": 5.39,
                                 "distinct": 39.5, "filtered_vendi": 4.04, "filtered_distinct": 16.1,
                                 "vus_vendi": 160.0},
    "paper: CP + deviation": {"quality": 85.7, "diversity": 33.4, "deviation": 25.0, "vendi": 6.12, "distinct": 45.3,
                              "filtered_vendi": 4.70, "filtered_distinct": 22.8, "vus_vendi": 186.5},
}
KEYS = ["quality", "diversity", "deviation", "vendi", "distinct", "filtered_vendi", "filtered_distinct", "vus_vendi"]
SCALE = {"diversity": 100.0, "deviation": 100.0}  # the paper prints both x100 (eval_noveltybench's table does too)
REF_ONLY = {"deviation", "filtered_vendi", "filtered_distinct", "vus_vendi"}  # 0 by construction on a direct row


def _rows(path):
    out = []
    for line in Path(path).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def sanity(run_dir, min_prompts=1):
    rows = _rows(Path(run_dir) / "generations.jsonl")
    if len(rows) < min_prompts:
        print(f"[sanity] only {len(rows)} prompts written")
        return 3
    resp = [r for row in rows for r in row["responses"]]
    fin = [f for row in rows for f in (row.get("finish_reasons") or [])]
    rc = [c for row in rows for c in (row.get("reasoning_chars") or [])]
    bad_n = [row["id"] for row in rows if len(row["responses"]) != 64]
    n = max(1, len(resp))
    empty = sum(1 for r in resp if not r.strip()) / n
    cut = sum(1 for f in fin if f == "length") / max(1, len(fin))
    think = sum(1 for c in rc if c > 0) / max(1, len(rc))
    words = sum(len(r.split()) for r in resp) / n
    print(f"[sanity] {len(rows)} prompts, {len(resp)} answers: empty {empty:.1%}, cut at max_tokens {cut:.1%}, "
          f"thinking present {think:.1%}, mean words {words:.0f}, prompts without 64 answers {bad_n}")
    ok = not bad_n and empty <= 0.05 and cut <= 0.05 and bool(rc) and think >= 0.95
    print("[sanity] OK" if ok else "[sanity] FAILED")
    return 0 if ok else 3


def _fv(path):
    try:
        d = json.loads(path.read_text())
        m = d["metrics"]["filtered_vendi"]
        return m["mean"] if d.get("n_prompts") == 100 and m.get("n") == 100 else None
    except (OSError, KeyError, ValueError):
        return None


def choose():
    if CHOICE.exists():  # sticky: the first decision stands for every rerun
        print(json.loads(CHOICE.read_text())["primers_file"])
        return 0
    s, p = _fv(H / "eval_set64" / "summary.json"), _fv(H / "eval_plan" / "summary.json")
    arm = "plan" if (s is not None and p is not None and p > s) else "set64"
    decision = {"rule": "higher official filtered Vendi on the 1.7B answerer (100 prompts); set64 if either is "
                        "missing or tied (pre-registered, EXPERIMENT_LOG 29g)",
                "set64_filtered_vendi_1p7b": s, "plan_filtered_vendi_1p7b": p, "chosen": arm,
                "primers_file": str(H / arm / "primers.jsonl"),
                "note": "selection uses the same 100 NoveltyBench prompts; disclose as a selected arm"}
    OUT.mkdir(parents=True, exist_ok=True)
    CHOICE.write_text(json.dumps(decision, indent=2))
    print(decision["primers_file"])
    return 0


def checkset(run_dir, primers_file):
    want = {r["id"]: r["primers"] for r in _rows(primers_file)}
    gen = Path(run_dir) / "generations.jsonl"
    if not gen.exists():
        return 0
    bad = [r["id"] for r in _rows(gen) if r.get("primers") != want.get(r["id"])]
    if bad:
        print(f"[checkset] {len(bad)} answered prompts used other primers than {primers_file}: {bad[:5]}")
        return 3
    return 0


def cost(run_dir):
    ledger = Path(run_dir) / "judge_cost_ledger.jsonl"
    total = 0.0
    if ledger.exists():
        for r in _rows(ledger):
            total += float(r.get("cost") or 0.0)
    print(f"{total:.4f}")
    return 0


def peak(log):
    vals = []
    try:
        for line in Path(log).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                try:
                    vals.append(float(parts[2]))
                except ValueError:
                    pass
    except OSError:
        pass
    print(int(max(vals)) if vals else 0)
    return 0


def _invalid(run_dir, ref=None):
    try:
        d = json.loads((Path(run_dir) / "summary.json").read_text())
    except (OSError, ValueError) as err:
        return f"no summary ({err})"
    if d.get("n_prompts") != 100:
        return f"n_prompts {d.get('n_prompts')}"
    m = d.get("metrics", {})
    short = [k for k in KEYS if isinstance(m.get(k), dict) and m[k].get("n") != 100]
    need = ["quality", "vendi", "distinct", "diversity"] + (["deviation", "filtered_vendi", "filtered_distinct",
                                                             "vus_vendi"] if ref else [])
    missing = [k for k in need if k not in m]
    if short or missing:
        return f"metrics not on 100 prompts {short}, missing {missing}"
    if ref is not None and d.get("reference_run") != ref:
        return f"reference_run {d.get('reference_run')} != {ref}"
    return None


def validate(run_dir, ref=None):
    why = _invalid(run_dir, ref)
    print(f"[validate] {run_dir}: " + ("OK" if why is None else f"INVALID: {why}"))
    return 0 if why is None else 3


def compare():
    rows = {k: dict(v) for k, v in PAPER.items()}
    ours = (("ours: Qwen3-8B direct (Mac, mlx_lm)", OUT / "direct", None),
            ("ours: Haiku set primers, Qwen3-8B answers (no training)", OUT / "haiku_set", "runs/eval8b/direct"))
    notes = []
    for name, d, ref in ours:
        why = _invalid(d, ref)
        if why:
            rows[name] = {"INVALID": why}
            notes.append(f"{name}: INVALID ({why}); not comparable with the paper")
            continue
        s = json.loads((d / "summary.json").read_text())
        m = s["metrics"]
        row = {}
        for k in KEYS:
            if k not in m or m[k] is None or (ref is None and k in REF_ONLY):
                continue
            sc = SCALE.get(k, 1.0)
            row[k] = (m[k]["mean"] * sc, m[k]["ci95"] * sc) if isinstance(m[k], dict) else m[k] * sc
        row["judge_failures"] = s.get("judge_failures", {}).get("responses_failed")
        row["judge_usd"] = s.get("judge_cost", {}).get("usd_total")
        rows[name] = row
    # Calibration: is our 8B direct inside the paper's 95% CI on the numbers the paper gives CIs for?
    ours_d = rows["ours: Qwen3-8B direct (Mac, mlx_lm)"]
    if "INVALID" not in ours_d:
        for k in ("quality", "vendi", "distinct"):
            pm, pc = PAPER["paper: Qwen3-8B direct"][k]
            v = ours_d.get(k)
            om = v[0] if isinstance(v, tuple) else v
            if om is not None:
                notes.append(f"calibration {k}: ours {om:.2f} vs paper {pm} ± {pc} -> "
                             f"{'inside' if abs(om - pm) <= pc else 'OUTSIDE'} the paper's 95% CI")
    notes.append("answers: mlx_lm 0.32.2 on an M4 Pro, top-k off (the paper does not state its top-k; GAPS G20a); "
                 "judge Qwen3-235B-A22B-2507 on DeepInfra fp8 (the paper does not state precision)")
    if CHOICE.exists():
        c = json.loads(CHOICE.read_text())
        notes.append(f"primer arm '{c['chosen']}' was SELECTED on the same 100 prompts by the pre-registered rule "
                     f"(1.7B filtered Vendi: set64 {c['set64_filtered_vendi_1p7b']}, "
                     f"plan {c['plan_filtered_vendi_1p7b']})")
    res = {"rows": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                    for k, v in rows.items()},
           "notes": notes, "primer_choice": json.loads(CHOICE.read_text()) if CHOICE.exists() else None}
    dst = ROOT / "results" / "adhoc" / "eval8b_comparison.json"
    dst.write_text(json.dumps(res, indent=2))

    def cell(v):
        if v is None:
            return "-"
        if isinstance(v, tuple):
            return f"{v[0]:.2f} ± {v[1]:.2f}"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    lines = ["| Run | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    for name, r in rows.items():
        if "INVALID" in r:
            lines.append(f"| {name} | INVALID: {r['INVALID']} |" + " |" * (len(KEYS) - 1))
        else:
            lines.append(f"| {name} | " + " | ".join(cell(r.get(k)) for k in KEYS) + " |")
    lines += ["", "Diversity and deviation x100, as in the paper. '-' = not reported, or 0 by construction.", ""]
    lines += [f"- {n}" for n in notes]
    dst.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "sanity":
        sys.exit(sanity(rest[0], int(rest[1]) if len(rest) > 1 else 1))
    if cmd == "checkset":
        sys.exit(checkset(rest[0], rest[1]))
    if cmd == "cost":
        sys.exit(cost(rest[0]))
    if cmd == "peak":
        sys.exit(peak(rest[0]))
    if cmd == "validate":
        sys.exit(validate(rest[0], rest[1] if len(rest) > 1 else None))
    sys.exit({"choose": choose, "compare": compare}[cmd]())
