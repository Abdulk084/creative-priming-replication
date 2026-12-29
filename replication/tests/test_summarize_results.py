"""Tests for scripts/summarize_results.py on fake eval summaries (no model, no server).

Run: .venv/bin/python tests/test_summarize_results.py
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.summarize_results as sr  # noqa: E402
from scripts.eval_noveltybench import TABLE1  # noqa: E402


def fake_summary(run_dir, base, n=100, name=None, method="primer"):
    """A summary.json like stage_metrics writes: every Table 1 metric, raw scale (diversity, deviation in 0..1)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for i, (_, key, _) in enumerate(TABLE1):
        metrics[key] = {"mean": base + i, "ci95": 0.1 * (i + 1), "n": n}
    metrics["diversity"] = {"mean": 0.312, "ci95": 0.016, "n": n}
    metrics["deviation"] = {"mean": base / 100.0, "ci95": 0.013, "n": n}
    (run_dir / "summary.json").write_text(json.dumps({
        "method": method, "n_prompts": n, "metrics": metrics,
        "judge_failures": {"mode": "zero", "responses_failed": 2, "responses_total": n * 64,
                           "reference_responses_failed": 1},
        "judge_cost": {"usd_total": 8.75}}))
    (run_dir / "eval_args.json").write_text(json.dumps({"name": name, "judge_name": "qwen/qwen3-235b@fp8"}))


def test_paper_rows_are_read_from_the_cited_lines():
    rows = sr.load_paper_rows()
    cp_dev = rows["cp_dev"]
    assert cp_dev["line"] == 507 and cp_dev["table"] == "Table 1"
    assert cp_dev["values"]["filtered_vendi"] == {"mean": 4.70, "ci": 0.43, "text": "4.70 ± 0.43"}
    assert cp_dev["values"]["vus_distinct"] == {"mean": 1003.2, "ci": None, "text": "1003.2"}
    assert cp_dev["values"]["diversity"]["mean"] == 33.4
    ref = rows["reference"]["values"]
    assert ref["deviation"] is None and ref["vus_vendi"] is None and ref["quality"]["mean"] == 90.5
    assert rows["dgrpo"]["values"]["auc_dev_vendi"]["text"] == "0.819"
    assert rows["darling_2ep"]["values"]["vus_distinct"]["mean"] == 139.0
    assert rows["darling_dev_2ep"]["values"]["deviation"]["mean"] == 4.9
    # every cited row has all 13 columns
    for key, row in rows.items():
        assert set(row["values"]) == {c[0] for c in sr.COLUMNS}, key


def test_a_moved_line_is_caught():
    lines = sr.PAPER_TEX.read_text(encoding="utf-8").splitlines()
    try:
        sr.parse_paper_row(lines, 506, "\\cp")  # line 506 is DARLING + Deviation, not CP
        raise AssertionError("a wrong line was accepted")
    except ValueError as err:
        assert "506" in str(err)
    assert sr.parse_cell("\\textbf{\\stat{45.3}{3.1}}") == {"mean": 45.3, "ci": 3.1, "text": "45.3 ± 3.1"}
    assert sr.parse_cell(" - ") is None


def test_report_from_fake_summaries():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp, "eval")
        fake_summary(root / "direct", 10.0, name="Qwen3-1.7B direct", method="direct")
        fake_summary(root / "cp_dev_s200", 20.0, name="CP + deviation, step 200")
        fake_summary(root / "cp_untrained", 15.0, n=99)
        fake_summary(root / "extra_try", 5.0)
        text = sr.build_report(root)
        lines = text.splitlines()
        row = next(l for l in lines if l.startswith("| **CP + deviation, step 200**"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[1] == "ours"
        assert cells[2] == "31.2 ± 1.6"  # diversity x 100 with its CI
        assert cells[4] == "20.0 ± 1.3"  # deviation x 100
        assert cells[3] == "21.0 ± 0.2"  # quality as computed
        assert cells[-1] == "32.0" and "±" not in cells[-1]  # VUS: no CI (G19)
        paper = lines[lines.index(row) + 1]
        assert "paper, Table 1, main.tex line 507" in paper and "4.70 ± 0.43" in paper and "1003.2" in paper
        direct = next(l for l in lines if l.startswith("| **Direct (reference)**"))
        dcells = [c.strip() for c in direct.strip("|").split("|")]
        assert dcells[4] == "-" and all(c == "-" for c in dcells[7:])  # deviation and compound: 0 by construction
        assert dcells[5] != "-"  # vendi is shown
        assert "main.tex line 495" in lines[lines.index(direct) + 1]
        assert "(Qwen3-1.7B direct; n = 100)" in direct
        assert "n = 99" in next(l for l in lines if l.startswith("| **CP untrained**"))
        assert "**extra_try** (not a planned run)" in text
        assert "Not evaluated yet:" in text and "dgrpo_s200" in text and "darling_s1000" in text
        assert "| cp_dev_s200 | 100 | 2/6400 | 1 | $8.75 | qwen/qwen3-235b@fp8 |" in text
        for words in ("Model size", "Full fine-tuning (the paper does not say)", "Batch B = 8 prompts per step instead of 256",
                      "**G3 delta:**", "**G17 scale-down:**", "**G20d full FT memory:**"):
            assert words in text, words
        assert "fewer than two trained methods" in text


def test_baselines_use_the_deviation_variant_of_their_config_and_the_headline_check():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp, "eval")
        fake_summary(root / "direct", 10.0, method="direct")
        fake_summary(root / "cp_dev_s200", 20.0)
        fake_summary(root / "dgrpo_s200", 1.0)
        fake_summary(root / "darling_s1000", 2.0)
        fake_summary(root / "darling_s200", 1.5)
        saved = sr.use_deviation_of
        sr.use_deviation_of = lambda path: {"configs/dgrpo_small_lora.yaml": True,
                                            "configs/darling_small_lora.yaml": False}.get(path)
        try:
            text = sr.build_report(root)
        finally:
            sr.use_deviation_of = saved
        lines = text.splitlines()
        dg = next(i for i, l in enumerate(lines) if l.startswith("| **DGRPO, step 200**"))
        assert "main.tex line 505" in lines[dg + 1]  # DGRPO + Deviation
        dl = next(i for i, l in enumerate(lines) if l.startswith("| **DARLING, step 1000"))
        assert "main.tex line 501" in lines[dl + 1]  # DARLING (10 epochs), no deviation
        d2 = next(i for i, l in enumerate(lines) if l.startswith("| **DARLING, step 200"))
        assert "main.tex line 1987" in lines[d2 + 1]  # the 2-epoch row
        # with deviation: CP (ours 20 + i) beats DGRPO (ours 1 + i) on every compound metric, as in the paper
        head = next(l for l in lines if l.startswith("- With deviation"))
        assert "CP vs DGRPO" in head and "the paper's on 8 of 8" in head
        nodev = next(l for l in lines if l.startswith("- No deviation"))
        assert "fewer than two" in nodev  # only DARLING has run in this block (no CP no-deviation run yet)
        # unknown deviation setting: both paper variants are shown
        sr.use_deviation_of = lambda path: None
        try:
            text = sr.build_report(root)
        finally:
            sr.use_deviation_of = saved
        lines = text.splitlines()
        dg = next(i for i, l in enumerate(lines) if l.startswith("| **DGRPO, step 200**"))
        assert "line 500" in lines[dg + 1] and "line 505" in lines[dg + 2] and "unknown" in lines[dg + 1]


def test_main_writes_the_file_and_handles_no_runs():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp, "results", "RESULTS.md")
        assert sr.main(["--eval_root", str(Path(tmp, "missing")), "--out", str(out)]) == 0
        text = out.read_text()
        assert "No eval run has a summary.json yet." in text and "## Deviations from the paper" in text
        fake_summary(Path(tmp, "eval", "direct"), 10.0, method="direct")
        Path(tmp, "eval", "broken").mkdir()
        (Path(tmp, "eval", "broken") / "summary.json").write_text("{cut off")
        assert sr.main(["--eval_root", str(Path(tmp, "eval")), "--out", str(out)]) == 0
        text = out.read_text()
        assert "Direct (reference)" in text and "broken" not in text
        assert not list(out.parent.glob(".*tmp*"))  # written in one rename


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}", flush=True)
    print(f"{len(tests)} tests passed")
