"""Synthetic tests for exp3/score3.py. No real Exp 3 row is read. Run from kombine/exp3/:
    ../../.venv/bin/python -I tests/test_score3.py
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import score3 as S  # noqa: E402

JUDGES = S.JUDGES
ITEMS = [f"{i:03d}" for i in range(18)]
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


class FakeModel:
    """Deterministic text -> unit vector. Identical texts get identical vectors; different texts are near-orthogonal."""
    def encode(self, xs, normalize_embeddings=True, show_progress_bar=False):
        out = []
        for x in xs:
            seed = int(hashlib.sha256(x.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=64)
            out.append(v / np.linalg.norm(v))
        return np.array(out)


def row(it, arm, s, g="a shared schema of parts", parse_error=None, truncated=False):
    blend = None if parse_error else {"concept": "c", "generic_space": g, "structure": []}
    return {"pair_id": it, "u": "u", "v": "v", "arm": arm, "sample": s, "truncated": truncated,
            "blend": blend, "parse_error": parse_error, "seed": 1}


def judg(valid):
    return {j: {"generic_ok": bool(valid), "coherent": bool(valid), "scope": 2} for j in JUDGES}


def dataset(valid_rate_c, valid_rate_t, spread_t=True, k=8, seed=0):
    """Rows plus full panels. Control generic spaces repeat (low dispersion); treatment ones are distinct if spread_t."""
    rng = np.random.default_rng(seed)
    rows, J = [], {}
    for it in ITEMS:
        for arm, rate in ((S.CTRL, valid_rate_c), (S.TREAT, valid_rate_t)):
            for s in range(k):
                g = (f"distinct schema {it} {s} for treat" if (arm == S.TREAT and spread_t)
                     else f"same schema {it} {s % 2}")
                rows.append(row(it, arm, s, g=g + " one two three four"))
                J[(it, arm, s)] = judg(rng.random() < rate)
    return rows, J


# ---------- unit tests ----------

def t_prefix():
    check("prefix keeps the first 8 whitespace words with punctuation attached",
          S.prefix("a b, c d e f g h i j") == "a b, c d e f g h")
    check("prefix uses a short string whole", S.prefix("only three words") == "only three words")
    check("prefix collapses whitespace runs", S.prefix("a   b\tc") == "a b c")


def t_sign_flip():
    d = [0.25] * 18
    check("sign-flip: all 18 equal positives give p = 2/2^18", abs(S.sign_flip_p(d) - 2 / 2 ** 18) < 1e-12, S.sign_flip_p(d))
    check("sign-flip: all zeros give p = 1", S.sign_flip_p([0.0] * 18) == 1.0)
    d2 = [0.125] * 5 + [0.0] * 13
    check("sign-flip: zeros contribute nothing (5 positives + 13 zeros gives p = 2/32)",
          abs(S.sign_flip_p(d2) - 2 / 32) < 1e-12, S.sign_flip_p(d2))
    d3 = [0.5, -0.5] * 9
    check("sign-flip: a symmetric set gives p = 1", S.sign_flip_p(d3) == 1.0)


def t_null_calibration():
    rng = np.random.default_rng(11)
    fp = 0
    for _ in range(300):
        p = rng.beta(2, 2, 18)
        d = (rng.binomial(8, p) - rng.binomial(8, p)) / 8
        fp += S.sign_flip_p(d) < 0.05
    check("sign-flip calibration under the null: false positives within 2-9% of 300", 6 <= fp <= 27, f"{fp}/300")


def t_bootstraps():
    d = np.r_[np.full(9, 0.125), np.full(9, -0.125)]
    a = S.item_bootstrap_lower(d, reps=2000)
    b = S.item_bootstrap_lower(d, reps=2000)
    check("item bootstrap is deterministic under the fixed seed", a == b, a)
    cnt = [8] * 18; den = [8] * 18
    np_lo = S.within_cell_bootstrap(cnt, den, cnt, den, reps=2000)
    sm_lo = S.smoothed_bootstrap_lower(cnt, den, cnt, den, reps=2000)
    check("all-boundary case (every cell 8/8): nonparametric within-cell interval has zero width", np_lo == (0.0, 0.0), np_lo)
    check("all-boundary case: the Jeffreys-smoothed interval has non-zero width", sm_lo[1] - sm_lo[0] > 0, sm_lo)
    it_lo = S.item_bootstrap_lower(np.zeros(18), reps=2000)
    check("all-boundary case: the item bootstrap alone is degenerate (zero width), so NI needs the smoothed bound too",
          it_lo == (0.0, 0.0), it_lo)


def t_itt_parse_failure():
    rows, J = dataset(1.0, 1.0, spread_t=False)
    # planted: in item 000, cp_trained samples 0-1 are unparsed, sample 2 is truncated, sample 3 is a primer failure
    for r in rows:
        if r["pair_id"] == "000" and r["arm"] == S.TREAT and r["sample"] in (0, 1):
            r.update(blend=None, parse_error="json_decode_error")
        if r["pair_id"] == "000" and r["arm"] == S.TREAT and r["sample"] == 2:
            r["truncated"] = True
        if r["pair_id"] == "000" and r["arm"] == S.TREAT and r["sample"] == 3:
            r.update(blend=None, parse_error="primer_generation_failed")
    cnt, den, _ = S.e1_cells(rows, J, ITEMS, "primary")
    check("ITT: unparsed, truncated and primer-failed rows count as NOT VALID over all 8 rows (4/8)",
          (cnt[("000", S.TREAT)], den[("000", S.TREAT)]) == (4, 8), (cnt[("000", S.TREAT)], den[("000", S.TREAT)]))
    cnt2, den2, _ = S.e1_cells(rows, J, ITEMS, "parsed_only")
    check("parsed-only sensitivity: denominator is the 4 judgeable rows (4/4)",
          (cnt2[("000", S.TREAT)], den2[("000", S.TREAT)]) == (4, 4), (cnt2[("000", S.TREAT)], den2[("000", S.TREAT)]))
    e1 = S.e1_analysis(rows, J, ITEMS, "primary", reps=2000)
    check("ITT: the planted failures make item 000's difference -0.5 (others 0)",
          abs(e1["diffs"][0] + 0.5) < 1e-12 and all(x == 0 for x in e1["diffs"][1:]), e1["diffs"][:2])


def t_incomplete_panel():
    rows, J = dataset(1.0, 1.0, spread_t=False)
    del J[("001", S.TREAT, 0)][JUDGES[2]]
    cnt, den, inc = S.e1_cells(rows, J, ITEMS, "primary")
    check("incomplete panel: left out of the primary denominator (7/7) and counted",
          (cnt[("001", S.TREAT)], den[("001", S.TREAT)]) == (7, 7) and inc[S.TREAT] == 1, (cnt[("001", S.TREAT)], den[("001", S.TREAT)], dict(inc)))
    cnt2, den2, _ = S.e1_cells(rows, J, ITEMS, "incomplete_as_invalid")
    check("incomplete panel: counted NOT VALID in the sensitivity (7/8)", (cnt2[("001", S.TREAT)], den2[("001", S.TREAT)]) == (7, 8))


def t_majority():
    r = {JUDGES[0]: {"generic_ok": True, "coherent": True}, JUDGES[1]: {"generic_ok": True, "coherent": False},
         JUDGES[2]: {"generic_ok": False, "coherent": True}}
    check("panel VALID = majority G (2/3) AND majority V (2/3)", S.panel_valid(r) is True)
    r[JUDGES[2]] = {"generic_ok": False, "coherent": False}
    check("panel NOT VALID when V has only 1/3", S.panel_valid(r) is False)


def t_judgment_loading():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "j.jsonl"
        recs = [{"pair_id": "000", "arm": S.TREAT, "sample": 0, "judge": JUDGES[0], "result": None, "error": "x"},
                {"pair_id": "000", "arm": S.TREAT, "sample": 0, "judge": JUDGES[0], "result": judg(True)[JUDGES[0]], "error": None, "fill_pass": True},
                {"pair_id": "000", "arm": S.TREAT, "sample": 1, "judge": JUDGES[1], "result": None, "error": "x"}]
        p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        J, errs = S.load_judgments(p)
        check("judgments: a failure later filled is not counted as a failure; a never-succeeded one is",
              JUDGES[0] in J[("000", S.TREAT, 0)] and errs == {(S.TREAT, JUDGES[1]): 1}, dict(errs))


def t_verdict_table():
    base = {"mean": 0.0, "p": 0.5, "item_ci": (-0.05, 0.05), "smooth_ci": (-0.04, 0.04), "NI": True}
    V = S.verdict
    check("rule 1: a precondition failure gives NOT VALID", V(False, True, base).startswith("NOT VALID"))
    tight_harm = dict(base, mean=-0.04, p=0.01, item_ci=(-0.08, -0.01), smooth_ci=(-0.07, -0.01), NI=True)
    check("rule 2 beats rule 3: E2 pass + significant harm within the margin gives TRADE-OFF, not HELPS",
          V(True, True, tight_harm).startswith("TRADE-OFF") and "within" in V(True, True, tight_harm))
    check("rule 3: E2 pass + NI gives HELPS", V(True, True, base).startswith("HELPS"))
    check("rule 4: E2 pass, NI not shown, no harm gives DISPERSION GAIN, VALIDITY UNRESOLVED",
          V(True, True, dict(base, NI=False)).startswith("DISPERSION GAIN, VALIDITY UNRESOLVED"))
    check("rule 5: E2 fail + harm gives HURTS", V(True, False, dict(base, mean=-0.2, p=0.001, NI=False)).startswith("HURTS"))
    check("rule 6: E2 fail + significant gain gives VALIDITY GAIN ONLY", V(True, False, dict(base, mean=0.2, p=0.001)).startswith("VALIDITY GAIN ONLY"))
    check("rule 7: otherwise NO DETECTABLE DIFFERENCE", V(True, False, base).startswith("NO DETECTABLE DIFFERENCE"))


# ---------- end-to-end synthetic ----------

def t_end_to_end():
    m = FakeModel()
    rows, J = dataset(0.5, 0.5, spread_t=True, seed=3)
    res = S.score(rows, J, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e planted dispersion: E2 passes (treatment generic spaces are all distinct)", res["e2"]["pass"],
          f"{res['e2']['prefix']['test']['positive']}+/{res['e2']['prefix']['test']['negative']}-")
    rows2, J2 = dataset(0.5, 0.5, spread_t=False, seed=3)
    res2 = S.score(rows2, J2, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e no planted dispersion: E2 does not pass", not res2["e2"]["pass"])
    rows3, J3 = dataset(0.8, 0.2, spread_t=True, seed=5)
    res3 = S.score(rows3, J3, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e planted validity harm (0.8 -> 0.2) + dispersion gives TRADE-OFF", res3["verdict"].startswith("TRADE-OFF"), res3["verdict"])
    rows4, J4 = dataset(0.2, 0.8, spread_t=False, seed=5)
    res4 = S.score(rows4, J4, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e planted validity gain only gives VALIDITY GAIN ONLY", res4["verdict"].startswith("VALIDITY GAIN ONLY"), res4["verdict"])
    for r in rows:
        if r["arm"] == S.TREAT and r["sample"] < 1:
            r["truncated"] = True
    res5 = S.score(rows, J, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e 12.5% truncation in one arm gives NOT VALID", res5["verdict"].startswith("NOT VALID"), res5["verdict"])
    txt = S.report(res)
    check("report renders, with verdict and scope lines", "=== VERDICT:" in txt and "Never 'better blends'" in txt)
    k6 = [r for r in rows2 if r["sample"] < 6]
    check("N1: the k=6 subset keeps samples 0-5 only (216 rows)", len(k6) == 216 and max(r["sample"] for r in k6) == 5)


def t_helps_and_smoke():
    m = FakeModel()
    rows, J = dataset(0.95, 0.95, spread_t=True, seed=21)
    res = S.score(rows, J, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    check("e2e planted dispersion with equal high validity (0.95/0.95) reaches HELPS", res["verdict"].startswith("HELPS"), res["verdict"])
    sm = sorted((HERE.parent / "smoke").glob("*.jsonl"))
    if sm:
        rr = [r for f in sm for r in S.M.load_rows(f) if r.get("arm") in S.ARMS3]
        res2 = S.score(rr, {}, {}, m, sens_reps=5, reps=200, lpm_reps=20)
        txt = S.report(res2)
        check(f"real gen3 smoke rows ({len(rr)}) parse with the scorer's schema; with no judgments the verdict is NOT VALID",
              res2["verdict"].startswith("NOT VALID") and res2["pre"]["cp_trained"]["parsed"] >= 1, res2["verdict"])
    else:
        check("real gen3 smoke rows present", False, "no exp3/smoke/*.jsonl")
    rows3, J3 = dataset(0.5, 0.5, spread_t=True, seed=3)
    rows3 = [r for r in rows3 if not (r["pair_id"] == "000" and r["arm"] == S.TREAT and r["sample"] < 3)]
    res3 = S.score(rows3, J3, {}, m, sens_reps=20, reps=2000, lpm_reps=200)
    t3 = res3["e2"]["prefix"]["test"]
    check("an item below the min-parsed rule (5 < 6) is excluded from E2 and the R2 fallback applies (n=17)",
          "000" in res3["e2"]["excluded"] and t3["n"] == 17 and "FALLBACK" in t3["rule"] and not res3["verdict"].startswith("NOT VALID"),
          f"{t3['rule']} | {res3['verdict'][:20]}")


def t_lpm():
    rows, J = dataset(0.5, 0.5, spread_t=False, seed=9)
    # make long generic spaces VALID and short ones NOT VALID, with treatment longer: arm effect should shrink
    for r in rows:
        long = r["arm"] == S.TREAT and r["sample"] < 6
        r["blend"]["generic_space"] = ("w " * (20 if long else 4)).strip()
        J[(r["pair_id"], r["arm"], r["sample"])] = judg(long)
    lp = S.lpm_length(rows, J, ITEMS, reps=100)
    check("LPM runs and returns a coefficient with an item-cluster CI", lp is not None and lp["ci"] is not None, lp and round(lp["coef"], 3))


def main():
    for t in (t_prefix, t_sign_flip, t_null_calibration, t_bootstraps, t_itt_parse_failure, t_incomplete_panel,
              t_majority, t_judgment_loading, t_verdict_table, t_lpm, t_end_to_end, t_helps_and_smoke):
        t()
    n_fail = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed" + ("" if n_fail == 0 else f", {n_fail} FAILED"))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
