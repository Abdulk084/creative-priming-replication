"""Tests for src/metrics.py (Amendment 4 scorer). Synthetic data only; never reads results/.

A fake encoder gives exact control of embedding geometry, so a within-arm dispersion difference can
be PLANTED and its recovery checked. A real-MiniLM run checks that the planted effect also survives
real embeddings, and the 3 smoke rows check the schema of real generator output.
Run:  ../.venv/bin/python -I tests/test_metrics.py   (from kombine/)
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

KDIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KDIR / "src"))
import metrics as M  # noqa: E402

ITEMS = json.load(open(KDIR / "src" / "fig4_items.json"))
LEAK = M.load_leak_ids(KDIR / "src" / "fig4_items.json")
D = 384
FAILS = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def unit(x):
    return x / np.linalg.norm(x)


def hashvec(text):
    return unit(np.random.default_rng(int(hashlib.md5(text.encode()).hexdigest()[:8], 16)).standard_normal(D))


class FakeModel:
    def __init__(self, reg):
        self.reg = reg

    def encode(self, xs, normalize_embeddings=True, show_progress_bar=False):
        return np.stack([self.reg[x] if x in self.reg else hashvec(x) for x in xs]).astype(np.float32)


ARMCODE = {"direct": "D", "cp_untrained": "U", "cp_trained": "T"}


def make_rows(seed, sigma, k=8, flip_leak=False):
    """Per item one base direction; each sample's generic space = base + sigma[arm] * noise.
    Larger sigma = more dispersed arm = higher within-arm rho. Same per-item base for all arms."""
    rng = np.random.default_rng(seed)
    reg, rows = {}, []
    for it in ITEMS:
        b = unit(rng.standard_normal(D))
        for arm in M.ARMS:
            for s in range(k):
                gs = f"gs|{seed}|{it['id']}|{ARMCODE[arm]}|{s}"   # equal length across arms
                reg[gs] = unit(b + sigma[arm] * rng.standard_normal(D) / np.sqrt(D))
                struct = [{"triple": ["blend", f"rel{j}", f"prop|{seed}|{it['id']}|{arm}|{s}|{j}"], "from": tag}
                          for j, tag in enumerate(("u", "v", "uv", "emergent"))]
                u, v = it["u"], it["v"]
                if flip_leak and it.get("prompt_leak"):
                    u, v = v, u
                rows.append({"pair_id": it["id"], "u": u, "v": v, "arm": arm, "sample": s,
                             "primer": None if arm == "direct" else "advice",
                             "primer_answered_task": None if arm == "direct" else 0,
                             "blend": {"concept": f"c{s}", "generic_space": gs, "structure": struct},
                             "raw": "x", "raw_len": 1000, "truncated": False, "parse_error": None})
    return rows, FakeModel(reg)


def primary(res):
    return res["comparisons"]["cp_trained"]


print("=== 1. pure helpers ===")
check("binom 13/18 one-sided = 0.0481", abs(M.binom_tail(13, 18) - 0.0481) < 5e-4, f"{M.binom_tail(13, 18):.4f}")
check("binom 14/18 one-sided = 0.0154", abs(M.binom_tail(14, 18) - 0.0154) < 5e-4, f"{M.binom_tail(14, 18):.4f}")
check("12+/6- at n=18 is NOT an effect", not M.sign_test([1] * 12 + [-1] * 6)["effect"])
check("13+/5- at n=18 IS an effect", M.sign_test([1] * 13 + [-1] * 5)["effect"])
check("5+/13- (wrong direction) is NOT an effect", not M.sign_test([1] * 5 + [-1] * 13)["effect"])
t = M.sign_test([1] * 13 + [-1] * 4 + [0])
check("a tie is dropped from n and triggers FALLBACK", t["n"] == 17 and "FALLBACK" in t["rule"], t["rule"])
E = np.eye(4, dtype=np.float32)
pts = np.stack([E[0], E[0], unit(E[0] + E[1]), E[1], E[2], E[3]])
r0 = M.rho(0, list(range(6)), pts)
exp = np.mean(sorted([0.0, 1 - 1 / np.sqrt(2), 1, 1, 1])[:5])
check("rho = mean of 5 nearest distances, self excluded", abs(r0 - exp) < 1e-6, f"{r0:.4f} vs {exp:.4f}")
check("rho is None with fewer than m=5 others", M.rho(0, [0, 1, 2], pts) is None)
a = np.stack([E[0], E[1], E[2]])
check("multiple: 2 shared properties -> True at tau=2", M.multiples(a, np.stack([E[0], E[1], E[3]]), 0.9))
check("multiple: 1 shared property -> False", not M.multiples(a, np.stack([E[0], E[3]]), 0.9))
check("multiple: matching is unique (2 copies vs 1) -> False",
      not M.multiples(np.stack([E[0], E[0]]), np.stack([E[0], E[3]]), 0.9))

print("\n=== 2. PLANTED effect: cp_trained more dispersed than direct (sigma 1.0 vs 0.5) ===")
rows, fm = make_rows(1, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
res = M.score(rows, LEAK, fm)
p = primary(res)["M3_within"]
check("leak item 018 excluded; 18 items analysed", "018" not in primary(res)["eligible"] and len(primary(res)["eligible"]) == 18)
check("planted effect recovered on 18/18, prereg rule used", p["positive"] == 18 and p["rule"].startswith("prereg") and p["effect"],
      f"{p['positive']}+/{p['negative']}-, p={p['p_one_sided']:.2e}")
print("\n--- full report for this scenario (what the real run will print) ---")
M.report(res)
print("--- end report ---\n")

print("=== 3. REVERSED effect: cp_trained LESS dispersed (sigma 0.3 vs 0.5) ===")
rows, fm = make_rows(2, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 0.3})
p = primary(M.score(rows, LEAK, fm))["M3_within"]
check("one-sided test does not fire in the wrong direction", not p["effect"] and p["negative"] == 18,
      f"{p['positive']}+/{p['negative']}-")

print("\n=== 4. NULL calibration: all arms sigma 0.7, 300 independent synthetic studies ===")
fp_primary = fp_secondary = 0
N_SIM = 300
for sd in range(1000, 1000 + N_SIM):
    rows, fm = make_rows(sd, {"direct": 0.7, "cp_untrained": 0.7, "cp_trained": 0.7})
    r = M.score(rows, LEAK, fm, sens_reps=1)   # equal n: one subsample is exact
    fp_primary += r["comparisons"]["cp_trained"]["M3_within"]["effect"]
    fp_secondary += r["comparisons"]["cp_untrained"]["M3_within"]["effect"]
se = np.sqrt(0.0481 * (1 - 0.0481) / N_SIM)
check(f"primary false-positive rate {fp_primary / N_SIM:.3f} within 3 SE of nominal 0.048",
      abs(fp_primary / N_SIM - 0.0481) < 3 * se, f"{fp_primary}/{N_SIM}")
check(f"secondary false-positive rate {fp_secondary / N_SIM:.3f} within 3 SE of nominal 0.048",
      abs(fp_secondary / N_SIM - 0.0481) < 3 * se, f"{fp_secondary}/{N_SIM}")

print("\n=== 5. parse failures, eligibility rule R1, order-proof leak, preconditions ===")
rows, fm = make_rows(3, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0}, flip_leak=True)
for r in rows:
    if r["pair_id"] == "003" and r["arm"] == "cp_trained" and r["sample"] < 3:
        r.update(blend=None, parse_error="missing_answer_tag")
    if r["pair_id"] == "005" and r["arm"] == "direct":
        r.update(blend=None, parse_error="missing_answer_tag")      # every direct response fails
    if r["arm"] == "cp_untrained" and r["sample"] == 0 and int(r["pair_id"]) <= 12:
        r["truncated"] = True                                        # ids 000-012 = 13/152 = 8.6% > 5%
    if r["arm"] == "cp_trained" and r["sample"] == 1:
        r["primer_answered_task"] = 2
    if r["pair_id"] == "007" and r["arm"] == "cp_trained" and r["sample"] == 7:
        r.update(primer=None, blend=None, raw=None, parse_error="primer_generation_failed")
res = M.score(rows, LEAK, fm)
c, pre = primary(res), res["preconditions"]
check("item with 5/8 parsed excluded with a reason", "003" in c["excluded"], c["excluded"].get("003", ""))
check("item with 0/8 direct parsed is listed, not silently dropped", "005" in c["excluded"], c["excluded"].get("005", ""))
check("leak excluded even with u/v order flipped", "018" not in c["eligible"] and "018" not in c["excluded"])
check("n = 16 triggers FALLBACK, effect still found", c["M3_within"]["n"] == 16 and "FALLBACK" in c["M3_within"]["rule"]
      and c["M3_within"]["effect"], c["M3_within"]["rule"])
check("truncation 8.6% in cp_untrained FAILS the 5% precondition",
      not pre["cp_untrained"]["trunc_pass"] and not res["preconditions_pass"], f"{pre['cp_untrained']['trunc_rate']:.3f}")
check("primer_answered_task counted per arm", pre["cp_trained"]["primer_answered_task_total"] == 38
      and pre["cp_trained"]["rows_with_answered_primer"] == 19, f"{pre['cp_trained']['primer_answered_task_total']}")
check("primer failure counted and kept out of the truncation denominator",
      pre["cp_trained"]["primer_failed"] == 1 and pre["cp_trained"]["responded"] == 151)

mc = res["manipulation_check"]
check("manipulation check: no relayed examples in plain synthetic primers",
      mc["cp_trained"]["all_items"]["relays_example"] == 0 and mc["cp_trained"]["all_items"]["accepted"] == 151)
for r in rows:
    if r["arm"] == "cp_untrained" and r["sample"] == 2:
        r["primer"] = "Think like a CYBORG: fuse the two."            # 19 rows, case-insensitive
    if r["arm"] == "cp_untrained" and r["sample"] == 3 and r["pair_id"] == "018":
        r["primer"] = "Recall the liquid franchise idea."             # leak item only
mc = M.manipulation_check(rows, LEAK)["cp_untrained"]
check("manipulation check counts relayed examples, case-insensitive",
      mc["all_items"]["relays_example"] == 20 and mc["all_items"]["cyborg"] == 19 and mc["all_items"]["liquid franchise"] == 1,
      f"{mc['all_items']['relays_example']}/{mc['all_items']['accepted']}")
check("manipulation check without the leak item drops 018's rows",
      mc["without_leak_item"]["relays_example"] == 18 and mc["without_leak_item"]["accepted"] == 144,
      f"{mc['without_leak_item']['relays_example']}/{mc['without_leak_item']['accepted']}")
check("primer-failed row is not an accepted primer", M.manipulation_check(rows, LEAK)["cp_trained"]["all_items"]["accepted"] == 151)

print("\n=== 5b. EQUAL-N SENSITIVITY and training contrast (Amendment 6) ===")


def keep_n(rows, arm, n):
    for r in rows:
        if r["arm"] == arm and r["sample"] >= n:
            r.update(blend=None, parse_error="missing_answer_tag")
    return rows


rows, fm = make_rows(1, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
res = M.score(rows, LEAK, fm)
c = primary(res)
check("equal n: equal-n verdict test == unadjusted Amendment 4 test (vectorised rho == loop rho)",
      c["M3_within"]["positive"] == c["unadjusted"]["positive"]
      and abs(c["M3_within"]["mean"] - c["unadjusted"]["mean"]) < 1e-6 and not c["equal_n"]["unequal_items"],
      f"{c['M3_within']['mean']:+.6f} vs {c['unadjusted']['mean']:+.6f}")
check("equal n, planted effect -> VERDICT EFFECT", c["verdict"] == "EFFECT")
tcs = res["training_contrast"]["summary"]
check("training contrast computed (cp_trained 1.0 vs cp_untrained 0.5 -> 18+)", tcs["positive"] == 18 and tcs["n_items"] == 18)

rows, fm = make_rows(4, {"direct": 0.7, "cp_untrained": 0.7, "cp_trained": 0.7})
res = M.score(keep_n(rows, "cp_trained", 6), LEAK, fm)
c = primary(res)
bm, bq = c["unadjusted"], c["M3_within"]
print(f"  NULL with n=6 vs 8: unadjusted test {bm['positive']}+/{bm['negative']}- effect={bm['effect']} | "
      f"equal-n {bq['positive']}+/{bq['negative']}- effect={bq['effect']}")
check("n=6 vs 8 under the NULL: the unadjusted test shows a spurious 'effect'", bm["effect"],
      "this is the bias Amendment 8 removes from the verdict")
check("...the equal-n VERDICT test does not", not bq["effect"] and all(v == 6 for v in c["equal_n"]["n_used"].values()))
check("...so the VERDICT is NO DETECTABLE EFFECT", c["verdict"] == "NO DETECTABLE EFFECT", c["verdict"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    M.report(res)
check("...and the unadjusted line is printed as descriptive only",
      "unadjusted (biased under unequal n; descriptive only)" in buf.getvalue())
N_B = 100
raw_fp = eq_fp = tc_raw_fp = tc_eq_fp = 0
for sd in range(2000, 2000 + N_B):
    rows, fm = make_rows(sd, {"direct": 0.7, "cp_untrained": 0.7, "cp_trained": 0.7})
    r = M.score(keep_n(rows, "cp_trained", 6), LEAK, fm, sens_reps=50)
    c_ = r["comparisons"]["cp_trained"]
    raw_fp += c_["unadjusted"]["effect"]; eq_fp += c_["M3_within"]["effect"]
    tc_ = r["training_contrast"]
    tc_raw_fp += tc_["summary"]["positive"] >= 13; tc_eq_fp += tc_["equal_n"]["test"]["effect"]
se_b = np.sqrt(0.0481 * (1 - 0.0481) / N_B)
print(f"  NULL, n=6 vs 8, {N_B} studies: primary raw false-positive {raw_fp}/{N_B}, equal-n {eq_fp}/{N_B}; "
      f"training contrast raw {tc_raw_fp}/{N_B}, equal-n {tc_eq_fp}/{N_B}")
check("unequal n inflates the UNADJUSTED test's false-positive rate far above 0.048", raw_fp / N_B > 0.5, f"{raw_fp}/{N_B}")
check("equal-n VERDICT test false-positive rate within 3 SE of 0.048", abs(eq_fp / N_B - 0.0481) < 3 * se_b, f"{eq_fp}/{N_B}")
check("same bias in the training contrast, and its equal-n version removes it",
      tc_raw_fp / N_B > 0.5 and abs(tc_eq_fp / N_B - 0.0481) < 3 * se_b, f"raw {tc_raw_fp}, equal-n {tc_eq_fp}")

rows, fm = make_rows(5, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
c = primary(M.score(keep_n(rows, "cp_trained", 6), LEAK, fm))
check("PLANTED effect, treatment 6 vs direct 8: sensitivity runs and keeps the effect",
      c["verdict"] == "EFFECT" and len(c["equal_n"]["unequal_items"]) == 18,
      f"{c['equal_n']['test']['positive']}+/{c['equal_n']['test']['negative']}-")
rows, fm = make_rows(6, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
c = primary(M.score(keep_n(rows, "direct", 6), LEAK, fm))
check("PLANTED effect, direct 6 vs treatment 8: sensitivity runs and keeps the effect",
      c["verdict"] == "EFFECT",
      f"{c['equal_n']['test']['positive']}+/{c['equal_n']['test']['negative']}-")
rows, fm = make_rows(7, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 0.5})
c = primary(M.score(keep_n(rows, "cp_trained", 6), LEAK, fm, sens_reps=50))
c2 = primary(M.score(keep_n(make_rows(7, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 0.5})[0], "cp_trained", 6), LEAK, fm, sens_reps=50))
check("sensitivity is deterministic (fixed seed)", c["equal_n"]["test"]["mean"] == c2["equal_n"]["test"]["mean"])
print("\n--- report excerpt for the n=6 vs 8 NULL scenario ---")
rows, fm = make_rows(4, {"direct": 0.7, "cp_untrained": 0.7, "cp_trained": 0.7})
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    M.report(M.score(keep_n(rows, "cp_trained", 6), LEAK, fm))
out = buf.getvalue().splitlines()
i = next(k for k, l in enumerate(out) if l.startswith("=== PRIMARY"))
print("\n".join(out[i:i + 14]))
j = next(k for k, l in enumerate(out) if "TRAINING CONTRAST" in l)
print("\n".join(out[j:j + 5]))
print("--- end excerpt ---")

print("\n=== 5c. Amendment 7: precondition gate, Stage 2 line, length flag ===")
rows, fm = make_rows(8, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
res = M.score(rows, LEAK, fm)
check("planted effect, clean preconditions: EFFECT and Stage 2 eligible",
      primary(res)["verdict"] == "EFFECT" and res["stage2_eligible"])
check("equal-length strings: no length flag", not primary(res)["length_flag"] and primary(res)["length"]["n"] == 0)
for r in rows:
    if r["arm"] == "cp_trained" and r["sample"] == 0 and int(r["pair_id"]) <= 9:
        r["truncated"] = True                                        # 10/152 = 6.6% > 5%
res = M.score(rows, LEAK, fm)
c = primary(res)
check("planted effect + truncation >5% in the primary's arm: NOT VALID, never EFFECT",
      c["verdict"] == "NOT VALID (precondition failed)" and c["M3_within"]["effect"], c["verdict"])
check("...and Stage 2 eligible: no", res["stage2_eligible"] is False)
check("...and no length verdict is attached", not c["length_flag"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    M.report(res)
txt = buf.getvalue()
check("printed report never says 'VERDICT: EFFECT' and says 'Stage 2 eligible: no'",
      "VERDICT: EFFECT" not in txt.split("=== SECONDARY")[0] and "Stage 2 eligible: no" in txt)
rows, fm = make_rows(9, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
for r in rows:
    if r["arm"] == "cp_untrained" and r["sample"] == 0 and int(r["pair_id"]) <= 9:
        r["truncated"] = True
res = M.score(rows, LEAK, fm)
check("truncation only in cp_untrained: primary stays valid, secondary NOT VALID",
      primary(res)["verdict"] == "EFFECT" and res["comparisons"]["cp_untrained"]["verdict"].startswith("NOT VALID"))
check("...Stage 2 still no: the rule requires EVERY arm's preconditions (conservative reading)",
      res["stage2_eligible"] is False)

print("\n=== 6. REAL MiniLM: planted text dispersion (paraphrases vs distinct ideas) ===")
from sentence_transformers import SentenceTransformer  # noqa: E402
mini = SentenceTransformer(M.EMBEDDER)
PARA = ["both store resources for later use", "each keeps reserves for future need",
        "both hold stores to draw on later", "each saves up supplies for later",
        "both keep a reserve to use in future", "each stockpiles resources for later",
        "both bank resources for later use", "each holds back supplies for future use"]
DIVERSE = ["both are shaped by flows of information", "each grows by repeated small additions",
           "both protect a fragile interior", "each signals status to others",
           "both decay without maintenance", "each converts one form of energy to another",
           "both depend on timing and rhythm", "each organizes many parts into one whole"]
rows = []
for it in ITEMS:
    for arm in M.ARMS:
        for s in range(8):
            gs = f"{it['u']} and {it['v']}: " + (DIVERSE if arm == "cp_trained" else PARA)[s]
            struct = [{"triple": ["blend", "has", f"{it['u']} trait {s}"], "from": "u"},
                      {"triple": ["blend", "has", f"{it['v']} trait {s}"], "from": "v"},
                      {"triple": ["blend", "fuses", f"shared slot {s}"], "from": "uv"},
                      {"triple": ["blend", "shows", f"new behaviour {s}"], "from": "emergent"}]
            rows.append({"pair_id": it["id"], "u": it["u"], "v": it["v"], "arm": arm, "sample": s,
                         "primer": None, "primer_answered_task": 0, "raw": "x", "raw_len": 1000,
                         "truncated": False, "parse_error": None,
                         "blend": {"concept": "c", "generic_space": gs, "structure": struct}})
res = M.score(rows, LEAK, mini)
p, q = primary(res)["M3_within"], res["comparisons"]["cp_untrained"]["M3_within"]
check("real embeddings recover the planted dispersion difference", p["effect"] and p["positive"] == 18,
      f"{p['positive']}+/{p['negative']}-, mean diff {p['mean']:+.4f}")
check("identical-construction arm (cp_untrained) shows no effect", not q["effect"], f"{q['positive']}+/{q['negative']}-/{q['ties']} ties")
L6 = primary(res)["length"]
check("Amendment 9: a consistent +0.6 chars (sign rule met, ratio < 1.20) no longer trips the flag -> EFFECT",
      L6["effect"] and L6["median_ratio"] < 1.20 and not primary(res)["length_flag"] and primary(res)["verdict"] == "EFFECT",
      f"length {L6['positive']}+/{L6['negative']}-, mean {L6['mean']:+.2f} chars, median ratio {L6['median_ratio']:.3f}")
W = 1 + max(len(r["blend"]["generic_space"]) for r in rows)
for r in rows:   # pad with trailing spaces: MiniLM's tokenizer ignores them, character length becomes equal
    r["blend"]["generic_space"] = r["blend"]["generic_space"].ljust(W)
res = M.score(rows, LEAK, mini)
check("same texts at equal character length: VERDICT EFFECT and Stage 2 eligible",
      primary(res)["verdict"] == "EFFECT" and res["stage2_eligible"] and primary(res)["length"]["n"] == 0,
      f"{primary(res)['M3_within']['positive']}+/{primary(res)['M3_within']['negative']}-")

FILLER = ["; noted on a rainy Tuesday in a crowded city library near the old harbour",
          "; a remark first heard during a long train ride through snowy mountain passes",
          "; recorded by a tired engineer after an all-night shift at the power station",
          "; scribbled on the back of a receipt from a busy seaside fish restaurant",
          "; mentioned by a grandmother while knitting a red scarf by the fireplace",
          "; overheard at a football match between two rival village teams last spring",
          "; found in the margin of a dusty chemistry textbook from the nineteen sixties",
          "; told by a pilot waiting out a thunderstorm at a small regional airport"]
rows = []
for it in ITEMS:
    for arm in M.ARMS:
        for s in range(8):
            core = f"{it['u']} and {it['v']}: " + PARA[s]
            gs = core + FILLER[s] if arm == "cp_trained" else core
            struct = [{"triple": ["blend", "has", f"trait {s}"], "from": "uv"},
                      {"triple": ["blend", "shows", f"new {s}"], "from": "emergent"}]
            rows.append({"pair_id": it["id"], "u": it["u"], "v": it["v"], "arm": arm, "sample": s,
                         "primer": None, "primer_answered_task": 0, "raw": "x", "raw_len": 1000,
                         "truncated": False, "parse_error": None,
                         "blend": {"concept": "c", "generic_space": gs, "structure": struct}})
c = primary(M.score(rows, LEAK, mini))
res = M.score(rows, LEAK, mini)
c = primary(res)
check("REAL MiniLM: same idea + longer irrelevant padding passes the equal-n sign rule",
      c["M3_within"]["effect"], f"{c['M3_within']['positive']}+/{c['M3_within']['negative']}-")
check("...but the VERDICT is 'dispersion difference, confounded with generic_space length'",
      c["length_flag"] and c["verdict"].startswith("DISPERSION DIFFERENCE, CONFOUNDED WITH generic_space LENGTH"),
      f"length {c['length']['positive']}+/{c['length']['negative']}-, mean +{c['length']['mean']:.0f} chars")
check("...and Stage 2 is blocked", res["stage2_eligible"] is False)
check("...padding ratio is well above 1.20", c["length"]["median_ratio"] >= 1.20, f"median ratio {c['length']['median_ratio']:.2f}")

# boundary: fake encoder, planted dispersion, treated strings longer by a controlled ratio
def with_len_ratio(rows, ratio):
    for r in rows:
        if r["arm"] == "cp_trained":
            g = r["blend"]["generic_space"]
            r["blend"]["generic_space"] = g + "x" * int(round(len(g) * (ratio - 1)))
    return rows
for ratio, expect_flag in ((1.10, False), (1.19, False), (1.21, True), (1.50, True)):
    rows, fm = make_rows(10, {"direct": 0.5, "cp_untrained": 0.5, "cp_trained": 1.0})
    rows = with_len_ratio(rows, ratio)
    reg = dict(fm.reg)
    for r in rows:   # keep the planted geometry for the lengthened strings
        if r["arm"] == "cp_trained":
            base = r["blend"]["generic_space"].rstrip("x")
            reg[r["blend"]["generic_space"]] = fm.reg[base]
    c = primary(M.score(rows, LEAK, FakeModel(reg)))
    check(f"length ratio {ratio:.2f}: flag {'fires' if expect_flag else 'does not fire'}",
          c["length_flag"] is expect_flag, f"median ratio {c['length']['median_ratio']:.3f}, verdict {c['verdict'][:30]}")

print("\n=== 7. schema check on the 3 real smoke rows (tests/smoke_gen.jsonl) ===")
smoke = M.load_rows(KDIR / "tests" / "smoke_gen.jsonl")
res = M.score(smoke, LEAK, mini)
check("real generator rows score without error", True, f"{len(smoke)} rows, arms {sorted({r['arm'] for r in smoke})}")
check("1 sample per arm -> item excluded by R1, nothing claimed",
      all(not c["eligible"] and "001" in c["excluded"] for c in res["comparisons"].values()))
check("every real row has the fields the scorer reads",
      all(set(r) >= {"pair_id", "u", "v", "arm", "sample", "blend", "truncated", "parse_error", "raw_len"} for r in smoke))

print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
