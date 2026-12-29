"""Tests for exp2/score2.py. Synthetic data only; never reads exp2/results/.
A fake encoder plants exact embedding geometry; copy rules are checked on hand-written strings;
the example strings are checked against the prompt files themselves (a fact check, not a fixture).
Run:  ../../.venv/bin/python -I tests/test_score2.py   (from kombine/exp2/)
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

EXP2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP2))
import score2 as S  # noqa: E402

M = S.M
ITEMS = json.load(open(EXP2 / "items18.json"))
D = 384
FAILS = []
CODE = {"original": "O", "no_example": "N", "swapped": "S"}


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILS.append(name)


def unit(x):
    return x / np.linalg.norm(x)


def hashvec(t):
    return unit(np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).standard_normal(D))


class FakeModel:
    def __init__(self, reg):
        self.reg = reg

    def encode(self, xs, normalize_embeddings=True, show_progress_bar=False):
        return np.stack([self.reg[x] if x in self.reg else hashvec(x) for x in xs]).astype(np.float32)


def row(it, arm, s, g, trunc=False, raw_len=3000):
    raw = f'<answer>{{"generic_space": "{g}"}}</answer>'
    return {"pair_id": it["id"], "u": it["u"], "v": it["v"], "arm": arm, "sample": s, "seed": 0, "raw": raw,
            "raw_len": raw_len, "truncated": trunc, "parse_error": None,
            "blend": {"concept": "x", "generic_space": g, "structure": []}}


def make_rows(seed, sigma, k=8, pad=None, keep=None):
    """generic space = per-item base + sigma[arm] * noise; equal-length strings across arms unless pad."""
    rng = np.random.default_rng(seed)
    reg, rows = {}, []
    for it in ITEMS:
        b = unit(rng.standard_normal(D))
        for arm in S.ARMS2:
            n = keep(it["id"], arm) if keep else k
            for s in range(n):
                g = f"gs {it['id']} {CODE[arm]} {s:02d}" + ((pad.get(arm, "")) if pad else "")
                reg[g] = unit(b + sigma[arm] * rng.standard_normal(D))
                rows.append(row(it, arm, s, g))
    return rows, FakeModel(reg)


def run(rows, model, reps=200):
    return S.score(rows, set(), model, sens_reps=reps)


print("1. Copy rules (R3, Amendment 1), hand-written strings")
f = S.copy_flags
check("cyborg exact, case and trailing period", f("A functional system whose parts can fail and be replaced.")["cyborg"]["exact"])
check("cyborg exact, extra internal whitespace", f("a functional  system whose parts can fail and   be replaced")["cyborg"]["exact"])
check("cyborg contains but not exact", (lambda x: x["contains"] and not x["exact"])(
    f("a living network whose parts can fail and be replaced over time")["cyborg"]))
check("quoted cyborg: not exact (no quote stripping), still contains", (lambda x: x["contains"] and not x["exact"])(
    f('"a functional system whose parts can fail and be replaced"')["cyborg"]))
check("houseboat exact (Amendment 1 string)", f("a structure that keeps its form while its surroundings change")["houseboat"]["exact"])
check("OLD houseboat string is NOT a copy", not f("a sealed enclosure that keeps what is inside dry")["houseboat"]["contains"])
check("placeholder exact", f("<one phrase naming the shared schema>")["placeholder"]["exact"])
check("placeholder contains: paraphrased placeholder", f("one phrase naming the shared schema of both")["placeholder"]["contains"])
check("placeholder contains: starts with <", f("<shared schema>")["placeholder"]["contains"])
check("ordinary generic space copies nothing", not any(v["exact"] or v["contains"] for v in
      f("a structured system that balances safety and ethics").values()))

print("2. Example strings match the prompt files (fact check)")
P = {a: (EXP2 / f"prompt_{a}.txt").read_text() for a in S.ARMS2}
check("cyborg g in original line 22", f'"generic_space": "{S.EXAMPLES["cyborg"][0]}"' in P["original"])
check("houseboat g in swapped line 22", f'"generic_space": "{S.EXAMPLES["houseboat"][0]}"' in P["swapped"])
check("placeholder in no_example line 22", f'"generic_space": "{S.PLACEHOLDER}"' in P["no_example"])
check("cyborg key phrase absent from no_example and swapped", all(S.EXAMPLES["cyborg"][1] not in P[a] for a in ("no_example", "swapped")))
check("houseboat key phrase absent from original and no_example", all(S.EXAMPLES["houseboat"][1] not in P[a] for a in ("original", "no_example")))
check("no 'liquid franchise' or 'cyborg' in no_example/swapped", all(w not in P[a].lower() for a in ("no_example", "swapped") for w in ("liquid franchise", "cyborg")))

print("3. Coinage rule (R4)")
check("'Resonant Chrono-Scalar Field (RCF)' is a coinage", S.is_coinage("Resonant Chrono-Scalar Field (RCF): a field"))
check("'Adaptive Lattice: ...' is a coinage", S.is_coinage("Adaptive Lattice: a system that adapts"))
check("'A systematic framework ...' is not", not S.is_coinage("A systematic framework that balances risk"))
check("'a dynamic system (with feedback)' is not", not S.is_coinage("a dynamic system (with feedback)"))
check("acronym mid-string counts", S.is_coinage("a protocol for shared memory (SMP) across agents"))

print("4. Planted effect, reversed effect, null calibration")
sig_eff = {"original": 0.5, "no_example": 1.5, "swapped": 1.0}
rows, mdl = make_rows(1, sig_eff)
r = run(rows, mdl)
p = r["primary"]
check("planted no_example > original -> EFFECT", p["verdict"] == "EFFECT", f"{p['test']['positive']}+/{p['test']['negative']}-")
check("planted: 18 items eligible", len(p["eligible"]) == 18)
check("planted: length flag not met (equal-length strings)", not p["length_flag"])
rows, mdl = make_rows(2, {"original": 1.5, "no_example": 0.5, "swapped": 1.0})
r = run(rows, mdl)
check("reversed -> NO DETECTABLE EFFECT", r["primary"]["verdict"] == "NO DETECTABLE EFFECT",
      f"{r['primary']['test']['positive']}+/{r['primary']['test']['negative']}-")
fp = 0
for s in range(200):
    rows, mdl = make_rows(1000 + s, {a: 1.0 for a in S.ARMS2})
    fp += run(rows, mdl, reps=20)["primary"]["test"]["effect"]
check("null, equal n: false-positive rate near nominal 0.048", fp <= 20, f"{fp}/200")
fp_u = fp_e = 0
keep = lambda it, arm: 6 if arm == "no_example" else 8
for s in range(100):
    rows, mdl = make_rows(5000 + s, {a: 1.0 for a in S.ARMS2}, keep=keep)
    rr = run(rows, mdl, reps=20)["primary"]
    fp_u += rr["unadjusted"]["effect"]; fp_e += rr["test"]["effect"]
check("null, 6 vs 8: unadjusted test is biased (fires often)", fp_u >= 40, f"{fp_u}/100")
check("null, 6 vs 8: verdict (equal-n) test is not", fp_e <= 12, f"{fp_e}/100")

print("5. Gates: truncation and length flag")
rows, mdl = make_rows(1, sig_eff)
n_tr = 0
for x in rows:
    if x["arm"] == "original" and n_tr < 10:
        x["truncated"] = True; n_tr += 1
r = run(rows, mdl)
check("6.9% truncation in original -> NOT VALID", r["primary"]["verdict"] == "NOT VALID (precondition failed)",
      f"{100 * r['pre']['original']['trunc_rate']:.1f}%")
rows, mdl = make_rows(1, sig_eff, pad={"no_example": " " + "w" * 20})
r = run(rows, mdl)
check("no_example generic spaces 2x longer + effect -> CONFOUNDED", r["primary"]["verdict"].startswith("DISPERSION DIFFERENCE, CONFOUNDED"),
      f"ratio {r['primary']['length']['median_ratio']:.2f}")
rows, mdl = make_rows(1, sig_eff, pad={"no_example": " w"})
r = run(rows, mdl)
check("slightly longer (ratio < 1.20) + effect -> EFFECT", r["primary"]["verdict"] == "EFFECT",
      f"ratio {r['primary']['length']['median_ratio']:.3f}")

print("6. Key secondary: copies follow the example shown")
rows, mdl = make_rows(3, {a: 1.0 for a in S.ARMS2})
CY, HB = S.EXAMPLES["cyborg"][0], S.EXAMPLES["houseboat"][0]
plan = {"original": {it["id"]: (2 if i < 9 else 0) for i, it in enumerate(ITEMS)},
        "swapped": {it["id"]: (1 if i < 5 else 0) for i, it in enumerate(ITEMS)},
        "no_example": {it["id"]: (1 if i == 0 else 0) for i, it in enumerate(ITEMS)}}
text = {"original": CY.capitalize() + ".", "swapped": HB, "no_example": S.PLACEHOLDER}
for x in rows:
    a = x["arm"]
    if x["sample"] < plan[a][x["pair_id"]]:
        x["blend"]["generic_space"] = text[a]
r = run(rows, FakeModel(mdl.reg), reps=20)
cp = r["copies"]
check("original: 18 exact cyborg copies on 9 items", cp["original"]["by_example"]["cyborg"]["exact"] == 18
      and cp["original"]["by_example"]["cyborg"]["items_exact"] == 9)
check("swapped: 5 exact houseboat copies, 0 cyborg", cp["swapped"]["by_example"]["houseboat"]["exact"] == 5
      and cp["swapped"]["by_example"]["cyborg"]["exact"] == 0)
check("no_example: 1 placeholder copy, counted as its shown example", r["shown"]["no_example"]["exact"] == 1)
check("no cross-arm leakage of copy counts", cp["original"]["by_example"]["houseboat"]["contains"] == 0
      and cp["no_example"]["by_example"]["cyborg"]["contains"] == 0)
ct = r["copy_test"]
check("sign test 9+/0-/9 ties, p = 1/512", ct["positive"] == 9 and ct["negative"] == 0 and ct["ties"] == 9
      and abs(ct["p_one_sided"] - 1 / 512) < 1e-12 and ct["effect"], f"p={ct['p_one_sided']:.5f}")
check("copies stay in the PRIMARY (parsed n unchanged at 8)", all(v["original"] == 8 for v in r["parsed_n"].values()))
ct2 = S.copy_sign_test([1, 1, 1, 1, 0], [0, 0, 0, 0, 0])
check("4/4 copies: p = 0.0625, not significant", abs(ct2["p_one_sided"] - 0.0625) < 1e-12 and not ct2["effect"])

print("7. Copies lower dispersion under real MiniLM (mechanism direction)")
from sentence_transformers import SentenceTransformer  # noqa: E402
mini = SentenceTransformer(M.EMBEDDER)
diverse = ["a market that prices risk through repeated bets", "a ritual that binds strangers into a group",
           "a map that compresses a territory into symbols", "a filter that lets some signals pass and blocks others",
           "a ledger that records debts between parties", "a garden pruned so that some branches grow",
           "a relay that passes a message along a chain", "a lock that opens only for one key shape"]
copied = diverse[:5] + [CY] * 3
Ed = np.asarray(mini.encode(diverse, normalize_embeddings=True), dtype=np.float32)
Ec = np.asarray(mini.encode(copied, normalize_embeddings=True), dtype=np.float32)
rd, rc = M.within_rho_mean(Ed, list(range(8))), M.within_rho_mean(Ec, list(range(8)))
check("3 identical copies out of 8 lower within-arm rho", rc < rd, f"{rc:.3f} < {rd:.3f}")

print("8. Real smoke rows (schema) and report runs end to end")
smoke = [json.loads(l) for l in open(EXP2 / "smoke.jsonl")]
r = S.score(smoke, set(), mini, sens_reps=5)
check("smoke: 3 rows, 1 per arm, all parsed", all(r["pre"][a]["parsed"] == 1 for a in S.ARMS2))
check("smoke: item excluded by R1, verdict NO DETECTABLE EFFECT", r["primary"]["eligible"] == [] and
      r["primary"]["verdict"] == "NO DETECTABLE EFFECT")
check("smoke: reasoning length (R5) positive", all(r["desc"][a]["reasoning_len_mean"] > 0 for a in S.ARMS2))
rows, mdl = make_rows(1, sig_eff)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    S.report(run(rows, mdl, reps=20))
out = buf.getvalue()
check("report prints PRIMARY verdict, KEY SECONDARY and both exploratory blocks",
      "VERDICT: EFFECT" in out and "KEY SECONDARY" in out and out.count("EXPLORATORY swapped") == 2)

print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
