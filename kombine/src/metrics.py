"""Stage-1 scorer: Kombine blending x Creative Priming. Implements PREREGISTRATION.md Amendment 4.

Ownership: this file and tests/ belong to session bf0dff (scorer). gen.py, the run, results/ and
the preregistration belong to session 6dcb44. Split agreed at the owner's instruction to collaborate.

PRIMARY    M3 within-arm originality, predicted cp_trained > direct, EQUAL-N version (Amendment 8:
           both arms subsampled to the smaller parsed n per item). One-sided sign test over items.
           Effect only if cp_trained - direct > 0 on >= 13/18 items (p = 0.048). Gated on truncation
           (Amendment 7) and reported as length-confounded if the length flag fires (Amendment 8).
SECONDARY  The same test for cp_untrained > direct.
EXPLORATORY Everything else: sign counts only, no claim.

No API spend: MiniLM embeddings plus parsing. Computation (score) is separate from presentation
(report), so the tests check returned numbers rather than scraping printed text.

Rules this file implements that Amendment 4 does not state, flagged in the output and sent to the
prereg owner for ratification BEFORE scoring:
  R1 eligibility: rho needs m=5 OTHER samples, so an arm needs >= 6 parsed samples on an item. An item
     enters a comparison only if both of its arms meet this. Excluded items are listed with reasons.
  R2 n != 18: "13/18" is undefined, so fall back to an exact one-sided binomial p < 0.05 on the
     non-tied items, labelled FALLBACK. Ties (difference exactly 0) are dropped from n.
"""
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kombine_blend as K  # noqa: E402

ARMS = ("direct", "cp_untrained", "cp_trained")
COMPARISONS = (("cp_trained", "PRIMARY"), ("cp_untrained", "SECONDARY"))
M_NEIGHBOURS = 5
MIN_SAMPLES = M_NEIGHBOURS + 1
THETA_PAPER = 0.674      # Kombine's 99th percentile of property-pair similarity, IN THEIR POOL
TAU = 2
TRUNC_MAX = 0.05
PREREG_N, PREREG_K, ALPHA = 18, 13, 0.05
EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
# the Fig 11 worked example, read from the verbatim prompt (not paraphrased by us)
import re as _re  # noqa: E402
_m = _re.search(r'The classic case is a "liquid franchise".*?organize\.', K.BLEND_PROMPT_RAW, _re.DOTALL)
LEAK_PROBE_PHRASE = _m.group(0) if _m else "liquid franchise allocates transferable vote-shares"


# ----------------------------------------------------------------------------------------------
# small pure helpers
# ----------------------------------------------------------------------------------------------
def load_rows(path):
    return [json.loads(l) for l in Path(path).open() if l.strip()]


def load_leak_ids(items_path):
    return {str(it["id"]) for it in json.load(open(items_path)) if it.get("prompt_leak")}


def binom_tail(k, n):
    """P(X >= k), X ~ Binomial(n, 0.5)."""
    if n <= 0:
        return None
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def summary(diffs):
    d = np.asarray([x for x in diffs if x is not None and not np.isnan(x)], dtype=float)
    if d.size == 0:
        return None
    return {"n_items": int(d.size), "mean": float(d.mean()),
            "sd": float(d.std(ddof=1)) if d.size > 1 else 0.0,
            "positive": int((d > 0).sum()), "negative": int((d < 0).sum()), "ties": int((d == 0).sum())}


def sign_test(diffs):
    """One-sided sign test for treatment > direct, with the prereg rule (R2 fallback)."""
    s = summary(diffs)
    if s is None:
        return {"n": 0, "positive": 0, "negative": 0, "ties": 0, "p_one_sided": None,
                "rule": "no eligible items", "effect": False, "mean": None, "sd": None}
    n = s["positive"] + s["negative"]
    p = binom_tail(s["positive"], n)
    if n == PREREG_N:
        rule, effect = f"prereg: >= {PREREG_K}/{PREREG_N}", s["positive"] >= PREREG_K
    elif n == 0:
        rule, effect = "all ties: no non-zero difference", False
    else:
        rule, effect = f"FALLBACK (R2, n={n} != {PREREG_N}): exact one-sided p < {ALPHA}", (p < ALPHA)
    return {"n": n, "positive": s["positive"], "negative": s["negative"], "ties": s["ties"],
            "p_one_sided": p, "rule": rule, "effect": bool(effect), "mean": s["mean"], "sd": s["sd"]}


def rho(i, pool, E, m=M_NEIGHBOURS):
    """Kombine p7: mean cosine distance of g_i to its m nearest neighbours among the OTHER members of
    pool. Returns None if fewer than m others exist. Distance = 1 - cos on normalised MiniLM vectors
    (the paper maps to [0,1]; a monotone rescale cannot change a sign test)."""
    others = [j for j in pool if j != i]
    if len(others) < m:
        return None
    d = np.sort(1.0 - E[others] @ E[i])
    return float(d[:m].mean())


def multiples(emb_a, emb_b, theta, tau=TAU):
    """tau-inventive multiple (Kombine Def 1): >= tau properties of a have UNIQUE counterparts in b at
    cos >= theta. 'Unique' = a matching; the paper gives no algorithm, so greedy highest-similarity-
    first is used. Greedy over the shared pair list is symmetric in a and b."""
    if len(emb_a) == 0 or len(emb_b) == 0:
        return False
    S = emb_a @ emb_b.T
    cand = sorted(((S[i, j], i, j) for i in range(S.shape[0]) for j in range(S.shape[1])
                   if S[i, j] >= theta), reverse=True)
    ua, ub, n = set(), set(), 0
    for _, i, j in cand:
        if i not in ua and j not in ub:
            ua.add(i); ub.add(j); n += 1
    return n >= tau


def properties(blend):
    return [f"{t['triple'][1]} {t['triple'][2]}".strip() for t in blend["structure"]]


# ----------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------
def preconditions(rows):
    out = {}
    for arm in ARMS:
        R = [r for r in rows if r["arm"] == arm]
        primer_failed = sum(1 for r in R if r.get("parse_error") == "primer_generation_failed")
        responded = [r for r in R if r.get("parse_error") != "primer_generation_failed"]
        trunc = sum(1 for r in responded if r.get("truncated"))
        rate = trunc / len(responded) if responded else 0.0
        answered = [r.get("primer_answered_task") or 0 for r in R]
        out[arm] = {"rows": len(R), "responded": len(responded),
                    "parsed": sum(1 for r in R if r.get("blend")),
                    "truncated": trunc, "trunc_rate": rate, "trunc_pass": rate <= TRUNC_MAX,
                    "parse_errors": dict(Counter(r["parse_error"] for r in R
                                                 if r.get("parse_error") and r["parse_error"] != "primer_generation_failed")),
                    "primer_failed": primer_failed,
                    "primer_answered_task_total": int(sum(answered)),
                    "rows_with_answered_primer": int(sum(1 for a in answered if a > 0))}
    return out


SENS_REPS, SENS_SEED = 200, 20261228


def within_rho_mean(E, ix, m=M_NEIGHBOURS):
    """Vectorised twin of mean(rho(i, ix, E) for i in ix): within-arm M3 for one arm on one item."""
    X = E[np.asarray(ix)]
    Dm = 1.0 - X @ X.T
    np.fill_diagonal(Dm, np.inf)
    Dm.sort(axis=1)
    return float(Dm[:, :m].mean())


def equal_n_sensitivity(treat, eligible, idx, E, reps=SENS_REPS, seed=SENS_SEED, control="direct"):
    """Amendment 6: rho's finite-sample bias depends on n (nearest 5 of 7 others is closer than all 5 of
    5), so an arm with fewer parsed samples looks more dispersed. Per qualified item, subsample BOTH
    arms to the smaller parsed n, recompute within-arm rho, repeat `reps` times, average the
    difference, then apply the same sign rule. One generator per comparison, seeded `seed`, items in
    sorted order, direct drawn before treatment in every rep."""
    rng = np.random.default_rng(seed)
    diffs, n_used, unequal = [], {}, []
    for it in eligible:
        ixd, ixt = np.asarray(idx[(it, control)]), np.asarray(idx[(it, treat)])
        n = min(len(ixd), len(ixt))
        if len(ixd) != len(ixt):
            unequal.append(it)
        vals = []
        for _ in range(reps):
            sd = rng.choice(ixd, n, replace=False)
            st = rng.choice(ixt, n, replace=False)
            vals.append(within_rho_mean(E, st) - within_rho_mean(E, sd))
        diffs.append(float(np.mean(vals)))
        n_used[it] = n
    return {"test": sign_test(diffs), "n_used": n_used, "unequal_items": unequal, "reps": reps, "seed": seed}


LENGTH_RATIO_MIN = 1.20   # Amendment 9: flag needs median per-item mean-length ratio >= this
MC_TERMS = ("cyborg", "liquid franchise")   # the Fig 11 prompt's own worked examples


def manipulation_check(rows, leak_ids):
    """Amendment 5, REPORTED NOT A GATE: per primed arm, the share of ACCEPTED primers that pass the
    prompt's own worked example straight through (case-insensitive "cyborg" or "liquid franchise").
    A primer that relays the example cuts within-arm dispersion, as the shared-primer bug did.
    As registered it covers all items; the leak item (Democracy+Banking) can mention "liquid
    franchise" for honest reasons, so the share without it is reported alongside."""
    out = {}
    for arm in ARMS:
        if arm == "direct":
            continue
        acc = [(str(r["pair_id"]), r["primer"].lower()) for r in rows if r["arm"] == arm
               and isinstance(r.get("primer"), str) and r["primer"].strip()
               and r.get("parse_error") != "primer_generation_failed"]
        def tally(xs):
            hit = sum(any(t in p for t in MC_TERMS) for _, p in xs)
            return {"accepted": len(xs), "relays_example": hit,
                    "share": hit / len(xs) if xs else None,
                    **{t: sum(t in p for _, p in xs) for t in MC_TERMS}}
        out[arm] = {"all_items": tally(acc), "without_leak_item": tally([x for x in acc if x[0] not in leak_ids])}
    return out


def score(rows, leak_ids, model, sens_reps=SENS_REPS):
    pre = preconditions(rows)
    by = defaultdict(lambda: defaultdict(list))          # by[item][arm] -> parsed rows
    for r in rows:
        if r.get("blend") and r["arm"] in ARMS:
            by[str(r["pair_id"])][r["arm"]].append(r)
    # every item that has ANY row, so an item whose responses all failed to parse is listed as
    # excluded (R1) instead of silently vanishing
    items = sorted({str(r["pair_id"]) for r in rows if r["arm"] in ARMS})
    analysed = [i for i in items if i not in leak_ids]

    # embed every generic space and every property once
    keys, texts, prop_texts, prop_span = [], [], [], []
    for it in items:
        for arm in ARMS:
            for r in by[it][arm]:
                keys.append((it, arm)); texts.append(r["blend"]["generic_space"])
                ps = properties(r["blend"]); prop_span.append((len(prop_texts), len(prop_texts) + len(ps)))
                prop_texts.extend(ps)
    enc = lambda xs: (np.asarray(model.encode(xs, normalize_embeddings=True, show_progress_bar=False),
                                 dtype=np.float32) if xs else np.zeros((0, 384), np.float32))
    E, P = enc(texts), enc(prop_texts)
    idx = defaultdict(list)
    for n_, k in enumerate(keys):
        idx[k].append(n_)
    prop_emb = [P[a:b] for a, b in prop_span]

    # our own theta: 99th pct of property-pair cosine across different samples, same item, same arm
    sims = []
    for it in analysed:
        for arm in ARMS:
            ix = idx[(it, arm)]
            for a in range(len(ix)):
                for b in range(a + 1, len(ix)):
                    pa, pb = prop_emb[ix[a]], prop_emb[ix[b]]
                    if len(pa) and len(pb):
                        sims.extend((pa @ pb.T).ravel().tolist())
    theta_ours = float(np.percentile(sims, 99)) if sims else float("nan")

    ent = sorted({r["u"] for r in rows} | {r["v"] for r in rows})
    Ent = dict(zip(ent, enc(ent)))
    rng = np.random.default_rng(20261228)

    def arm_stats(it, arm):
        ix = idx[(it, arm)]
        rs = by[it][arm]
        u, v = rs[0]["u"], rs[0]["v"]
        within = [rho(i, ix, E) for i in ix]
        pooled_pool = [j for a in ARMS for j in idx[(it, a)]]
        pooled = [rho(i, pooled_pool, E) for i in ix]
        sur, nul = [], []
        others = [e for e in ent if e not in (u, v)]
        for i in ix:
            sur.append(1.0 - 0.5 * float(E[i] @ Ent[u] + E[i] @ Ent[v]))
            if len(others) >= 2:
                a, b = rng.choice(others, size=2, replace=False)
                nul.append(1.0 - 0.5 * float(E[i] @ Ent[a] + E[i] @ Ent[b]))
        m4 = {}
        for label, th in (("theta_paper", THETA_PAPER), ("theta_ours", theta_ours)):
            hits = tot = 0
            for a in range(len(ix)):
                for b in range(a + 1, len(ix)):
                    hits += multiples(prop_emb[ix[a]], prop_emb[ix[b]], th); tot += 1
            m4[label] = hits / tot if tot else None
        mean = lambda xs: float(np.mean([x for x in xs if x is not None])) if any(x is not None for x in xs) else None
        return {"n": len(ix),
                "M3_within": mean(within) if len(ix) >= MIN_SAMPLES else None,
                "M3_pooled": mean(pooled),
                "M1_struct": float(np.mean([K.is_genuine(r["blend"]) for r in rs])),
                "M2_surprise": mean(sur),
                "M2_null_gap": (mean(sur) - mean(nul)) if nul else None,
                "M4_theta_paper": m4["theta_paper"], "M4_theta_ours": m4["theta_ours"],
                "reasoning_len": mean([r.get("raw_len") for r in rs]),
                "triples": float(np.mean([len(r["blend"]["structure"]) for r in rs])),
                "gs_chars": float(np.mean([len(r["blend"]["generic_space"]) for r in rs]))}

    stats = {it: {arm: arm_stats(it, arm) for arm in ARMS if by[it][arm]} for it in items}

    EXPLORATORY = ("M3_pooled", "M1_struct", "M2_surprise", "M2_null_gap", "M4_theta_paper",
                   "M4_theta_ours", "reasoning_len", "triples", "gs_chars")
    comps = {}
    for treat, role in COMPARISONS:
        eligible, excluded = [], {}
        for it in analysed:
            nd = stats[it].get("direct", {}).get("n", 0)
            nt = stats[it].get(treat, {}).get("n", 0)
            if nd >= MIN_SAMPLES and nt >= MIN_SAMPLES:
                eligible.append(it)
            else:
                excluded[it] = f"parsed samples direct={nd}, {treat}={nt} (need >= {MIN_SAMPLES} each, R1)"
        primary_diffs = [stats[it][treat]["M3_within"] - stats[it]["direct"]["M3_within"] for it in eligible]
        explor = {}
        for m in EXPLORATORY:
            d = []
            for it in eligible:
                a, b = stats[it][treat][m], stats[it]["direct"][m]
                d.append(None if a is None or b is None else a - b)
            explor[m] = summary(d)
        unadjusted = sign_test(primary_diffs)     # Amendment 4 test: biased under unequal n, descriptive only
        # Amendment 8: the VERDICT test is the equal-n version (identical to the above when n is equal)
        sens = equal_n_sensitivity(treat, eligible, idx, E, reps=sens_reps)
        vt = sens["test"]
        # Amendment 7 (3): gated on the preconditions of the arms in this comparison
        involved = ("direct", treat)
        valid = all(pre[a]["trunc_pass"] for a in involved)
        # Amendment 7 (5) / 8: treated arm's generic space longer, same items, same sign rule
        len_t = sign_test([stats[it][treat]["gs_chars"] - stats[it]["direct"]["gs_chars"] for it in eligible])
        # Amendment 9: the flag also needs a magnitude, the median per-item ratio of mean length
        ratios = [stats[it][treat]["gs_chars"] / stats[it]["direct"]["gs_chars"] for it in eligible
                  if stats[it]["direct"]["gs_chars"] > 0]
        len_t["median_ratio"] = float(np.median(ratios)) if ratios else None
        len_t["longer_by_rule"] = bool(len_t["effect"] and len_t["median_ratio"] is not None
                                       and len_t["median_ratio"] >= LENGTH_RATIO_MIN)
        length_flag = valid and vt["effect"] and len_t["longer_by_rule"]
        if not valid:
            verdict = "NOT VALID (precondition failed)"
        elif not vt["effect"]:
            verdict = "NO DETECTABLE EFFECT"
        elif length_flag:
            verdict = "DISPERSION DIFFERENCE, CONFOUNDED WITH generic_space LENGTH (no convergence claim)"
        else:
            verdict = "EFFECT"
        comps[treat] = {"role": role, "eligible": eligible, "excluded": excluded, "involved": involved,
                        "valid": valid, "verdict": verdict, "M3_within": vt, "unadjusted": unadjusted,
                        "equal_n": sens, "length": len_t, "length_flag": length_flag,
                        "exploratory": explor}

    # Amendment 6 EXPLORATORY training contrast: cp_trained vs cp_untrained (same task-only primer
    # input, decoding and budget), within-arm rho, sign counts only.
    tc_elig, tc_excl, tc_d = [], {}, []
    for it in analysed:
        na = stats[it].get("cp_untrained", {}).get("n", 0)
        nb = stats[it].get("cp_trained", {}).get("n", 0)
        if na >= MIN_SAMPLES and nb >= MIN_SAMPLES:
            tc_elig.append(it)
            tc_d.append(stats[it]["cp_trained"]["M3_within"] - stats[it]["cp_untrained"]["M3_within"])
        else:
            tc_excl[it] = f"parsed samples cp_untrained={na}, cp_trained={nb} (need >= {MIN_SAMPLES} each, R1)"
    training_contrast = {"eligible": tc_elig, "excluded": tc_excl, "summary": summary(tc_d),
                         "equal_n": equal_n_sensitivity("cp_trained", tc_elig, idx, E, reps=sens_reps,
                                                        control="cp_untrained")}
    parsed_n = {it: {arm: len(idx[(it, arm)]) for arm in ARMS} for it in items}

    leak = {}
    for it in sorted(set(items) & leak_ids):
        probe = enc([LEAK_PROBE_PHRASE])[0]
        leak[it] = {}
        for arm in ARMS:
            ix, rs = idx[(it, arm)], by[it][arm]
            if not ix:
                continue
            leak[it][arm] = {"parsed": len(ix),
                             "mentions_franchise": sum(1 for r in rs if "franchise" in
                                                       (r["blend"]["concept"] + " " + r["blend"]["generic_space"]).lower()),
                             "mean_cos_to_prompt_example": float(np.mean(E[ix] @ probe)),
                             "M3_within": stats[it][arm]["M3_within"]}

    return {"preconditions": pre, "preconditions_pass": all(p["trunc_pass"] for p in pre.values()),
            "manipulation_check": manipulation_check(rows, leak_ids),
            "items_seen": items, "leak_ids": sorted(leak_ids), "theta_ours": theta_ours,
            "n_property_pairs_for_theta": len(sims), "comparisons": comps, "leak_probe": leak,
            "training_contrast": training_contrast, "parsed_n": parsed_n,
            # Amendments 7-8: PRIMARY ONLY; ALL arms' preconditions (ratified in Amendment 8); no length flag
            # verdict "EFFECT" already means: equal-n pass, primary's arms valid, length flag not fired
            "stage2_eligible": comps["cp_trained"]["verdict"] == "EFFECT"
                               and all(p_["trunc_pass"] for p_ in pre.values())}


# ----------------------------------------------------------------------------------------------
# presentation
# ----------------------------------------------------------------------------------------------
def report(res):
    print("=== PRECONDITIONS (per arm) ===")
    for arm, p in res["preconditions"].items():
        print(f"  {arm:13s} rows={p['rows']:4d} parsed={p['parsed']:4d} truncated={p['truncated']:3d} "
              f"({p['trunc_rate']*100:.1f}% {'PASS' if p['trunc_pass'] else 'FAIL'} <=5%) "
              f"primer_failed={p['primer_failed']} answered_task(total/rows)="
              f"{p['primer_answered_task_total']}/{p['rows_with_answered_primer']} parse_errors={p['parse_errors']}")
    if not res["preconditions_pass"]:
        print("  >>> PRECONDITION FAILED: truncation above 5% in some arm. Results below are NOT VALID. <<<")
    print(f"\n  items seen: {len(res['items_seen'])}; leak items excluded from all tests: {res['leak_ids']}")
    print(f"  theta: paper {THETA_PAPER:.3f} (THEIR pool) | ours {res['theta_ours']:.3f} "
          f"(99th pct of {res['n_property_pairs_for_theta']} within-arm property pairs)")

    print("\n=== MANIPULATION CHECK (Amendment 5; reported, not a gate) ===")
    print("  share of accepted primers that relay the prompt's own example (\"cyborg\" / \"liquid franchise\")")
    for arm, mc in res["manipulation_check"].items():
        for scope, d in mc.items():
            sh = "n/a" if d["share"] is None else f"{d['share']*100:.1f}%"
            print(f"  {arm:13s} {scope:17s} {d['relays_example']:3d}/{d['accepted']:3d} = {sh:>6s} "
                  f"(cyborg {d['cyborg']}, liquid franchise {d['liquid franchise']})")
    print("  A high share qualifies any dispersion result: relayed examples pull samples together.")

    print("\n=== PARSED n PER ITEM AND ARM (Amendment 6) ===")
    print("  item  " + " ".join(f"{a:>13s}" for a in ARMS))
    for it, ns in res["parsed_n"].items():
        flag = []
        if it in res["leak_ids"]:
            flag.append("leak, excluded")
        if len(set(ns.values())) > 1:
            flag.append("unequal n")
        print(f"  {it}   " + " ".join(f"{ns[a]:13d}" for a in ARMS) + (f"   <- {', '.join(flag)}" if flag else ""))

    for treat, c in res["comparisons"].items():
        t, e, u_ = c["M3_within"], c["equal_n"], c["unadjusted"]
        print(f"\n=== {c['role']}: M3 within-arm originality, {treat} - direct, predicted > 0 ===")
        print(f"  eligible items: {len(c['eligible'])}; excluded: {len(c['excluded'])}")
        for it, why in c["excluded"].items():
            print(f"    excluded {it}: {why}")
        print(f"  EQUAL-N TEST (Amendment 8: this is the verdict test): both arms subsampled to the smaller parsed n")
        print(f"  per item, {e['reps']} reps, seed {e['seed']}; items with unequal n: {len(e['unequal_items'])} {e['unequal_items']}")
        if t["n"]:
            print(f"    mean={t['mean']:+.4f} sd={t['sd']:.4f}  sign {t['positive']}+/{t['negative']}-/"
                  f"{t['ties']} ties  n={t['n']}  one-sided p={t['p_one_sided']:.4f}")
        print(f"    rule: {t['rule']}")
        if u_["n"]:
            print(f"  unadjusted (biased under unequal n; descriptive only): mean={u_['mean']:+.4f} "
                  f"sign {u_['positive']}+/{u_['negative']}-/{u_['ties']} ties  n={u_['n']}")
        L = c["length"]
        if L["n"]:
            print(f"  LENGTH: generic_space chars, {treat} - direct: mean={L['mean']:+.1f} "
                  f"sign {L['positive']}+/{L['negative']}-/{L['ties']} ties (n={L['n']})"
                  f"; median per-item length ratio {L['median_ratio']:.3f}"
                  f"  -> {'FLAG CONDITION MET (sign rule AND ratio >= ' + str(LENGTH_RATIO_MIN) + ')' if L['longer_by_rule'] else 'flag condition not met (Amendment 9: needs sign rule AND median ratio >= ' + str(LENGTH_RATIO_MIN) + ')'}")
        else:
            print(f"  LENGTH: generic_space chars equal on every item ({L['ties']} ties)")
        print(f"  VERDICT: {c['verdict']}")
        if c["verdict"] == "EFFECT":
            print("  MEANING (Amendment 6 headline guard): less convergent generic spaces under priming. NOT")
            print("  better, valid, useful or more creative blends; that needs Stage 2, on judged dimensions only.")
        elif c["verdict"] == "NO DETECTABLE EFFECT":
            print("  A miss is not evidence of no effect or of equivalence (Amendment 6).")
        elif c["verdict"].startswith("DISPERSION DIFFERENCE"):
            print("  >>> Amendments 8-9: the treated arm's generic spaces are longer (sign rule AND median ratio >= 1.20),")
            print("  and padding alone can win this test. No claim about convergence of ideas; Stage 2 is blocked. <<<")
        else:
            bad = [a_ for a_ in c["involved"] if not res["preconditions"][a_]["trunc_pass"]]
            print(f"  >>> NOT VALID: truncation above 5% in {bad}; the sign counts above carry no verdict. <<<")
        print(f"  -- EXPLORATORY for {treat} - direct (unadjusted for n; sign counts only, no claim) --")
        for m, s in c["exploratory"].items():
            if s is None:
                print(f"    {m:15s} not computable"); continue
            print(f"    {m:15s} mean={s['mean']:+.4f} sd={s['sd']:.4f} sign {s['positive']}+/{s['negative']}-/{s['ties']}=0 (n={s['n_items']})")

    print(f"\n=== Stage 2 eligible: {'yes' if res['stage2_eligible'] else 'no'} (needs owner approval) ===")
    print("  rule (Amendments 8-9): equal-n PRIMARY passes, every arm's truncation <=5%, and the length flag does NOT")
    print("  fire. Eligible is not approved.")

    tc = res["training_contrast"]
    print("\n=== EXPLORATORY TRAINING CONTRAST: cp_trained - cp_untrained, within-arm rho ===")
    print("  cp_trained vs direct does NOT isolate RL training (primer present AND trained); this is the")
    print("  training contrast. Sign counts only, no claim.")
    print(f"  eligible items: {len(tc['eligible'])}; excluded: {len(tc['excluded'])} {sorted(tc['excluded'])}")
    q, s_ = tc["equal_n"]["test"], tc["summary"]
    if q["n"]:
        print(f"  equal-n ({tc['equal_n']['reps']} reps, unequal-n items {len(tc['equal_n']['unequal_items'])}): "
              f"mean={q['mean']:+.4f} sd={q['sd']:.4f} sign {q['positive']}+/{q['negative']}-/{q['ties']}=0 (n={q['n']})")
    if s_:
        print(f"  unadjusted (biased under unequal n; descriptive only): mean={s_['mean']:+.4f} "
              f"sign {s_['positive']}+/{s_['negative']}-/{s_['ties']}=0 (n={s_['n_items']})")

    if res["leak_probe"]:
        print("\n=== LEAK PROBE (Democracy+Banking, n=1 item: ANECDOTE, not a test) ===")
        for it, arms in res["leak_probe"].items():
            for arm, s in arms.items():
                m3 = "n/a" if s["M3_within"] is None else f"{s['M3_within']:.4f}"
                print(f"  {it} {arm:13s} parsed={s['parsed']} mentions 'franchise'={s['mentions_franchise']} "
                      f"cos to prompt example={s['mean_cos_to_prompt_example']:.3f} M3_within={m3}")
    print("\nNOT comparable to Kombine's Table 7: their originality pool is 35 models; ours is one model's arms.")


def main(path="results/gen.jsonl", items_path=str(HERE / "fig4_items.json")):
    from sentence_transformers import SentenceTransformer
    res = score(load_rows(path), load_leak_ids(items_path), SentenceTransformer(EMBEDDER))
    report(res)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
