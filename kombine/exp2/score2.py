"""Exp 2 scorer. Implements exp2/PREREGISTRATION.md (db85b0e) and its Amendment 1 (104cb34):
placeholder copies count as copies of the shown format example and stay in the PRIMARY; swap generic
space "a structure that keeps its form while its surroundings change"; scorer rules R3-R6 ratified.

Ownership: this file and exp2/tests/ belong to session bf0dff (scorer). gen2.py, the prompts, the
preregistration and exp2/results/ belong to session 6dcb44.

PRIMARY        within-arm M3 rho, EQUAL-N (Exp 1 Amendment 8), no_example > original, >= 13/18,
               R1/R2, truncation gate <= 5% in both arms, length flag (Exp 1 Amendment 9).
KEY SECONDARY  string-defined copies (EXACT, CONTAINS) of all three format examples in every arm;
               sign test on per-item EXACT cyborg copies, original > no_example, ties dropped,
               exact one-sided binomial p < 0.05.
EXPLORATORY    swapped vs original and swapped vs no_example dispersion (same machinery, no verdict);
               distinct two-word openings; coinages (R4); parse failures; reasoning length (R5).
Copies are matched by STRING only, never MiniLM (MiniLM also scores dispersion). Imports the frozen
Exp 1 scorer (../src/metrics.py) unchanged for rho, equal-n subsampling and the sign test.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import metrics as M  # noqa: E402

ARMS2 = ("original", "no_example", "swapped")
PRIMARY = ("no_example", "original")                       # (treat, control), predicted treat > control
EXPLORATORY_PAIRS = (("swapped", "original"), ("swapped", "no_example"))
# format examples shown in line 22 of each prompt: (generic space, CONTAINS key phrase)
EXAMPLES = {"cyborg": ("a functional system whose parts can fail and be replaced", "parts can fail and be replaced"),
            "houseboat": ("a structure that keeps its form while its surroundings change",
                          "keeps its form while its surroundings change")}
PLACEHOLDER = "<one phrase naming the shared schema>"
PLACEHOLDER_KEY = "naming the shared schema"
SHOWN = {"original": "cyborg", "swapped": "houseboat", "no_example": "placeholder"}
COPY_KINDS = ("cyborg", "houseboat", "placeholder")
_COIN_HEAD = re.compile(r"^[A-Z][\w-]*(\s+[A-Z][\w-]*)*\s*[:(]")
_COIN_ACRO = re.compile(r"\([A-Z]{2,}\)")


def normalise(s):
    """R3: lowercase, strip, drop a trailing period, collapse whitespace. No quote stripping."""
    s = s.lower().strip()
    if s.endswith("."):
        s = s[:-1]
    return " ".join(s.split())


def copy_flags(g):
    """EXACT and CONTAINS copy flags of each format example for one generic space."""
    n = normalise(g)
    out = {}
    for name, (ex, key) in EXAMPLES.items():
        out[name] = {"exact": n == normalise(ex), "contains": key in n}
    out["placeholder"] = {"exact": n == normalise(PLACEHOLDER),
                          "contains": n == normalise(PLACEHOLDER) or PLACEHOLDER_KEY in n or n.startswith("<")}
    return out


def is_coinage(g):
    """R4, on the raw generic space."""
    return bool(_COIN_HEAD.match(g) or _COIN_ACRO.search(g))


def opening(g):
    return " ".join(normalise(g).split()[:2]).strip(",.:;")


def reasoning_len(r):
    """R5: characters of thinking = raw_len - len(raw)."""
    return r.get("raw_len", 0) - len(r.get("raw") or "")


def load_leak_ids(items_path):
    return {str(it["id"]) for it in json.load(open(items_path)) if it.get("prompt_leak")}


def preconditions(rows):
    out = {}
    for arm in ARMS2:
        R = [r for r in rows if r["arm"] == arm]
        trunc = sum(1 for r in R if r.get("truncated"))
        rate = trunc / len(R) if R else 0.0
        out[arm] = {"rows": len(R), "parsed": sum(1 for r in R if r.get("blend")), "truncated": trunc,
                    "trunc_rate": rate, "trunc_pass": rate <= M.TRUNC_MAX,
                    "parse_errors": dict(Counter(r["parse_error"] for r in R if r.get("parse_error")))}
    return out


def compare(treat, control, items, idx, E, gs_chars, pre, sens_reps):
    """Exp 1 machinery for one comparison: R1 eligibility, equal-n verdict test, unadjusted test
    (descriptive), truncation gate, length flag (sign rule AND median ratio >= 1.20), verdict."""
    eligible, excluded = [], {}
    for it in items:
        nc, nt = len(idx[(it, control)]), len(idx[(it, treat)])
        if nc >= M.MIN_SAMPLES and nt >= M.MIN_SAMPLES:
            eligible.append(it)
        else:
            excluded[it] = f"parsed {control}={nc}, {treat}={nt} (need >= {M.MIN_SAMPLES} each, R1)"
    unadjusted = M.sign_test([M.within_rho_mean(E, idx[(it, treat)]) - M.within_rho_mean(E, idx[(it, control)])
                              for it in eligible])
    sens = M.equal_n_sensitivity(treat, eligible, idx, E, reps=sens_reps, control=control)
    vt = sens["test"]
    valid = pre[treat]["trunc_pass"] and pre[control]["trunc_pass"]
    len_t = M.sign_test([gs_chars[(it, treat)] - gs_chars[(it, control)] for it in eligible])
    ratios = [gs_chars[(it, treat)] / gs_chars[(it, control)] for it in eligible if gs_chars[(it, control)] > 0]
    len_t["median_ratio"] = float(np.median(ratios)) if ratios else None
    len_t["longer_by_rule"] = bool(len_t["effect"] and len_t["median_ratio"] is not None
                                   and len_t["median_ratio"] >= M.LENGTH_RATIO_MIN)
    length_flag = bool(valid and vt["effect"] and len_t["longer_by_rule"])
    if not valid:
        verdict = "NOT VALID (precondition failed)"
    elif not vt["effect"]:
        verdict = "NO DETECTABLE EFFECT"
    elif length_flag:
        verdict = "DISPERSION DIFFERENCE, CONFOUNDED WITH generic_space LENGTH (no convergence claim)"
    else:
        verdict = "EFFECT"
    return {"treat": treat, "control": control, "eligible": eligible, "excluded": excluded, "valid": valid,
            "equal_n": sens, "test": vt, "unadjusted": unadjusted, "length": len_t,
            "length_flag": length_flag, "verdict": verdict}


def copy_sign_test(per_item_orig, per_item_noex):
    """Per-item EXACT cyborg copies, original > no_example, ties dropped, exact one-sided binomial."""
    d = [a - b for a, b in zip(per_item_orig, per_item_noex)]
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n = pos + neg
    p = M.binom_tail(pos, n) if n else None
    return {"positive": pos, "negative": neg, "ties": len(d) - n, "n": n, "p_one_sided": p,
            "effect": bool(p is not None and p < M.ALPHA)}


def score(rows, leak_ids, model, sens_reps=M.SENS_REPS):
    pre = preconditions(rows)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("blend") and r["arm"] in ARMS2:
            by[str(r["pair_id"])][r["arm"]].append(r)
    items = sorted({str(r["pair_id"]) for r in rows if r["arm"] in ARMS2} - set(leak_ids))

    keys, texts = [], []
    for it in items:
        for arm in ARMS2:
            for r in by[it][arm]:
                keys.append((it, arm)); texts.append(r["blend"]["generic_space"])
    E = (np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
         if texts else np.zeros((0, 384), np.float32))
    idx = defaultdict(list)
    for n_, k in enumerate(keys):
        idx[k].append(n_)
    gs_chars = {(it, arm): (float(np.mean([len(r["blend"]["generic_space"]) for r in by[it][arm]]))
                            if by[it][arm] else 0.0) for it in items for arm in ARMS2}

    primary = compare(*PRIMARY, items, idx, E, gs_chars, pre, sens_reps)
    exploratory = {f"{t} - {c}": compare(t, c, items, idx, E, gs_chars, pre, sens_reps)
                   for t, c in EXPLORATORY_PAIRS}

    # KEY SECONDARY: copies of every format example in every arm (parsed rows only)
    copies = {}
    per_item_cyborg_exact = {arm: [] for arm in ARMS2}
    for arm in ARMS2:
        tab = {k: {"exact": 0, "contains": 0, "items_exact": set(), "items_contains": set()} for k in COPY_KINDS}
        nparsed = 0
        for it in items:
            c_exact = 0
            for r in by[it][arm]:
                nparsed += 1
                f = copy_flags(r["blend"]["generic_space"])
                for k in COPY_KINDS:
                    if f[k]["exact"]:
                        tab[k]["exact"] += 1; tab[k]["items_exact"].add(it)
                    if f[k]["contains"]:
                        tab[k]["contains"] += 1; tab[k]["items_contains"].add(it)
                c_exact += f["cyborg"]["exact"]
            per_item_cyborg_exact[arm].append(c_exact)
        for k in COPY_KINDS:
            tab[k]["items_exact"] = len(tab[k]["items_exact"]); tab[k]["items_contains"] = len(tab[k]["items_contains"])
        copies[arm] = {"parsed": nparsed, "by_example": tab}
    copy_test = copy_sign_test(per_item_cyborg_exact["original"], per_item_cyborg_exact["no_example"])
    shown = {arm: copies[arm]["by_example"][SHOWN[arm]] for arm in ARMS2}

    # EXPLORATORY descriptives
    desc = {}
    for arm in ARMS2:
        gs = [r["blend"]["generic_space"] for it in items for r in by[it][arm]]
        opens = Counter(opening(g) for g in gs)
        allr = [r for r in rows if r["arm"] == arm and str(r["pair_id"]) in items]
        desc[arm] = {"parsed": len(gs), "distinct_openings": len(opens), "top_openings": opens.most_common(3),
                     "coinages": sum(is_coinage(g) for g in gs),
                     "parse_failures": sum(1 for r in allr if not r.get("blend")),
                     "reasoning_len_mean": float(np.mean([reasoning_len(r) for r in allr])) if allr else None}
    rl = {}
    for t in ("no_example", "swapped"):
        d = []
        for it in items:
            a = [reasoning_len(r) for r in rows if r["arm"] == t and str(r["pair_id"]) == it]
            b = [reasoning_len(r) for r in rows if r["arm"] == "original" and str(r["pair_id"]) == it]
            d.append(float(np.mean(a) - np.mean(b)) if a and b else None)
        rl[f"{t} - original"] = M.summary(d)

    return {"pre": pre, "items": items, "leak_excluded": sorted(set(leak_ids)), "primary": primary,
            "exploratory": exploratory, "copies": copies, "copy_test": copy_test, "shown": shown,
            "per_item_cyborg_exact": per_item_cyborg_exact, "desc": desc, "reasoning_len": rl,
            "parsed_n": {it: {arm: len(idx[(it, arm)]) for arm in ARMS2} for it in items}}


def _fmt_test(s):
    p = s["p_one_sided"]
    return (f"mean={s['mean']:+.4f} sd={s['sd']:.4f} sign {s['positive']}+/{s['negative']}-/{s['ties']} ties "
            f"n={s['n']} one-sided p={p:.4f}" if s["n"] else "no eligible items")


def report(res):
    print("=== PRECONDITIONS (per arm) ===")
    for arm, p in res["pre"].items():
        print(f"  {arm:11s} rows={p['rows']:4d} parsed={p['parsed']:4d} truncated={p['truncated']:3d} "
              f"({100 * p['trunc_rate']:.1f}% {'PASS' if p['trunc_pass'] else 'FAIL'} <=5%) parse_errors={p['parse_errors']}")
    print(f"  items: {len(res['items'])}; leak items excluded: {res['leak_excluded'] or 'none'}\n")

    print("=== PARSED n PER ITEM AND ARM ===")
    print("  item " + "".join(f"{a:>12s}" for a in ARMS2))
    for it, d in res["parsed_n"].items():
        flag = "   <- unequal n" if len(set(d.values())) > 1 else ""
        print(f"  {it:4s} " + "".join(f"{d[a]:12d}" for a in ARMS2) + flag)
    print()

    def block(c, title, is_primary):
        print(f"=== {title}: within-arm M3, {c['treat']} - {c['control']}, predicted > 0 ===")
        print(f"  eligible items: {len(c['eligible'])}; excluded: {len(c['excluded'])} {c['excluded'] or ''}")
        e = c["equal_n"]
        print(f"  EQUAL-N TEST ({'the verdict test' if is_primary else 'sign counts only'}): {e['reps']} reps, "
              f"seed {e['seed']}; items with unequal n: {len(e['unequal_items'])} {e['unequal_items']}")
        print(f"    {_fmt_test(c['test'])}")
        print(f"    rule: {c['test']['rule']}")
        print(f"  unadjusted (biased under unequal n; descriptive only): {_fmt_test(c['unadjusted'])}")
        L = c["length"]
        if L["n"]:
            print(f"  LENGTH: generic_space chars, {c['treat']} - {c['control']}: mean={L['mean']:+.1f} "
                  f"sign {L['positive']}+/{L['negative']}-/{L['ties']} ties (n={L['n']}); median per-item length "
                  f"ratio {L['median_ratio']:.3f}  -> "
                  + ("FLAG CONDITION MET" if L["longer_by_rule"] else "flag condition not met (needs sign rule AND ratio >= 1.2)"))
        else:
            print("  LENGTH: no non-tied items")
        if is_primary:
            print(f"  VERDICT: {c['verdict']}")
            if c["verdict"] == "EFFECT":
                print("  MEANING: less convergent generic spaces without the worked example, for one 1.7B model on 18 items.\n"
                      "  NOT better or more creative blends. Says nothing about Kombine's 35 models.")
        else:
            print("  (EXPLORATORY: no verdict, no claim)")
        print()

    block(res["primary"], "PRIMARY", True)

    print("=== KEY SECONDARY: copies of each format example, string match only (R3) ===")
    print("  arm         parsed | " + " | ".join(f"{k}: exact/contains (items)" for k in COPY_KINDS))
    for arm in ARMS2:
        c = res["copies"][arm]
        cells = [f"{k}: {t['exact']}/{t['contains']} ({t['items_exact']}/{t['items_contains']})"
                 for k, t in c["by_example"].items()]
        print(f"  {arm:11s} {c['parsed']:6d} | " + " | ".join(cells))
    print("  copy of the SHOWN format example (exact, share of parsed):")
    for arm in ARMS2:
        t, n = res["shown"][arm], res["copies"][arm]["parsed"]
        print(f"    {arm:11s} shown={SHOWN[arm]:11s} exact {t['exact']}/{n} = {100 * t['exact'] / n if n else 0:.1f}%  "
              f"contains {t['contains']}/{n}  items with >=1 exact: {t['items_exact']}")
    ct = res["copy_test"]
    print(f"  SIGN TEST per-item EXACT cyborg copies, original > no_example: {ct['positive']}+/{ct['negative']}-/"
          f"{ct['ties']} ties, n={ct['n']}, one-sided p="
          + (f"{ct['p_one_sided']:.4f}" if ct["p_one_sided"] is not None else "n/a")
          + f" -> {'p < 0.05' if ct['effect'] else 'not significant'}")
    print("  Interpretation (Amendment 1): a similar shown-example rate in swapped and original means anchoring\n"
          "  follows the example shown; a LOWER houseboat rate is AMBIGUOUS (cyborg-specific vs poorer fit).\n")

    for name, c in res["exploratory"].items():
        block(c, f"EXPLORATORY {name}", False)

    print("=== EXPLORATORY descriptives (no claim) ===")
    for arm, d in res["desc"].items():
        print(f"  {arm:11s} distinct 2-word openings {d['distinct_openings']}/{d['parsed']}  top3 {d['top_openings']}")
        print(f"  {'':11s} coinages (R4) {d['coinages']}/{d['parsed']}  parse failures {d['parse_failures']}  "
              f"mean reasoning chars (R5) {d['reasoning_len_mean']:.0f}")
    for name, s in res["reasoning_len"].items():
        if s:
            print(f"  reasoning_len {name}: mean={s['mean']:+.1f} sign {s['positive']}+/{s['negative']}-/{s['ties']} (n={s['n_items']})")
    print("\nScope: one 1.7B model, 18 items, one swap example. Nothing about Kombine's 35 models or Table 7.")


def main(path=str(HERE / "results" / "gen2.jsonl"), items_path=str(HERE / "items18.json")):
    from sentence_transformers import SentenceTransformer
    res = score(M.load_rows(path), load_leak_ids(items_path), SentenceTransformer(M.EMBEDDER))
    report(res)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
