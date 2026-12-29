"""Exp 3 scorer: does Creative Priming (trained primer, full CP package) help on Kombine?

Plan: exp3/PROPOSAL.md, FROZEN at 02aaedd, plus Amendment A1 (bf5a9f0) and Note N1 (e463d2c).
Two arms: direct vs cp_trained, 18 items, k=8 (or samples 0-5 if the owner picks k=6, N1).

E1 VALIDITY (R1, R2, R5, R14, R19, A1): per item, the intention-to-treat share of VALID blends, VALID being a
  majority of 3 judges on generic_ok AND on coherent. Unparsed, truncated and primer-failed rows count as
  NOT VALID. Parsed artifacts without a complete panel are left out of the primary denominator and counted
  NOT VALID in a sensitivity. The per-item difference is cp_trained - direct. Tests: an exact 2^n sign-flip
  permutation test, two-sided. NOT WORSE (NI) needs BOTH 5th-percentile bounds above -0.10: the item
  bootstrap of the paired differences and the Jeffreys-smoothed parametric bootstrap.
E2 ORIGINALITY (R17): within-arm M3 (metrics.py unchanged) on 8-word generic-space prefixes, equal-n,
  one-sided sign test of at least 13/18 (with the R2 fallback). Full-text M3 and the Amendment 9 length
  flag are reported.
The verdict follows the 7-rule precedence table in PROPOSAL.md (v4).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE.parent / "exp2"))
import metrics as M  # noqa: E402
import score2 as S2  # noqa: E402  (copy_flags, is_coinage; nothing else)

TREAT, CTRL = "cp_trained", "direct"
ARMS3 = (CTRL, TREAT)
JUDGES = ("claude-haiku-4-5", "claude-sonnet-5-5", "claude-opus-5-5")
PREFIX_WORDS = 8
MARGIN = -0.10
LOWER_PCT = 5            # 5th percentile of a two-sided 90% interval = one-sided 5% bound
BOOT_REPS, BOOT_SEED = 10000, 20261229
LPM_REPS = 2000
ALPHA_E1 = 0.05


# ---------- helpers ----------

def prefix(g, w=PREFIX_WORDS):
    """R17: str.split() on whitespace (punctuation stays attached), first w words, single spaces."""
    return " ".join(g.split()[:w])


def parsed_ok(r):
    b = r.get("blend")
    return (not r.get("parse_error")) and isinstance(b, dict) and isinstance(b.get("generic_space"), str)


def judgeable(r):
    """R5: only parsed, non-truncated rows go to the judges."""
    return parsed_ok(r) and not r.get("truncated")


def load_rows(path, leak_ids, k_use=None):
    rows = [r for r in M.load_rows(path) if r["pair_id"] not in leak_ids and r["arm"] in ARMS3]
    if k_use is not None:
        rows = [r for r in rows if r["sample"] < k_use]
    return rows


def load_judgments(path):
    """First successful result per (artifact, judge); a pair failed only if it never succeeded."""
    J, failed = defaultdict(dict), set()
    if path is None or not Path(path).exists():
        return J, Counter()
    for line in Path(path).open():
        if not line.strip():
            continue
        d = json.loads(line)
        key = (d["pair_id"], d["arm"], d["sample"])
        if d.get("result") is None:
            failed.add(key + (d["judge"],))
        elif d["judge"] not in J[key]:
            J[key][d["judge"]] = d["result"]
    errs = Counter((a, j) for (i, a, s, j) in failed if j not in J[(i, a, s)])
    return J, errs


def panel_valid(res):
    """Majority of 3 on generic_ok AND majority of 3 on coherent (Stage 2 / Exp 1 Amendment 4)."""
    G = sum(bool(res[j]["generic_ok"]) for j in JUDGES) >= 2
    V = sum(bool(res[j]["coherent"]) for j in JUDGES) >= 2
    return G and V


def preconditions(rows):
    out = {}
    for arm in ARMS3:
        R = [r for r in rows if r["arm"] == arm]
        trunc = sum(1 for r in R if r.get("truncated"))
        rate = trunc / len(R) if R else 0.0
        out[arm] = {"rows": len(R), "parsed": sum(1 for r in R if parsed_ok(r)), "truncated": trunc,
                    "trunc_rate": rate, "trunc_pass": rate <= M.TRUNC_MAX,
                    "primer_failed": sum(1 for r in R if r.get("parse_error") == "primer_generation_failed"),
                    "parse_errors": dict(Counter(r["parse_error"] for r in R if r.get("parse_error")))}
    return out


# ---------- E1 statistics ----------

def sign_flip_p(d):
    """Exact two-sided sign-flip permutation p for the mean of d (sharp null, R14). Zeros contribute nothing."""
    d = np.asarray(d, dtype=float)
    n = d.size
    if n == 0 or np.all(d == 0):
        return 1.0
    bits = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(np.int8)
    means = ((2 * bits - 1) @ d) / n
    obs = abs(d.mean())
    return float(np.mean(np.abs(means) >= obs - 1e-12))


def item_bootstrap_lower(d, reps=BOOT_REPS, seed=BOOT_SEED):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, (reps, d.size))].mean(1)
    return float(np.percentile(means, LOWER_PCT)), float(np.percentile(means, 100 - LOWER_PCT))


def smoothed_bootstrap_lower(cnt_t, den_t, cnt_c, den_c, reps=BOOT_REPS, seed=BOOT_SEED):
    """A1: items fixed; each cell count ~ Binomial(den, (k+0.5)/(den+1)) (Jeffreys-adjusted rate)."""
    rng = np.random.default_rng(seed)
    ct, nt, cc, nc = (np.asarray(x, dtype=float) for x in (cnt_t, den_t, cnt_c, den_c))
    bt = rng.binomial(nt.astype(int), (ct + 0.5) / (nt + 1), (reps, ct.size)) / nt
    bc = rng.binomial(nc.astype(int), (cc + 0.5) / (nc + 1), (reps, cc.size)) / nc
    means = (bt - bc).mean(1)
    return float(np.percentile(means, LOWER_PCT)), float(np.percentile(means, 100 - LOWER_PCT))


def within_cell_bootstrap(cnt_t, den_t, cnt_c, den_c, reps=BOOT_REPS, seed=BOOT_SEED):
    """Descriptive only (A1): nonparametric within-cell resampling = Binomial(den, k/den). Boundary cells never vary."""
    rng = np.random.default_rng(seed)
    ct, nt, cc, nc = (np.asarray(x, dtype=float) for x in (cnt_t, den_t, cnt_c, den_c))
    bt = rng.binomial(nt.astype(int), ct / nt, (reps, ct.size)) / nt
    bc = rng.binomial(nc.astype(int), cc / nc, (reps, cc.size)) / nc
    means = (bt - bc).mean(1)
    return float(np.percentile(means, LOWER_PCT)), float(np.percentile(means, 100 - LOWER_PCT))


def t_lower(d):
    from scipy import stats
    d = np.asarray(d, dtype=float)
    if d.size < 2 or d.std(ddof=1) == 0:
        return float(d.mean()), float(d.mean())
    h = stats.t.ppf(0.95, d.size - 1) * d.std(ddof=1) / np.sqrt(d.size)
    return float(d.mean() - h), float(d.mean() + h)


def e1_cells(rows, J, items, mode="primary"):
    """Per item x arm: (VALID count, denominator).
    primary: ITT. Non-judgeable rows (unparsed, truncated, primer-failed) are NOT VALID; parsed rows
      without a complete panel are left out of the denominator.
    incomplete_as_invalid: as primary, but an incomplete panel counts NOT VALID.
    parsed_only (R5 sensitivity): only judgeable rows with a complete panel."""
    cnt, den, n_incomplete = {}, {}, Counter()
    for it in items:
        for arm in ARMS3:
            c = n = 0
            for r in rows:
                if r["pair_id"] != it or r["arm"] != arm:
                    continue
                key = (it, arm, r["sample"])
                if not judgeable(r):
                    if mode != "parsed_only":
                        n += 1
                    continue
                res = J.get(key, {})
                if len(res) < len(JUDGES):
                    n_incomplete[arm] += 1
                    if mode == "incomplete_as_invalid":
                        n += 1
                    continue
                n += 1
                c += int(panel_valid(res))
            cnt[(it, arm)], den[(it, arm)] = c, n
    return cnt, den, n_incomplete


def e1_analysis(rows, J, items, mode="primary", reps=BOOT_REPS):
    cnt, den, n_inc = e1_cells(rows, J, items, mode)
    use = [it for it in items if den[(it, TREAT)] > 0 and den[(it, CTRL)] > 0]
    share = {k: cnt[k] / den[k] for k in cnt if den[k] > 0}
    d = np.array([share[(it, TREAT)] - share[(it, CTRL)] for it in use], dtype=float)
    out = {"mode": mode, "items": use, "n_items": len(use), "incomplete": dict(n_inc),
           "rate": {a: (sum(cnt[(it, a)] for it in use) / max(1, sum(den[(it, a)] for it in use))) for a in ARMS3},
           "diffs": d.tolist()}
    if d.size == 0:
        out.update(mean=None, p=None, sign=None, item_ci=None, smooth_ci=None, t_ci=None, cell_ci=None, NI=False)
        return out
    ct = [cnt[(it, TREAT)] for it in use]; nt = [den[(it, TREAT)] for it in use]
    cc = [cnt[(it, CTRL)] for it in use]; nc = [den[(it, CTRL)] for it in use]
    item_ci = item_bootstrap_lower(d, reps)
    smooth_ci = smoothed_bootstrap_lower(ct, nt, cc, nc, reps)
    out.update(mean=float(d.mean()), p=sign_flip_p(d),
               sign={"pos": int((d > 0).sum()), "neg": int((d < 0).sum()), "ties": int((d == 0).sum())},
               item_ci=item_ci, smooth_ci=smooth_ci, t_ci=t_lower(d),
               cell_ci=within_cell_bootstrap(ct, nt, cc, nc, reps),
               boundary={a: sum(1 for it in use if cnt[(it, a)] in (0, den[(it, a)])) for a in ARMS3},
               NI=bool(item_ci[0] > MARGIN and smooth_ci[0] > MARGIN))
    return out


def lpm_length(rows, J, items, reps=LPM_REPS, seed=BOOT_SEED):
    """R10: OLS VALID(0/1) ~ arm + log(generic_space words) + item FE, on judgeable complete-panel artifacts;
    item-cluster bootstrap CI for the arm coefficient."""
    X_rows = []
    for r in rows:
        if r["pair_id"] not in items or not judgeable(r):
            continue
        res = J.get((r["pair_id"], r["arm"], r["sample"]), {})
        if len(res) < len(JUDGES):
            continue
        w = max(1, len(r["blend"]["generic_space"].split()))
        X_rows.append((r["pair_id"], float(r["arm"] == TREAT), np.log(w), float(panel_valid(res))))
    if not X_rows:
        return None

    def fit(data):
        its = sorted({x[0] for x in data})
        if len(its) < 2:
            return None
        pos = {it: i for i, it in enumerate(its)}
        X = np.zeros((len(data), 2 + len(its)))
        for n, (it, a, lw, _) in enumerate(data):
            X[n, 0], X[n, 1], X[n, 2 + pos[it]] = a, lw, 1.0
        y = np.array([x[3] for x in data])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(beta[0])

    coef = fit(X_rows)
    by_item = defaultdict(list)
    for x in X_rows:
        by_item[x[0]].append(x)
    its = sorted(by_item)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        pick = rng.choice(len(its), len(its), replace=True)
        data = []
        for j, k in enumerate(pick):   # relabel resampled clusters so duplicates get their own fixed effect
            data += [(f"{its[k]}#{j}",) + x[1:] for x in by_item[its[k]]]
        b = fit(data)
        if b is not None:
            boots.append(b)
    return {"coef": coef, "ci": (float(np.percentile(boots, 5)), float(np.percentile(boots, 95))) if boots else None,
            "n": len(X_rows)}


# ---------- E2 ----------

def e2_analysis(rows, items, model, sens_reps=M.SENS_REPS):
    pr = [r for r in rows if parsed_ok(r) and r["pair_id"] in items]
    texts_p = [prefix(r["blend"]["generic_space"]) for r in pr]
    texts_f = [r["blend"]["generic_space"] for r in pr]
    enc = lambda xs: np.asarray(model.encode(xs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    Ep, Ef = enc(texts_p), enc(texts_f)
    idx = defaultdict(list)
    for n, r in enumerate(pr):
        idx[(r["pair_id"], r["arm"])].append(n)
    eligible, excluded = [], {}
    for it in items:
        nc, nt = len(idx[(it, CTRL)]), len(idx[(it, TREAT)])
        if nc >= M.MIN_SAMPLES and nt >= M.MIN_SAMPLES:
            eligible.append(it)
        else:
            excluded[it] = f"parsed {CTRL}={nc}, {TREAT}={nt} (min-parsed rule, need >= {M.MIN_SAMPLES})"
    prim = M.equal_n_sensitivity(TREAT, eligible, idx, Ep, reps=sens_reps, control=CTRL)
    full = M.equal_n_sensitivity(TREAT, eligible, idx, Ef, reps=sens_reps, control=CTRL)
    gs = {(it, a): float(np.mean([len(texts_f[n]) for n in idx[(it, a)]])) if idx[(it, a)] else 0.0
          for it in items for a in ARMS3}
    len_t = M.sign_test([gs[(it, TREAT)] - gs[(it, CTRL)] for it in eligible])
    ratios = [gs[(it, TREAT)] / gs[(it, CTRL)] for it in eligible if gs[(it, CTRL)] > 0]
    len_t["median_ratio"] = float(np.median(ratios)) if ratios else None
    len_t["flag"] = bool(len_t["effect"] and len_t["median_ratio"] is not None
                         and len_t["median_ratio"] >= M.LENGTH_RATIO_MIN)
    under8 = {a: (sum(1 for n, r in enumerate(pr) if r["arm"] == a and len(texts_f[n].split()) < PREFIX_WORDS),
                  sum(1 for r in pr if r["arm"] == a)) for a in ARMS3}
    return {"eligible": eligible, "excluded": excluded, "prefix": prim, "full": full, "length": len_t,
            "under8": under8, "pass": bool(prim["test"]["effect"])}


# ---------- verdict ----------

def verdict(pre_ok, e2pass, e1):
    """PROPOSAL.md v4 table; the first match wins."""
    neg = e1["p"] is not None and e1["p"] < ALPHA_E1 and e1["mean"] < 0
    pos = e1["p"] is not None and e1["p"] < ALPHA_E1 and e1["mean"] > 0
    if not pre_ok:
        return "NOT VALID (precondition failed)"
    if e2pass and neg:
        within = e1["item_ci"][0] > MARGIN and e1["smooth_ci"][0] > MARGIN
        return ("TRADE-OFF: higher 8-word prefix dispersion; validity harm detected"
                + (" (both 90% lower bounds within the 10-point margin)" if within else " (beyond the 10-point margin)"))
    if e2pass and e1["NI"]:
        return "HELPS: higher 8-word prefix dispersion, and Fig 17-panel validity non-inferior within 10 points"
    if e2pass:
        return "DISPERSION GAIN, VALIDITY UNRESOLVED: no detected validity cost, non-inferiority not shown (= NO DETECTABLE BENEFIT)"
    if neg:
        return "HURTS: validity harm detected; dispersion gain not detected"
    if pos:
        return "VALIDITY GAIN ONLY: validity higher; dispersion gain not detected"
    return "NO DETECTABLE DIFFERENCE (not equivalence)"


# ---------- descriptives ----------

def descriptives(rows, J, items):
    out = {}
    keys_full = [k for k, v in J.items() if len(v) == len(JUDGES) and k[0] in items]
    for j in JUDGES:
        per = defaultdict(list)
        for k in keys_full:
            per[k[:2]].append(float(bool(J[k][j]["generic_ok"]) and bool(J[k][j]["coherent"])))
        d = [np.mean(per[(it, TREAT)]) - np.mean(per[(it, CTRL)]) for it in items
             if per.get((it, TREAT)) and per.get((it, CTRL))]
        out[j] = {"rate": {a: (float(np.mean([x for (it, aa), v in per.items() if aa == a for x in v]))
                               if any(aa == a for (_, aa) in per) else None) for a in ARMS3},
                  "mean_diff": float(np.mean(d)) if d else None,
                  "sign": (int(sum(x > 0 for x in d)), int(sum(x < 0 for x in d)), int(sum(x == 0 for x in d))),
                  "p": sign_flip_p(d) if d else None}
    pr = [r for r in rows if parsed_ok(r) and r["pair_id"] in items]
    out["coinage"] = {a: (sum(S2.is_coinage(r["blend"]["generic_space"]) for r in pr if r["arm"] == a),
                          sum(1 for r in pr if r["arm"] == a)) for a in ARMS3}
    cop = {}
    for a in ARMS3:
        grp = {"copy": [], "non_copy": []}
        for r in pr:
            if r["arm"] != a or not judgeable(r):
                continue
            res = J.get((r["pair_id"], a, r["sample"]), {})
            if len(res) < len(JUDGES):
                continue
            g = "copy" if S2.copy_flags(r["blend"]["generic_space"])["cyborg"]["exact"] else "non_copy"
            grp[g].append(panel_valid(res))
        cop[a] = {g: (sum(v), len(v)) for g, v in grp.items()}
    out["copies"] = cop
    return out


# ---------- top level ----------

def score(rows, J, errs, model, sens_reps=M.SENS_REPS, reps=BOOT_REPS, lpm_reps=LPM_REPS):
    items = sorted({r["pair_id"] for r in rows})
    pre = preconditions(rows)
    e2 = e2_analysis(rows, items, model, sens_reps)
    min_parsed_ok = len(e2["excluded"]) == 0
    pre_ok = all(p["trunc_pass"] for p in pre.values())
    e1 = e1_analysis(rows, J, items, "primary", reps)
    e1_inc = e1_analysis(rows, J, items, "incomplete_as_invalid", reps)
    e1_par = e1_analysis(rows, J, items, "parsed_only", reps)
    lpm = lpm_length(rows, J, items, lpm_reps)
    sens_label = None
    if lpm and e1["mean"] not in (None, 0.0) and np.sign(lpm["coef"]) != np.sign(e1["mean"]):
        sens_label = "LENGTH-SENSITIVE"
    # Clarification C1 (PROPOSAL.md): the min-parsed rule EXCLUDES an item from E2 (R2 fallback), as in Exp 1;
    # it does not invalidate the run. Only the truncation gate is a run-level precondition.
    v = verdict(pre_ok, e2["pass"], e1) if e1["mean"] is not None else "NOT VALID (no E1 data)"
    return {"items": items, "pre": pre, "pre_ok": pre_ok, "min_parsed_ok": min_parsed_ok, "e2": e2, "e1": e1,
            "e1_incomplete_as_invalid": e1_inc, "e1_parsed_only": e1_par, "lpm": lpm, "length_label": sens_label,
            "judge_failures": dict(errs), "desc": descriptives(rows, J, items), "verdict": v}


def _f(x, fmt="+.4f"):
    return "n/a" if x is None else format(x, fmt)


def _ci(c):
    return "n/a" if c is None else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def _e1line(e):
    if e["mean"] is None:
        return "  no data"
    s = e["sign"]
    return (f"  mean d={e['mean']:+.4f}  sign {s['pos']}+/{s['neg']}-/{s['ties']} ties (n={e['n_items']})  "
            f"sign-flip p(two-sided)={e['p']:.4f}\n"
            f"  90% item bootstrap {_ci(e['item_ci'])} | Jeffreys-smoothed {_ci(e['smooth_ci'])}  -> NI (both lower > {MARGIN}): {e['NI']}\n"
            f"  rates: {CTRL} {e['rate'][CTRL]:.3f}, {TREAT} {e['rate'][TREAT]:.3f}; incomplete panels left out: {e['incomplete'] or 'none'}")


def report(res):
    L = ["=== EXP 3: direct vs cp_trained (full CP package, R15). PROPOSAL.md 02aaedd + A1 + N1 ===",
         f"items: {len(res['items'])}", "", "=== PRECONDITIONS ==="]
    for a, p in res["pre"].items():
        L.append(f"  {a:11s} rows={p['rows']:4d} parsed={p['parsed']:4d} truncated={p['truncated']:3d} "
                 f"({100*p['trunc_rate']:.1f}% {'PASS' if p['trunc_pass'] else 'FAIL'} <=5%) primer_failed={p['primer_failed']} "
                 f"parse_errors={p['parse_errors']}")
    L.append(f"  min-parsed rule (>= {M.MIN_SAMPLES} per cell for E2; excludes the item, R2 fallback): {'all items eligible' if res['min_parsed_ok'] else 'items excluded from E2: ' + str(res['e2']['excluded'])}")
    L.append(f"  judge failures (never succeeded): {res['judge_failures'] or 'none'}")
    e2 = res["e2"]; t = e2["prefix"]["test"]; f = e2["full"]["test"]
    L += ["", "=== E2 ORIGINALITY: M3 dispersion of 8-word generic-space prefixes, cp_trained - direct, equal-n ===",
          f"  sign {t['positive']}+/{t['negative']}-/{t['ties']} ties (n={t['n']})  mean={_f(t['mean'])}  one-sided p={_f(t['p_one_sided'], '.4f')}  rule: {t['rule']}  -> E2 PASS: {e2['pass']}",
          f"  full-text M3 (reported): sign {f['positive']}+/{f['negative']}-/{f['ties']}  mean={_f(f['mean'])}  p={_f(f['p_one_sided'], '.4f')}",
          f"  length (Amendment 9, full text): sign {e2['length']['positive']}+/{e2['length']['negative']}-  median ratio {_f(e2['length']['median_ratio'], '.3f')}  flag {'MET' if e2['length']['flag'] else 'not met'}",
          "  generic spaces under 8 words: " + ", ".join(f"{a} {u}/{n}" for a, (u, n) in e2["under8"].items()),
          "", "=== E1 VALIDITY (ITT, primary) ===", _e1line(res["e1"]),
          f"  sensitivity, paired t 90%: {_ci(res['e1'].get('t_ci'))}; nonparametric within-cell (descriptive) {_ci(res['e1'].get('cell_ci'))}; boundary cells (0/8 or 8/8) {res['e1'].get('boundary')}",
          "  sensitivity, incomplete panel = NOT VALID:", _e1line(res["e1_incomplete_as_invalid"]),
          "  sensitivity, parsed-only (R5):", _e1line(res["e1_parsed_only"])]
    lp = res["lpm"]
    L.append(f"  length LPM (R10): arm coef {lp['coef']:+.4f}, 90% item-cluster CI {_ci(lp['ci'])}, n={lp['n']}" if lp else "  length LPM: n/a")
    L.append(f"  length label: {res['length_label'] or 'none'}")
    L += ["", f"=== VERDICT: {res['verdict']}" + (f" [{res['length_label']}]" if res["length_label"] else ""),
          "", "=== DESCRIPTIVES (no verdict) ==="]
    for j in JUDGES:
        d = res["desc"][j]
        rates = ", ".join(f"{a} {v:.3f}" if v is not None else f"{a} n/a" for a, v in d["rate"].items())
        L.append(f"  {j:18s} VALID(own G and V): {rates} | mean d {d['mean_diff'] if d['mean_diff'] is None else round(d['mean_diff'], 4)} sign {d['sign']} p={d['p']}")
    L.append("  coinages (R4): " + ", ".join(f"{a} {c}/{n}" for a, (c, n) in res["desc"]["coinage"].items()))
    L.append("  VALID among exact cyborg copies vs non-copies: " + "; ".join(
        f"{a}: copies {v['copy'][0]}/{v['copy'][1]}, non-copies {v['non_copy'][0]}/{v['non_copy'][1]}" for a, v in res["desc"]["copies"].items()))
    L += ["", "Scope: one 1.7B model, the 18 Fig 4 items (no item generalisation), an all-Claude panel (not the paper's), "
          "the full CP package (no attribution to the primer text or to training). Never 'better blends'."]
    return "\n".join(L)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=str(HERE / "results" / "gen3.jsonl"))
    ap.add_argument("--judgments", default=str(HERE / "results" / "judgments3.jsonl"))
    ap.add_argument("--k", type=int, default=8, choices=(6, 8), help="N1: 6 uses samples 0-5 only")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    leak = M.load_leak_ids(str(HERE.parent / "src" / "fig4_items.json"))
    rows = load_rows(a.gen, leak, None if a.k == 8 else a.k)
    J, errs = load_judgments(a.judgments)
    print(report(score(rows, J, errs, SentenceTransformer(M.EMBEDDER))))


if __name__ == "__main__":
    main()
