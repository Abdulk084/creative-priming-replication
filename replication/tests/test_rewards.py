"""Tests for cp/rewards.py. Synthetic inputs only (basis vectors, random embeddings, fake scores).

Run:  .venv/bin/python tests/test_rewards.py
(also works under pytest if it is installed)
"""

import itertools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp.rewards import (  # noqa: E402
    cos_dist,
    cp_primer_rewards,
    darling_rewards,
    deviation,
    dgrpo_rewards,
    group_advantages,
    partition_diversity,
    sigmoid_gate,
)

T = -5.0
HIGH = 100.0  # an RM score far above T: sigmoid((100 + 5) / 1) == 1.0 in float64
FACTORS = ["C", "D_intra", "D_inter", "J_CP", "D_CP_intra", "D_CP_inter"]


def e(n, dim=8):
    """Standard basis vector e_n."""
    v = np.zeros(dim)
    v[n] = 1.0
    return v


def close(a, b, tol=1e-12):
    return np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=tol, rtol=0)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# --------------------------------------------------------------------------------------
# Slow reference implementations, written loop-by-loop straight from the paper's equations
# --------------------------------------------------------------------------------------

def d_scalar(a, b):
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return min(1.0, max(0.0, 1.0 - cos))


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def slow_cp(resp, rm, prim, judge, ref, use_deviation, T=-5.0, tau=1.0):
    B, Gcp, Gr, _ = resp.shape
    out = {k: np.zeros((B, Gcp)) for k in ["reward"] + FACTORS}
    for j in range(B):
        for i in range(Gcp):
            if use_deviation:
                c = []
                for k in range(Gr):
                    dev_k = sum(d_scalar(resp[j, i, k], y) for y in ref[j]) / len(ref[j])
                    c.append(dev_k * sig((rm[j, i, k] - T) / tau))
                C = sum(c) / Gr
            else:
                C = sum(1.0 for k in range(Gr) if rm[j, i, k] > T) / Gr
            pairs = list(itertools.combinations(range(Gr), 2))
            D_intra = sum(d_scalar(resp[j, i, k], resp[j, i, kk]) for k, kk in pairs) / len(pairs)
            s = 0.0
            for k in range(Gr):
                for ii in range(Gcp):
                    if ii == i:
                        continue
                    for kk in range(Gr):
                        s += d_scalar(resp[j, i, k], resp[j, ii, kk])
            D_inter = s / ((Gcp - 1) * Gr ** 2)
            D_cp_intra = sum(d_scalar(prim[j, i], prim[j, ii]) for ii in range(Gcp) if ii != i) / (Gcp - 1)
            s = 0.0
            for jj in range(B):
                if jj == j:
                    continue
                for ii in range(Gcp):
                    s += d_scalar(prim[j, i], prim[jj, ii])
            D_cp_inter = s / ((B - 1) * Gcp)
            vals = dict(C=C, D_intra=D_intra, D_inter=D_inter, J_CP=judge[j, i],
                        D_CP_intra=D_cp_intra, D_CP_inter=D_cp_inter)
            for k, v in vals.items():
                out[k][j, i] = v
            out["reward"][j, i] = np.prod([vals[k] for k in FACTORS])
    return out


def slow_dgrpo(resp, rm, ref, use_deviation, T=-5.0, tau=1.0, w_Q=1.0, w_D=1.0, w_Dev=1.0):
    B, G, _ = resp.shape
    r = np.zeros((B, G))
    for j in range(B):
        for i in range(G):
            Q = sig((rm[j, i] - T) / tau)
            D = sum(d_scalar(resp[j, i], resp[j, ii]) for ii in range(G) if ii != i) / (G - 1)
            val = Q ** w_Q * D ** w_D
            if use_deviation:
                dev = sum(d_scalar(resp[j, i], y) for y in ref[j]) / len(ref[j])
                val *= dev ** w_Dev
            r[j, i] = val
    return r


# --------------------------------------------------------------------------------------
# cos_dist, sigmoid_gate, deviation
# --------------------------------------------------------------------------------------

def test_cos_dist_hand_values():
    a = e(0)
    b60 = np.zeros(8)
    b60[:2] = [0.5, math.sqrt(3) / 2]        # 60 degrees from e0: cos 0.5
    b120 = np.zeros(8)
    b120[:2] = [-0.5, math.sqrt(3) / 2]      # 120 degrees: cos -0.5, 1 - cos = 1.5 -> clipped to 1
    M = cos_dist(np.stack([a, a]), np.stack([a, e(1), -a, b60, b120]))
    assert M.shape == (2, 5)
    assert close(M[0], [0.0, 1.0, 1.0, 0.5, 1.0])
    assert close(M[0], M[1])


def test_cos_dist_scale_invariant_and_nonnegative():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 7))
    B = rng.normal(size=(4, 7))
    assert close(cos_dist(A, B), cos_dist(3.7 * A, 0.01 * B), tol=1e-10)
    S = cos_dist(A, A)
    assert np.all(S >= 0.0) and np.all(S <= 1.0)
    assert close(np.diag(S), 0.0, tol=1e-12)   # identical vectors: exactly 0 after the lower clip
    assert close(S, S.T)


def test_cos_dist_batched_and_vector_input():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(3, 4, 5, 6))
    R = rng.normal(size=(3, 1, 2, 6))         # broadcasts over the second axis
    M = cos_dist(A, R)
    assert M.shape == (3, 4, 5, 2)
    assert close(M[2, 1], cos_dist(A[2, 1], R[2, 0]))
    assert cos_dist(e(0), e(1)).shape == (1, 1)


def test_sigmoid_gate():
    assert close(sigmoid_gate(T), 0.5)
    assert close(sigmoid_gate(T + math.log(3.0)), 0.75)            # sigma(ln 3) = 3/4
    assert close(sigmoid_gate(T + 2 * math.log(3.0), tau=2.0), 0.75)
    assert close(sigmoid_gate(0.0, T=0.0, tau=0.5), 0.5)
    with np.errstate(over="raise", invalid="raise", divide="raise"):  # no overflow for huge |q|
        g = sigmoid_gate(np.array([-1e6, -40.0, 1e6]))
    assert g.shape == (3,)
    assert g[0] == 0.0 and g[2] == 1.0 and 0.0 < g[1] < 1e-14
    assert sigmoid_gate(HIGH) == 1.0
    assert raises(lambda: sigmoid_gate(0.0, tau=0.0))


def test_deviation():
    ref = np.stack([e(0), e(7)])
    dev = deviation(np.stack([e(0), e(1), (e(0) + e(7))]), ref)
    # e0: (0 + 1)/2; e1: (1 + 1)/2; (e0 + e7)/sqrt2 is at 45 degrees to both: 1 - 1/sqrt2
    assert close(dev, [0.5, 1.0, 1.0 - 1.0 / math.sqrt(2)])


# --------------------------------------------------------------------------------------
# group_advantages
# --------------------------------------------------------------------------------------

def test_group_advantages_hand_case():
    A = group_advantages(np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]]))
    # row 0: mean 2, population variance 2/3
    assert close(A[0], np.array([-1.0, 0.0, 1.0]) / math.sqrt(2.0 / 3.0 + 1e-4))
    # constant row: all zero, no division by zero thanks to delta
    assert close(A[1], 0.0)
    assert A.shape == (2, 3)


def test_group_advantages_population_variance():
    rng = np.random.default_rng(2)
    r = rng.uniform(size=(4, 8))
    A = group_advantages(r, delta=0.0)
    assert close(A.mean(axis=1), 0.0, tol=1e-12)
    assert close(A.std(axis=1, ddof=0), 1.0, tol=1e-12)     # ddof=0 -> exactly 1 when delta = 0
    A2 = group_advantages(r)                                  # delta = 1e-4 shrinks the scale a bit
    assert np.all(A2.std(axis=1) < 1.0)


# --------------------------------------------------------------------------------------
# cp_primer_rewards
# --------------------------------------------------------------------------------------

def hand_case():
    """B=2 prompts, G_cp=2 primers, G_resp=2 responses, 8-dim basis-vector embeddings."""
    resp = np.stack([
        np.stack([np.stack([e(0), e(1)]), np.stack([e(2), e(3)])]),   # prompt 0
        np.stack([np.stack([e(4), e(4)]), np.stack([e(4), e(5)])]),   # prompt 1
    ])
    rm = np.array([[[T, HIGH], [HIGH, HIGH]],
                   [[HIGH, HIGH], [T, T]]])                            # gate: T -> 0.5, HIGH -> 1
    prim = np.stack([np.stack([e(0), e(1)]), np.stack([e(0), e(2)])])
    judge = np.array([[1.0, 0.8], [0.5, 0.6]])
    ref = np.stack([np.stack([e(0), e(7)]), np.stack([e(4), e(6)])])
    return resp, rm, prim, judge, ref


def test_cp_hand_case_with_deviation():
    resp, rm, prim, judge, ref = hand_case()
    out = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, use_deviation=True)
    # Dev: p0 = [[0.5, 1], [1, 1]], p1 = [[0.5, 0.5], [0.5, 1]]
    # C = mean_k Dev_k * gate_k
    assert close(out["C"], [[(0.5 * 0.5 + 1.0) / 2, 1.0], [0.5, (0.5 * 0.5 + 1.0 * 0.5) / 2]])
    assert close(out["D_intra"], [[1.0, 1.0], [0.0, 1.0]])   # p1 primer 0 has two identical responses
    # p1: {e4, e4} vs {e4, e5}: 2 of the 4 cross pairs are at distance 1 -> 0.5
    assert close(out["D_inter"], [[1.0, 1.0], [0.5, 0.5]])
    assert close(out["J_CP"], judge)
    assert close(out["D_CP_intra"], [[1.0, 1.0], [1.0, 1.0]])
    # p0 primer e0 vs p1 primers {e0, e2} -> 0.5; e1 vs {e0, e2} -> 1, and symmetrically
    assert close(out["D_CP_inter"], [[0.5, 1.0], [0.5, 1.0]])
    expected = [[0.625 * 1 * 1 * 1.0 * 1 * 0.5, 1.0 * 1 * 1 * 0.8 * 1 * 1.0],
                [0.0, 0.375 * 1 * 0.5 * 0.6 * 1 * 1.0]]
    assert close(out["reward"], expected)
    assert close(out["reward"], [[0.3125, 0.8], [0.0, 0.1125]])


def test_cp_hand_case_no_deviation():
    resp, rm, prim, judge, ref = hand_case()
    out = cp_primer_rewards(resp, rm, prim, judge, ref_emb=None, use_deviation=False)
    # Q_frac uses a strict q > T, so a score exactly at T does not count
    assert close(out["C"], [[0.5, 1.0], [1.0, 0.0]])
    assert close(out["reward"], [[0.5 * 0.5, 0.8], [0.0, 0.0]])


def test_cp_matches_slow_reference():
    rng = np.random.default_rng(3)
    for use_dev in (True, False):
        B, Gcp, Gr, G_ref, D = 3, 4, 3, 5, 6         # G_ref != G_resp on purpose
        resp = rng.normal(size=(B, Gcp, Gr, D))
        rm = rng.normal(loc=-5.0, scale=3.0, size=(B, Gcp, Gr))
        prim = rng.normal(size=(B, Gcp, D))
        judge = rng.uniform(size=(B, Gcp))
        ref = rng.normal(size=(B, G_ref, D))
        fast = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, use_deviation=use_dev,
                                 T=-5.0, tau=1.3)
        slow = slow_cp(resp, rm, prim, judge, ref, use_dev, T=-5.0, tau=1.3)
        for k in ["reward"] + FACTORS:
            assert close(fast[k], slow[k], tol=1e-10), (use_dev, k)


def test_cp_shapes_ranges_and_product():
    rng = np.random.default_rng(4)
    B, Gcp, Gr, D = 4, 8, 8, 16
    resp = rng.normal(size=(B, Gcp, Gr, D))
    rm = rng.normal(loc=-5.0, scale=4.0, size=(B, Gcp, Gr))
    prim = rng.normal(size=(B, Gcp, D))
    judge = rng.uniform(size=(B, Gcp))
    ref = rng.normal(size=(B, 8, D))
    for use_dev in (True, False):
        out = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, use_deviation=use_dev)
        assert set(out) == {"reward"} | set(FACTORS)
        for k, v in out.items():
            assert v.shape == (B, Gcp), k
            assert np.all(v >= 0.0) and np.all(v <= 1.0), k
        prod = np.ones((B, Gcp))
        for k in FACTORS:
            prod = prod * out[k]
        assert close(out["reward"], prod)


def test_cp_identical_responses_give_zero_intra():
    rng = np.random.default_rng(5)
    B, Gcp, Gr, D = 2, 3, 4, 10
    base = rng.normal(size=(B, Gcp, 1, D))
    resp = np.repeat(base, Gr, axis=2)                # every primer's responses are all the same
    rm = np.full((B, Gcp, Gr), HIGH)
    prim = rng.normal(size=(B, Gcp, D))
    judge = np.ones((B, Gcp))
    ref = rng.normal(size=(B, Gr, D))
    out = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref)
    assert close(out["D_intra"], 0.0)
    assert close(out["reward"], 0.0)
    assert np.all(out["D_inter"] > 0.0)               # different primers still differ


def test_cp_generic_primer_gives_zero_cp_inter():
    rng = np.random.default_rng(6)
    B, Gcp, Gr, D = 3, 4, 2, 12
    resp = rng.normal(size=(B, Gcp, Gr, D))
    rm = np.full((B, Gcp, Gr), HIGH)
    judge = np.ones((B, Gcp))
    ref = rng.normal(size=(B, 2, D))
    v = rng.normal(size=D)
    scales = rng.uniform(0.5, 2.0, size=(B, Gcp, 1))
    generic = scales * v[None, None, :]               # one generic primer for every prompt
    out = cp_primer_rewards(resp, rm, generic, judge, ref_emb=ref)
    assert close(out["D_CP_inter"], 0.0, tol=1e-12)
    assert close(out["D_CP_intra"], 0.0, tol=1e-12)
    assert close(out["reward"], 0.0, tol=1e-12)

    # Same set of G_cp orthogonal primers reused for every prompt: D_CP_intra is 1 but D_CP_inter
    # only reaches (G_cp - 1) / G_cp. Prompt-specific orthogonal primers reach 1.
    reused = np.stack([np.stack([e(i, D) for i in range(Gcp)])] * B)
    out_r = cp_primer_rewards(resp, rm, reused, judge, ref_emb=ref)
    assert close(out_r["D_CP_intra"], 1.0)
    assert close(out_r["D_CP_inter"], (Gcp - 1) / Gcp)
    specific = np.stack([np.stack([e(j * Gcp + i, D) for i in range(Gcp)]) for j in range(B)])
    out_s = cp_primer_rewards(resp, rm, specific, judge, ref_emb=ref)
    assert close(out_s["D_CP_inter"], 1.0)


def test_cp_judge_zero_kills_reward():
    resp, rm, prim, judge, ref = hand_case()
    judge = judge.copy()
    judge[0, 1] = 0.0                                  # e.g. third-person primer or failed parse
    out = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref)
    assert out["reward"][0, 1] == 0.0
    assert out["C"][0, 1] > 0 and out["D_intra"][0, 1] > 0   # everything else was fine
    assert close(out["reward"][0, 0], 0.3125)                # other primers unaffected


def test_cp_low_quality_or_zero_deviation_kills_c():
    resp, rm, prim, judge, ref = hand_case()
    out = cp_primer_rewards(resp, np.full_like(rm, -1e6), prim, judge, ref_emb=ref)
    assert close(out["C"], 0.0) and close(out["reward"], 0.0)
    # responses identical to every reference response -> Dev = 0 -> C = 0
    B, Gcp, Gr, D = resp.shape
    same = np.broadcast_to(e(0), (B, Gcp, Gr, D))
    out = cp_primer_rewards(same, rm, prim, judge, ref_emb=np.broadcast_to(e(0), (B, 3, D)))
    assert close(out["C"], 0.0)


def test_cp_input_errors():
    resp, rm, prim, judge, ref = hand_case()
    assert raises(lambda: cp_primer_rewards(resp, rm, prim, judge, ref_emb=None, use_deviation=True))
    assert raises(lambda: cp_primer_rewards(resp[:1], rm[:1], prim[:1], judge[:1], ref_emb=ref[:1]))
    assert raises(lambda: cp_primer_rewards(resp[:, :1], rm[:, :1], prim[:, :1], judge[:, :1], ref))
    assert raises(lambda: cp_primer_rewards(resp[:, :, :1], rm[:, :, :1], prim, judge, ref))
    assert raises(lambda: cp_primer_rewards(resp, rm, prim, judge * 100, ref_emb=ref))
    bad = rm.copy()
    bad[0, 0, 0] = np.nan
    assert raises(lambda: cp_primer_rewards(resp, bad, prim, judge, ref_emb=ref))
    assert raises(lambda: cp_primer_rewards(resp, rm[:, :, :1], prim, judge, ref_emb=ref))


# --------------------------------------------------------------------------------------
# dgrpo_rewards
# --------------------------------------------------------------------------------------

def test_dgrpo_hand_case():
    resp = np.stack([e(0), e(0), e(1)])[None]          # [1, 3, 8]
    rm = np.array([[T, HIGH, HIGH]])                   # Q = [0.5, 1, 1]
    out = dgrpo_rewards(resp, rm)
    assert close(out["D"], [[0.5, 0.5, 1.0]])
    assert close(out["Q"], [[0.5, 1.0, 1.0]])
    assert close(out["reward"], [[0.25, 0.5, 1.0]])
    assert "Dev" not in out

    out = dgrpo_rewards(resp, rm, ref_emb=np.stack([e(1), e(1)])[None], use_deviation=True)
    assert close(out["Dev"], [[1.0, 1.0, 0.0]])
    assert close(out["reward"], [[0.25, 0.5, 0.0]])

    out = dgrpo_rewards(resp, rm, w_Q=2.0)              # Eq. weighted_dgrpo_reward
    assert close(out["reward"], [[0.125, 0.5, 1.0]])
    out = dgrpo_rewards(resp, rm, ref_emb=np.stack([e(0), e(2)])[None], use_deviation=True, w_Dev=2.0)
    assert close(out["Dev"], [[0.5, 0.5, 1.0]])
    assert close(out["reward"], [[0.25 * 0.25, 0.5 * 0.25, 1.0]])


def test_dgrpo_matches_slow_reference_and_ranges():
    rng = np.random.default_rng(7)
    B, G, D = 3, 8, 5
    resp = rng.normal(size=(B, G, D))
    rm = rng.normal(loc=-5.0, scale=3.0, size=(B, G))
    ref = rng.normal(size=(B, 6, D))
    for use_dev in (False, True):
        for wq in (1.0, 1.5):
            out = dgrpo_rewards(resp, rm, ref_emb=ref, use_deviation=use_dev, tau=0.7, w_Q=wq)
            slow = slow_dgrpo(resp, rm, ref, use_dev, tau=0.7, w_Q=wq)
            assert close(out["reward"], slow, tol=1e-10)
            for v in out.values():
                assert v.shape == (B, G)
                assert np.all(v >= 0.0) and np.all(v <= 1.0)


def test_dgrpo_errors():
    resp = np.random.default_rng(8).normal(size=(2, 4, 3))
    rm = np.zeros((2, 4))
    assert raises(lambda: dgrpo_rewards(resp, rm, use_deviation=True))
    assert raises(lambda: dgrpo_rewards(resp[:, :1], rm[:, :1]))
    assert raises(lambda: dgrpo_rewards(resp, rm[:, :3]))


# --------------------------------------------------------------------------------------
# darling_rewards
# --------------------------------------------------------------------------------------

def test_partition_diversity():
    D = partition_diversity(np.array([[0, 0, 0, 1, 1, 2, 3, 3]]))
    assert close(D, [[5 / 7, 5 / 7, 5 / 7, 6 / 7, 6 / 7, 1.0, 6 / 7, 6 / 7]])
    assert close(partition_diversity(np.array([[4, 4, 4]])), 0.0)       # one big partition
    assert close(partition_diversity(np.array([[9, 2, 5]])), 1.0)       # all singletons


def test_darling_hand_case():
    labels = np.array([[7, 7, 3]])                      # ids are arbitrary, only equality matters
    rm = np.array([[2.0, -1.0, 3.0]])                   # raw scores, can be negative
    out = darling_rewards(labels, rm)
    assert close(out["D"], [[0.5, 0.5, 1.0]])
    assert close(out["reward"], [[1.0, -0.5, 3.0]])
    assert close(out["Q"], rm)
    out = darling_rewards(labels, rm, dev=np.array([[0.5, 1.0, 0.2]]))
    assert close(out["reward"], [[0.5, -0.5, 0.6]])
    assert out["reward"].shape == (1, 3)


def test_darling_errors():
    assert raises(lambda: darling_rewards(np.array([[0.0, 1.0]]), np.zeros((1, 2))))   # float labels
    assert raises(lambda: darling_rewards(np.array([[0, 1]]), np.zeros((1, 3))))
    assert raises(lambda: darling_rewards(np.array([[0]]), np.zeros((1, 1))))
    assert raises(lambda: darling_rewards(np.array([[0, 1]]), np.zeros((1, 2)), dev=np.zeros((1, 3))))


def test_cp_inter_mask_leaves_withheld_prompts_out():
    """Review fix (minors fallback): a withheld prompt's primers (written for a placeholder) must not shape the
    other prompts' D_CP_inter. With prompt 2 masked out, prompts 0 and 1 get exactly what a batch of {0, 1}
    gives; all-True equals no mask; a prompt with no other prompt left gets D_CP_inter = 0."""
    rng = np.random.default_rng(7)
    B, Gcp, Gr, D = 3, 2, 2, 5
    resp = rng.normal(size=(B, Gcp, Gr, D))
    rm = rng.normal(loc=-3.0, scale=2.0, size=(B, Gcp, Gr))
    prim = rng.normal(size=(B, Gcp, D))
    judge = rng.uniform(size=(B, Gcp))
    ref = rng.normal(size=(B, 4, D))
    full = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref)
    same = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, inter_mask=np.array([True, True, True]))
    for k in ["reward"] + FACTORS:
        assert close(full[k], same[k], tol=1e-12), k
    masked = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, inter_mask=np.array([True, True, False]))
    pair = cp_primer_rewards(resp[:2], rm[:2], prim[:2], judge[:2], ref_emb=ref[:2])
    assert close(masked["D_CP_inter"][:2], pair["D_CP_inter"], tol=1e-12)
    assert close(masked["reward"][:2], pair["reward"], tol=1e-12)
    assert not close(full["D_CP_inter"][:2], pair["D_CP_inter"], tol=1e-6)  # the mask matters here
    alone = cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, inter_mask=np.array([True, False, False]))
    assert close(alone["D_CP_inter"][0], [0.0, 0.0]) and close(alone["reward"][0], [0.0, 0.0])
    assert raises(lambda: cp_primer_rewards(resp, rm, prim, judge, ref_emb=ref, inter_mask=np.array([True])))


# --------------------------------------------------------------------------------------

if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
