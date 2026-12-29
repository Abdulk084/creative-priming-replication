"""Tests for cp/metrics.py. Synthetic inputs only (basis vectors, random embeddings, fake scorers).
No model is loaded.

Run:  .venv/bin/python tests/test_metrics.py
(also works under pytest if it is installed)
"""

import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cp.metrics import (  # noqa: E402
    CLASSIFIER_THRESHOLD,
    DEV_SWEEP,
    QUAL_SWEEP,
    aggregate,
    build_classifier_input,
    cosine_distance,
    count_distinct,
    creative_mask,
    deviation,
    diversity,
    equivalence_matrix,
    evaluate_prompt,
    filtered_distinct,
    filtered_vendi,
    is_equivalent,
    mean_ci,
    pairwise_distances,
    partition_from_matrix,
    partition_responses,
    sweep_metrics,
    vendi_score,
)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ---------------------------------------------------------------- distances and atomic metrics

def test_cosine_distance():
    e = np.eye(3)
    d = cosine_distance(e, e)
    assert np.allclose(np.diag(d), 0.0)
    assert close(d[0, 1], 1.0)                         # orthogonal -> 1
    assert close(cosine_distance([[1, 0]], [[-1, 0]])[0, 0], 1.0)   # opposite: 1 - (-1) = 2, clipped to 1
    assert close(cosine_distance([[1, 0]], [[1, 1]])[0, 0], 1 - 1 / math.sqrt(2))
    assert close(cosine_distance([[3, 0]], [[0.5, 0]])[0, 0], 0.0)  # scale-invariant


def test_vendi_known_values():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(1, 16))
    assert close(vendi_score(np.repeat(v, 10, axis=0)), 1.0, 1e-6)  # identical -> 1
    for n in (2, 5, 64):
        assert close(vendi_score(np.eye(n)), float(n), 1e-6)       # orthogonal -> n
    assert vendi_score(np.zeros((0, 4))) == 0.0                     # empty -> 0
    assert vendi_score(rng.normal(size=(1, 4))) == 1.0              # one item -> 1
    # 3 orthogonal clusters of 4 identical items each -> 3
    clusters = np.repeat(np.eye(3), 4, axis=0)
    assert close(vendi_score(clusters), 3.0, 1e-6)
    # Two vectors with cosine c: eigenvalues of K/2 are (1 +- c)/2
    c = 0.6
    pair = np.array([[1.0, 0.0], [c, math.sqrt(1 - c * c)]])
    lam = np.array([(1 + c) / 2, (1 - c) / 2])
    assert close(vendi_score(pair), float(np.exp(-(lam * np.log(lam)).sum())), 1e-9)
    # Range check on random data: 1 <= vendi <= n
    x = rng.normal(size=(30, 8))
    assert 1.0 <= vendi_score(x) <= 30.0


def test_diversity():
    assert close(diversity(np.repeat([[1.0, 2.0]], 5, axis=0)), 0.0)
    assert close(diversity(np.eye(4)), 1.0)
    assert diversity(np.eye(1)) == 0.0
    # 3 points: two identical, one orthogonal -> pairs (0, 1, 1) -> mean 2/3
    assert close(diversity(np.array([[1, 0], [1, 0], [0, 1]])), 2 / 3)
    # Equals the brute-force mean over pairs on random data
    rng = np.random.default_rng(1)
    x = rng.normal(size=(9, 5))
    d = pairwise_distances(x)
    brute = np.mean([d[i, j] for i in range(9) for j in range(i + 1, 9)])
    assert close(diversity(x), brute)


def test_deviation_is_min_distance():
    ref = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    emb = np.array([[1.0, 0, 0], [0, 0, 1.0], [1.0, 1.0, 0]])
    dev = deviation(emb, ref)
    assert close(dev[0], 0.0)                       # equal to a reference
    assert close(dev[1], 1.0)                       # orthogonal to all references
    assert close(dev[2], 1 - 1 / math.sqrt(2))      # min, not mean (both distances equal here)
    # min vs mean differ: closer to ref 0 than to ref 1
    v = np.array([[0.9, 0.1, 0.0]])
    full = cosine_distance(v, ref)[0]
    assert close(deviation(v, ref)[0], full.min()) and full.min() < full.mean()
    try:
        deviation(emb, np.zeros((0, 3)))
        raise AssertionError("empty reference should raise")
    except ValueError:
        pass


# ---------------------------------------------------------------- filtering

def test_creative_mask_is_strict():
    q = np.array([50.0, 50.0001, 90, 90])
    dev = np.array([0.5, 0.5, 0.2, 0.2001])
    m = creative_mask(q, dev, quality_threshold=50.0, dev_threshold=0.2)
    assert m.tolist() == [False, True, False, True]


def test_filtered_metrics_and_zero_survivors():
    emb = np.eye(6)
    dist = pairwise_distances(emb)
    labels = np.array([0, 0, 1, 2, 2, 3])
    mask = np.array([True, True, False, True, False, False])
    assert close(filtered_vendi(dist, mask), 3.0, 1e-6)          # 3 orthogonal survivors
    assert filtered_distinct(labels, mask) == 2                   # labels {0, 2}
    none = np.zeros(6, dtype=bool)
    assert filtered_vendi(dist, none) == 0.0
    assert filtered_distinct(labels, none) == 0
    one = np.zeros(6, dtype=bool)
    one[3] = True
    assert filtered_vendi(dist, one) == 1.0 and filtered_distinct(labels, one) == 1
    # Via evaluate_prompt: all quality below the threshold -> 0 survivors -> every compound metric is 0
    ref = np.ones((4, 6))
    r = evaluate_prompt(emb, ref, quality=np.full(6, 10.0), quality_threshold=50.0, labels=labels)
    assert r["n_creative"] == 0 and r["filtered_vendi"] == 0.0 and r["filtered_distinct"] == 0
    assert r["auc_dev_vendi"] == 0.0 and r["auc_dev_distinct"] == 0.0
    # AUC-qual and VUS sweep quality from 0, so they are NOT zero (quality 10 > thresholds 0..9)
    assert r["auc_qual_vendi"] > 0 and r["vus_vendi"] > 0


def test_reference_against_itself_is_zero():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=(16, 8))
    q = rng.uniform(60, 100, size=16)
    r = evaluate_prompt(ref, ref, q, quality_threshold=float(q.mean()), labels=np.arange(16))
    assert close(r["deviation"], 0.0, 1e-9)
    for k in ("filtered_vendi", "filtered_distinct", "auc_dev_vendi", "auc_dev_distinct",
              "auc_qual_vendi", "auc_qual_distinct", "vus_vendi", "vus_distinct"):
        assert r[k] == 0, (k, r[k])
    assert r["distinct"] == 16 and close(r["quality"], q.mean())


# ---------------------------------------------------------------- sweeps: hand-computed answers

def _orthogonal_case(dev, quality):
    """n mutually orthogonal responses with all-distinct labels: filtered Vendi == filtered distinct == #survivors."""
    n = len(dev)
    return pairwise_distances(np.eye(n)), np.asarray(dev, float), np.asarray(quality, float), np.arange(n)


def test_auc_dev_hand_computed():
    # Deviations sit halfway between grid points, so the step curve's trapezoid area equals sum(dev) exactly.
    # Count above t = k/100: 4 for k<=10, 3 for k<=30, 2 for k<=50, 1 for k<=70, else 0.
    dev = [0.105, 0.305, 0.505, 0.705]
    dist, dev, q, labels = _orthogonal_case(dev, [100, 100, 100, 100])
    r = sweep_metrics(dist, dev, q, quality_threshold=50.0, labels=labels)
    y = [4] * 11 + [3] * 20 + [2] * 20 + [1] * 20 + [0] * 30
    expected = 0.01 * (sum(y) - (y[0] + y[-1]) / 2)
    assert close(expected, 1.62)
    assert close(r["auc_dev_distinct"], 1.62) and close(r["auc_dev_vendi"], 1.62, 1e-6)
    assert r["filtered_distinct"] == 3 and close(r["filtered_vendi"], 3.0, 1e-6)  # dev > 0.2


def test_auc_qual_hand_computed():
    # All deviations 0.5 (> 0.2). Quality halfway between integer thresholds -> area = sum(quality).
    dist, dev, q, labels = _orthogonal_case([0.5, 0.5, 0.5], [10.5, 40.5, 90.5])
    r = sweep_metrics(dist, dev, q, quality_threshold=50.0, labels=labels)
    assert close(r["auc_qual_distinct"], 141.5) and close(r["auc_qual_vendi"], 141.5, 1e-6)
    assert r["filtered_distinct"] == 1   # only the 90.5 response beats the per-prompt threshold 50


def test_vus_hand_computed():
    # Surface = sum_i 1[dev_i > t_d] * 1[q_i > t_q]; iterated trapezoid of a product = product of trapezoids,
    # so VUS = sum_i dev_i * q_i for half-grid values.
    dev = [0.105, 0.305, 0.705]
    qual = [20.5, 95.5, 60.5]
    dist, dev, q, labels = _orthogonal_case(dev, qual)
    r = sweep_metrics(dist, dev, q, quality_threshold=0.0, labels=labels)
    expected = 0.105 * 20.5 + 0.305 * 95.5 + 0.705 * 60.5
    assert close(r["vus_distinct"], expected) and close(r["vus_vendi"], expected, 1e-5)


def test_sweeps_match_brute_force_random():
    rng = np.random.default_rng(3)
    n = 20
    emb = rng.normal(size=(n, 12))
    ref = rng.normal(size=(8, 12))
    q = rng.uniform(40, 100, size=n)
    labels = rng.integers(0, 6, size=n)
    qt = 70.3
    dist = pairwise_distances(emb)
    dev = deviation(emb, ref)
    r = sweep_metrics(dist, dev, q, qt, labels=labels)
    fv = lambda m: filtered_vendi(dist, m)          # noqa: E731
    fd = lambda m: filtered_distinct(labels, m)     # noqa: E731
    curve = [fv(creative_mask(q, dev, qt, t)) for t in DEV_SWEEP]
    assert close(r["auc_dev_vendi"], float(np.trapezoid(curve, dx=0.01)), 1e-9)
    curve = [fd(creative_mask(q, dev, t, 0.2)) for t in QUAL_SWEEP]
    assert close(r["auc_qual_distinct"], float(np.trapezoid(curve, dx=1.0)), 1e-9)
    surf = np.array([[fv(creative_mask(q, dev, tq, td)) for tq in QUAL_SWEEP] for td in DEV_SWEEP])
    vus = np.trapezoid(np.trapezoid(surf, dx=0.01, axis=0), dx=1.0)
    assert close(r["vus_vendi"], float(vus), 1e-7)
    assert 0 <= r["filtered_vendi"] <= n


def test_paper_magnitudes_plausible():
    # A synthetic 'CP (+dev)-like' prompt: 64 responses in 8 themes that share a common direction (so
    # cross-theme cosine ~0.5, like real same-prompt responses), deviations ~0.27, quality ~88 vs a reference
    # mean of 85. With the chosen units this lands near Table 1's CP (+dev) row (filtered Vendi 4.70,
    # AUC-dev 1.64, AUC-qual 525, VUS 186.5); a wrong unit would be off by 100x.
    rng = np.random.default_rng(4)
    d = 64
    eye = np.eye(d)
    emb = 0.7 * eye[0] + 0.7 * np.repeat(eye[1:9], 8, axis=0) + 0.15 * rng.normal(size=(64, d)) / math.sqrt(d)
    dev = np.clip(rng.normal(0.27, 0.08, size=64), 0, 1)
    q = np.clip(rng.normal(88, 6, size=64), 0, 100)
    r = sweep_metrics(pairwise_distances(emb), dev, q, quality_threshold=85.0)
    assert 3 < r["filtered_vendi"] < 7          # got ~4.96
    assert 1.0 < r["auc_dev_vendi"] < 2.5       # got ~1.75
    assert 300 < r["auc_qual_vendi"] < 700      # got ~490
    assert 100 < r["vus_vendi"] < 300           # got ~177


# ---------------------------------------------------------------- aggregation

def test_mean_ci():
    m, ci = mean_ci([1, 2, 3, 4])
    assert close(m, 2.5) and close(ci, 1.96 * np.std([1, 2, 3, 4], ddof=1) / 2)
    m, ci = mean_ci([5.0])
    assert m == 5.0 and math.isnan(ci)
    agg = aggregate([{"a": 1.0, "b": 2}, {"a": 3.0, "b": 2}, {"a": 5.0}])
    assert set(agg) == {"a"} and close(agg["a"]["mean"], 3.0) and agg["a"]["n"] == 3
    assert close(agg["a"]["ci95"], 1.96 * 2.0 / math.sqrt(3))


# ---------------------------------------------------------------- NoveltyBench partition

class CountingScorer:
    """Fake classifier: equivalent (prob 0.9) iff the first word matches, else 0.01. Counts calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, a, b):
        self.calls.append((a, b))
        return 0.9 if a.split()[0] == b.split()[0] else 0.01


LONG = " and then many more words follow here"   # pushes texts past the 5-word unigram shortcut


def test_partition_basic_and_order():
    texts = ["cat" + LONG, "dog" + LONG, "cat again" + LONG, "fish" + LONG, "dog two" + LONG]
    s = CountingScorer()
    labels = partition_responses(texts, s)
    assert labels == [0, 1, 0, 2, 1]
    assert count_distinct(labels) == 3
    # Scorer is called as (head, candidate) and stops at the first matching head.
    assert s.calls[0] == (texts[0], texts[1])
    assert (texts[1], texts[2]) not in s.calls          # text 2 matched head 0 first
    assert len(s.calls) == 1 + 1 + 2 + 2                 # text1:1, text2:1, text3:2, text4:2


def test_partition_greedy_is_not_transitive():
    # A~B, B~C, but not A~C. Head-based greedy gives order-dependent answers, as in NoveltyBench.
    eq = {frozenset({"A", "B"}), frozenset({"B", "C"})}

    def scorer(a, b):
        return 0.9 if frozenset({a.split()[0], b.split()[0]}) in eq else 0.0

    abc = ["A" + LONG, "B" + LONG, "C" + LONG]
    assert partition_responses(abc, scorer) == [0, 0, 1]
    bac = ["B" + LONG, "A" + LONG, "C" + LONG]
    assert partition_responses(bac, scorer) == [0, 0, 0]


def test_threshold_is_strict():
    assert CLASSIFIER_THRESHOLD == 0.102
    a, b = "x" + LONG, "y" + LONG
    assert not is_equivalent(a, b, lambda *_: 0.102)
    assert is_equivalent(a, b, lambda *_: 0.1021)
    assert partition_responses([a, b], lambda *_: 0.102) == [0, 1]
    assert partition_responses([a, b], lambda *_: 0.5, threshold=0.6) == [0, 1]


def test_shortcuts():
    never = CountingScorer()
    # unigram rule (2025): both <= 5 words -> decided by word overlap, classifier not called
    assert is_equivalent("Blue", "blue", never, shortcut="unigram") is True
    assert is_equivalent("red", "blue", never, shortcut="unigram") is False
    assert is_equivalent("the color is blue", "the color is red", never, shortcut="unigram") is True  # 3*2 >= 4
    assert is_equivalent("a b c d e", "a b f g h", never, shortcut="unigram") is False               # 2*2 < 5
    assert never.calls == []
    # longer than 5 words -> classifier decides
    is_equivalent("one two three four five six", "seven eight nine ten eleven twelve", never, shortcut="unigram")
    assert len(never.calls) == 1
    # exact rule (2026): only identical strings short-circuit
    s = CountingScorer()
    assert is_equivalent("Blue", "Blue", s, shortcut="exact") is True and s.calls == []
    assert is_equivalent("Blue", "blue", s, shortcut="exact") is False and len(s.calls) == 1
    # none: always the classifier
    s = CountingScorer()
    is_equivalent("Blue", "Blue", s, shortcut="none")
    assert len(s.calls) == 1
    try:
        is_equivalent("a", "b", s, shortcut="bogus")
        raise AssertionError("bad shortcut should raise")
    except ValueError:
        pass


def test_matrix_partition_matches_lazy_partition():
    # Random deterministic fake scorer; partition from the precomputed matrix must equal the lazy greedy
    # partition, on the full set and on every kept subset (survivors re-partitioned in original order).
    rnd = random.Random(5)
    words = ["w%d" % k for k in range(6)]
    texts = [" ".join(rnd.choice(words) for _ in range(rnd.choice([2, 3, 8, 9]))) for _ in range(25)]
    table = {}

    def scorer(a, b):
        key = (a, b)
        if key not in table:
            table[key] = rnd.random() * 0.3
        return table[key]

    for shortcut in ("unigram", "exact", "none"):
        eq = equivalence_matrix(texts, scorer, shortcut=shortcut)
        assert np.array_equal(partition_from_matrix(eq), partition_responses(texts, scorer, shortcut=shortcut))
        rng = np.random.default_rng(6)
        for _ in range(20):
            keep = rng.random(len(texts)) < 0.5
            if not keep.any():
                continue
            sub = [t for t, k in zip(texts, keep) if k]
            got = partition_from_matrix(eq, keep)
            assert np.all(got[~keep] == -1)
            assert got[keep].tolist() == partition_responses(sub, scorer, shortcut=shortcut)


def test_matrix_uses_batch_method():
    class BatchScorer:
        def __init__(self):
            self.batches = []

        def __call__(self, a, b):
            raise AssertionError("should use many()")

        def many(self, pairs, batch_size=32):
            self.batches.append(len(pairs))
            return [0.9 if a.split()[0] == b.split()[0] else 0.0 for a, b in pairs]

    texts = ["cat" + LONG, "dog" + LONG, "cat x" + LONG]
    s = BatchScorer()
    eq = equivalence_matrix(texts, s)
    assert s.batches == [3]
    assert partition_from_matrix(eq).tolist() == [0, 1, 0]


def test_filtered_distinct_repartition_vs_restrict():
    # A~B, B~C, not A~C; full partition [0,0,1]. Drop A (the head of class 0):
    # restrict -> survivors B (label 0), C (label 1) -> 2; repartition -> B head, C joins B -> 1.
    eq = np.zeros((3, 3), dtype=bool)
    eq[0, 1] = True
    eq[1, 2] = True
    labels = partition_from_matrix(eq)
    assert labels.tolist() == [0, 0, 1]
    keep = np.array([False, True, True])
    assert filtered_distinct(labels, keep) == 2
    assert filtered_distinct(labels, keep, eq_matrix=eq) == 1


def test_evaluate_prompt_with_eq_matrix():
    eq = np.zeros((4, 4), dtype=bool)
    eq[0, 1] = True
    emb = np.eye(4)
    ref = np.ones((2, 4))
    r = evaluate_prompt(emb, ref, quality=np.full(4, 90.0), quality_threshold=80.0, eq_matrix=eq)
    assert r["distinct"] == 3 and r["filtered_distinct"] == 3
    r2 = evaluate_prompt(emb, ref, np.full(4, 90.0), 80.0, labels=[0, 0, 1, 2], sweeps=False)
    assert r2["distinct"] == 3 and r2["filtered_distinct"] == 3 and "auc_dev_vendi" not in r2


def test_build_classifier_input_format():
    class FakeTok:
        cls_token_id = 1
        sep_token_id = 2

        def encode(self, s, truncation, max_length, add_special_tokens):
            assert truncation and add_special_tokens is False
            return [100 + len(w) for w in s.split()][:max_length]

    ids, tts = build_classifier_input(FakeTok(), "aa bbb", "c dd eee ffff", max_len=3)
    assert ids == [1, 102, 103, 2, 101, 102, 103, 2]       # [CLS] a [SEP] b[:3] [SEP]
    assert tts == [0, 0, 0, 0, 1, 1, 1, 1]                 # 0 through the first [SEP], 1 after


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\nall {len(tests)} tests passed")


if __name__ == "__main__":
    main()
