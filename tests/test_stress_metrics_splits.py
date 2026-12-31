"""Adversarial fuzzing and stress tests for ltr.metrics and ltr.data_mslr.

Targets subtle floating-point bugs, overflow/underflow, tie-breaking errors,
leakage loopholes, type/shape validation gaps, and extreme edge cases.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sklearn.metrics import dcg_score, ndcg_score

from ltr import data_mslr, metrics
from ltr.data_mslr import (
    compute_group_slices,
    get_mslr_stats,
    split_by_query_id,
)
from ltr.metrics import (
    brand_coverage,
    brand_exposure_shares,
    dcg_at_k,
    evaluate_ranking_predictions,
    exposure_gini,
    intra_list_diversity,
    map_at_k,
    mean_map_at_k,
    mean_mrr_at_k,
    mean_ndcg_at_k,
    mrr_at_k,
    ndcg_at_k,
)

# Shared Hypothesis strategies

_CUTOFFS = st.sampled_from([1, 2, 5, 10, 50, None])

_SCORE_ELEMENT = st.one_of(
    st.sampled_from([-1.0, 0.0, 1.0]),
    st.sampled_from([-1e150, -1e-300, -5e-324, -0.0, 0.0, 5e-324, 1e-300, 1e150]),
    st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)

_TY_ELEMENT = st.one_of(
    st.integers(min_value=0, max_value=5).map(float),
    st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)


@st.composite
def ranking_pair(draw: st.DrawFn, min_n: int = 2, max_n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(min_value=min_n, max_value=max_n))
    score_mode = draw(st.sampled_from(["tiny_ties", "extreme", "mixed"]))
    label_mode = draw(st.sampled_from(["int", "frac", "mixed"]))

    if label_mode == "int":
        y = draw(st.lists(st.integers(0, 5).map(float), min_size=n, max_size=n))
    elif label_mode == "frac":
        y = draw(
            st.lists(
                st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
                min_size=n,
                max_size=n,
            )
        )
    else:
        y = draw(st.lists(_TY_ELEMENT, min_size=n, max_size=n))

    if score_mode == "tiny_ties":
        s = draw(st.lists(st.sampled_from([-1.0, 0.0, 1.0]), min_size=n, max_size=n))
    elif score_mode == "extreme":
        s = draw(
            st.lists(
                st.sampled_from([-1e150, -1.0, -1e-300, -0.0, 0.0, 1e-300, 1.0, 1e150]),
                min_size=n,
                max_size=n,
            )
        )
    else:
        s = draw(st.lists(_SCORE_ELEMENT, min_size=n, max_size=n))

    return np.asarray(y, dtype=np.float64), np.asarray(s, dtype=np.float64)


# Hypothesis and adversarial tests for ndcg_at_k / dcg_at_k


class TestStressNDCGAndDCG:
    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(pair=ranking_pair(min_n=2, max_n=60), k=_CUTOFFS)
    def test_linear_gain_matches_sklearn_and_bounds(
        self, pair: tuple[np.ndarray, np.ndarray], k: int | None
    ) -> None:
        y_true, y_score = pair
        got_dcg = dcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
        exp_dcg = dcg_score([y_true], [y_score], k=k, ignore_ties=False)
        assert math.isfinite(got_dcg)
        np.testing.assert_allclose(got_dcg, exp_dcg, atol=1e-6, rtol=1e-6)

        got_ndcg = ndcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
        exp_ndcg = ndcg_score([y_true], [y_score], k=k, ignore_ties=False)
        assert math.isfinite(got_ndcg)
        assert 0.0 <= got_ndcg <= 1.0
        np.testing.assert_allclose(got_ndcg, exp_ndcg, atol=1e-6, rtol=1e-6)

    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(pair=ranking_pair(min_n=2, max_n=60), k=_CUTOFFS)
    def test_exponential_gain_matches_sklearn_and_bounds(
        self, pair: tuple[np.ndarray, np.ndarray], k: int | None
    ) -> None:
        y_true, y_score = pair
        gains = (2.0**y_true) - 1.0

        got_dcg = dcg_at_k(y_true, y_score, k=k, gain_type="exponential", ignore_ties=False)
        exp_dcg = dcg_score([gains], [y_score], k=k, ignore_ties=False)
        assert math.isfinite(got_dcg)
        np.testing.assert_allclose(got_dcg, exp_dcg, atol=1e-6, rtol=1e-6)

        got_ndcg = ndcg_at_k(y_true, y_score, k=k, gain_type="exponential", ignore_ties=False)
        exp_ndcg = ndcg_score([gains], [y_score], k=k, ignore_ties=False)
        assert math.isfinite(got_ndcg)
        assert 0.0 <= got_ndcg <= 1.0
        np.testing.assert_allclose(got_ndcg, exp_ndcg, atol=1e-6, rtol=1e-6)

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        pair=ranking_pair(min_n=2, max_n=40),
        k=_CUTOFFS,
        gain_type=st.sampled_from(["linear", "exponential"]),
        data=st.data(),
    )
    def test_permutation_invariance_with_tie_averaging(
        self,
        pair: tuple[np.ndarray, np.ndarray],
        k: int | None,
        gain_type: str,
        data: st.DataObject,
    ) -> None:
        y_true, y_score = pair
        perm = data.draw(st.permutations(range(len(y_true))))
        ref = ndcg_at_k(y_true, y_score, k=k, gain_type=gain_type, ignore_ties=False)
        got = ndcg_at_k(y_true[perm], y_score[perm], k=k, gain_type=gain_type, ignore_ties=False)
        assert math.isfinite(got)
        assert 0.0 <= got <= 1.0
        np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)

    def test_signed_zero_scores_and_labels(self) -> None:
        y_true = np.array([3.0, 0.0, 1.0, 4.0], dtype=np.float64)
        y_score = np.array([-0.0, 0.0, -0.0, 0.0], dtype=np.float64)
        for gain_type, g_vec in [("linear", y_true), ("exponential", 2.0**y_true - 1.0)]:
            for k in (1, 2, 4, None):
                got = ndcg_at_k(y_true, y_score, k=k, gain_type=gain_type, ignore_ties=False)
                exp = ndcg_score([g_vec], [y_score], k=k, ignore_ties=False)
                assert 0.0 <= got <= 1.0
                np.testing.assert_allclose(got, exp, atol=1e-12, rtol=1e-12)

        # Negative zero labels must behave as zero.
        neg_zero = np.array([-0.0, -0.0], dtype=np.float64)
        assert dcg_at_k(neg_zero, [1.0, 0.0], gain_type="exponential") == 0.0
        assert ndcg_at_k(neg_zero, [1.0, 0.0], gain_type="exponential") == 0.0

        # Strictly negative subnormal label must be rejected.
        with pytest.raises(ValueError):
            ndcg_at_k([-1e-300, 1.0], [0.5, 0.1], k=2)

    def test_extreme_subnormal_and_huge_scores_match_sklearn(self) -> None:
        y_true = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.5], dtype=np.float64)
        y_score = np.array([-1e308, -1e150, -5e-324, -0.0, 0.0, 5e-324, 1e308], dtype=np.float64)
        for k in (1, 3, 7, None):
            got_lin = ndcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
            exp_lin = ndcg_score([y_true], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got_lin, exp_lin, atol=1e-12, rtol=1e-12)

            gains = 2.0**y_true - 1.0
            got_exp = ndcg_at_k(y_true, y_score, k=k, gain_type="exponential", ignore_ties=False)
            exp_exp = ndcg_score([gains], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got_exp, exp_exp, atol=1e-12, rtol=1e-12)

    def test_exponential_overflow_guard_2000(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([2000.0, 0.0], [1.0, 0.0], k=2, gain_type="exponential")
        with pytest.raises(ValueError):
            dcg_at_k([2000.0, 0.0], [1.0, 0.0], k=2, gain_type="exponential")

    def test_exponential_overflow_guard_1024(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([1024.0, 0.0], [1.0, 0.0], k=2, gain_type="exponential")

    def test_exponential_boundary_1000_and_999_9(self) -> None:
        # 2**1000 fits in float64 (~1.0715e301) and passes max(y) > 1000.0.
        got_1000 = ndcg_at_k([1000.0, 0.0], [1.0, 0.0], k=2, gain_type="exponential")
        assert math.isfinite(got_1000) and got_1000 == pytest.approx(1.0, abs=1e-12)

        dcg_1000 = dcg_at_k([1000.0, 0.0], [1.0, 0.0], k=2, gain_type="exponential")
        assert math.isfinite(dcg_1000)
        np.testing.assert_allclose(dcg_1000, 2.0**1000 - 1.0, rtol=1e-12)

        got_999 = ndcg_at_k([999.9, 0.0], [0.5, 0.5], k=1, gain_type="exponential")
        assert math.isfinite(got_999) and got_999 == pytest.approx(0.5, abs=1e-12)

        with pytest.raises(ValueError):
            ndcg_at_k([1000.0001, 0.0], [1.0, 0.0], k=2, gain_type="exponential")

    def test_single_element_bypasses_overflow_validation(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([2000.0], [0.5], k=1, gain_type="exponential")

    def test_single_element_bypasses_gain_type_validation(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([1.0], [0.5], k=1, gain_type="bogus_gain")

    def test_linear_gain_huge_float_overflow_yields_nan(self) -> None:
        y_true = np.array([1e308, 1e308, 1e308], dtype=np.float64)
        y_score = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        got = ndcg_at_k(y_true, y_score, k=3, gain_type="linear", ignore_ties=False)
        assert math.isfinite(got), f"Expected finite NDCG in [0, 1], got {got}"
        assert 0.0 <= got <= 1.0

    def test_linear_gain_huge_float_overflow_non_tied(self) -> None:
        y_true = np.array([1e308, 1e308, 1e308], dtype=np.float64)
        y_score = np.array([3.0, 2.0, 1.0], dtype=np.float64)
        got = ndcg_at_k(y_true, y_score, k=3, gain_type="linear", ignore_ties=True)
        assert math.isfinite(got), f"Expected finite NDCG in [0, 1], got {got}"
        assert 0.0 <= got <= 1.0

    @pytest.mark.parametrize("bad_k", [True, False, np.bool_(True), 1.5, 0, -5, "3"])
    def test_invalid_k_raises(self, bad_k: object) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([1.0, 0.0], [0.9, 0.1], k=bad_k)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dcg_at_k([1.0, 0.0], [0.9, 0.1], k=bad_k)  # type: ignore[arg-type]

    def test_bool_inputs_rejected(self) -> None:
        with pytest.raises((ValueError, TypeError)):
            ndcg_at_k(np.array([True, False], dtype=bool), np.array([0.9, 0.1]), k=2)
        with pytest.raises((ValueError, TypeError)):
            ndcg_at_k(np.array([1.0, 0.0]), np.array([True, False], dtype=bool), k=2)
        with pytest.raises((ValueError, TypeError)):
            dcg_at_k([True, False], [1.0, 0.0], k=2)

    @pytest.mark.parametrize(
        "y_true,y_score",
        [
            ([[1.0, 2.0]], [0.5, 0.1]),
            ([1.0, 2.0], [[0.5, 0.1]]),
            ([float("nan"), 1.0], [0.5, 0.1]),
            ([1.0, 0.0], [float("nan"), 0.1]),
            ([float("inf"), 1.0], [0.5, 0.1]),
            ([1.0, 0.0], [float("-inf"), 0.1]),
        ],
    )
    def test_bad_shapes_and_nonfinite_raise(self, y_true: object, y_score: object) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k(y_true, y_score, k=2)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            dcg_at_k(y_true, y_score, k=2)  # type: ignore[arg-type]

    def test_empty_mean_ndcg_validates_k_gain_and_qid_ndim(self) -> None:
        with pytest.raises(ValueError):
            mean_ndcg_at_k([], [], [], k=0)
        with pytest.raises(ValueError):
            mean_ndcg_at_k([], [], [], k=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mean_ndcg_at_k([], [], [], k=1.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mean_ndcg_at_k([], [], [], k=5, gain_type="invalid")
        with pytest.raises(ValueError):
            mean_ndcg_at_k(np.empty(0), np.empty(0), np.empty((0, 2)), k=5)

    def test_evaluate_ranking_predictions_empty_validates_args(self) -> None:
        with pytest.raises(ValueError):
            evaluate_ranking_predictions([], [], [], ks=(0,))
        with pytest.raises(ValueError):
            evaluate_ranking_predictions([], [], [], ks=(5,), gain_type="invalid")
        with pytest.raises(ValueError):
            evaluate_ranking_predictions([], [], [], ks=())

    def test_mean_ndcg_nan_qids_do_not_split_silently(self) -> None:
        # Two NaN qids should either be rejected as invalid qids or grouped together, not split.
        with pytest.raises(ValueError):
            mean_ndcg_at_k(
                [1.0, 0.0, 1.0, 0.0],
                [0.9, 0.1, 0.8, 0.2],
                [np.nan, np.nan, 1.0, 1.0],
                k=5,
            )


# Adversarial mrr_at_k and map_at_k


class TestStressMRRAndMAP:
    @pytest.mark.parametrize(
        "y_true,y_score,k",
        [
            ([1, 0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5, 0.5], 2),
            ([0, 1, 0, 0, 1, 0], [1.0, 0.5, 0.5, 0.5, 0.5, 0.5], 3),
            ([0, 0, 1, 0, 1, 0, 1], [2.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5], 4),
            ([0, 1, 1, 1, 0, 0], [1.0, 0.5, 0.5, 0.5, 0.5, 0.5], 2),
            ([1, 1, 1, 1], [0.0, 0.0, 0.0, 0.0], 1),
            ([0, 0, 0, 0], [0.0, 0.0, 0.0, 0.0], 4),
            ([0, 0, 1, 0, 0, 1], [3.0, 3.0, 1.0, 1.0, 1.0, 1.0], 4),
            ([0, 1, 0, 0, 1, 0], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5], None),
        ],
    )
    def test_mrr_tie_group_straddling_k_exact_permutations(
        self, y_true: list[int], y_score: list[float], k: int | None
    ) -> None:
        yt = np.asarray(y_true, dtype=np.float64)
        ys = np.asarray(y_score, dtype=np.float64)
        got = mrr_at_k(yt, ys, k=k, rel_threshold=1.0, ignore_ties=False)

        # Enumerate every permutation within each tie group.
        unique_scores_desc = sorted(set(ys.tolist()), reverse=True)
        group_indices = [np.flatnonzero(ys == sc).tolist() for sc in unique_scores_desc]
        k_eff = len(yt) if k is None else min(k, len(yt))
        total_rr = 0.0
        count = 0
        for combo in itertools.product(*(itertools.permutations(g) for g in group_indices)):
            order = [idx for grp in combo for idx in grp]
            rr = 0.0
            for rank_idx, doc_idx in enumerate(order[:k_eff], start=1):
                if yt[doc_idx] >= 1.0:
                    rr = 1.0 / rank_idx
                    break
            total_rr += rr
            count += 1
        expected = total_rr / count
        np.testing.assert_allclose(got, expected, atol=1e-12, rtol=1e-12)

    def test_mrr_large_tie_group_straddling_k_monte_carlo(self) -> None:
        # Tie group starts at rank 2 (index 1), size 12, m=3 relevant, cutoff k=4.
        yt = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float64)
        ys = np.array([2.0] + [0.5] * 12, dtype=np.float64)
        k = 4
        got = mrr_at_k(yt, ys, k=k, rel_threshold=1.0, ignore_ties=False)

        rng = np.random.default_rng(2026)
        n_trials = 20_000
        group_y = yt[1:]
        rrs = np.zeros(n_trials, dtype=np.float64)
        for t in range(n_trials):
            perm = rng.permutation(group_y)
            hits = np.flatnonzero(perm[: k - 1] >= 1.0)
            if hits.size > 0:
                rrs[t] = 1.0 / (int(hits[0]) + 2)
        mc_est = float(np.mean(rrs))
        assert abs(got - mc_est) < 0.015

        # Exact hypergeometric verification: offset in {0, 1, 2}, ranks {2, 3, 4}.
        exact = (
            (3 / 12) * (1 / 2)
            + (9 / 12) * (3 / 11) * (1 / 3)
            + (9 / 12) * (8 / 11) * (3 / 10) * (1 / 4)
        )
        np.testing.assert_allclose(got, exact, atol=1e-12, rtol=1e-12)

    def test_mrr_huge_tie_groups_m_eq_0_1_n_minus_1_n(self) -> None:
        n, k = 500, 10
        ys = np.zeros(n, dtype=np.float64)

        assert mrr_at_k(np.zeros(n), ys, k=k, ignore_ties=False) == 0.0
        assert mrr_at_k(np.ones(n), ys, k=k, ignore_ties=False) == pytest.approx(1.0, abs=1e-12)

        y_one = np.zeros(n)
        y_one[-1] = 1.0
        expected_one = sum(1.0 / (n * r) for r in range(1, k + 1))
        np.testing.assert_allclose(
            mrr_at_k(y_one, ys, k=k, ignore_ties=False), expected_one, atol=1e-12, rtol=1e-12
        )

        y_all_but_one = np.ones(n)
        y_all_but_one[0] = 0.0
        # P(hit at rank 1) = (n-1)/n, P(first hit at rank 2) = 1/n.
        expected_most = ((n - 1) / n) * 1.0 + (1.0 / n) * 0.5
        np.testing.assert_allclose(
            mrr_at_k(y_all_but_one, ys, k=k, ignore_ties=False),
            expected_most,
            atol=1e-12,
            rtol=1e-12,
        )

    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        pair=ranking_pair(min_n=0, max_n=60),
        k=_CUTOFFS,
        rel_threshold=st.sampled_from([0.5, 1.0, 2.0, 3.5]),
    )
    def test_mrr_and_map_bounds_hypothesis(
        self, pair: tuple[np.ndarray, np.ndarray], k: int | None, rel_threshold: float
    ) -> None:
        y_true, y_score = pair
        mrr = mrr_at_k(y_true, y_score, k=k, rel_threshold=rel_threshold, ignore_ties=False)
        ap = map_at_k(y_true, y_score, k=k, rel_threshold=rel_threshold)
        assert math.isfinite(mrr) and 0.0 <= mrr <= 1.0
        assert math.isfinite(ap) and 0.0 <= ap <= 1.0

    def test_map_under_ties_is_order_independent(self) -> None:
        # Tied scores with reversed relevance order should agree if tie-averaged.
        ap1 = map_at_k([1.0, 0.0, 0.0], [0.5, 0.5, 0.5], k=3)
        ap2 = map_at_k([0.0, 0.0, 1.0], [0.5, 0.5, 0.5], k=3)
        assert ap1 == pytest.approx(ap2, abs=1e-12), (
            f"map_at_k depends on row order under ties: {ap1} vs {ap2}"
        )

    @pytest.mark.parametrize("bad_thresh", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_invalid_rel_threshold_rejected(self, bad_thresh: float) -> None:
        with pytest.raises(ValueError):
            mrr_at_k([1.0, 0.0], [0.9, 0.1], k=2, rel_threshold=bad_thresh)
        with pytest.raises(ValueError):
            map_at_k([1.0, 0.0], [0.9, 0.1], k=2, rel_threshold=bad_thresh)

    def test_mrr_map_empty_grouped_validate_k(self) -> None:
        with pytest.raises(ValueError):
            mean_mrr_at_k([], [], [], k=0)
        with pytest.raises(ValueError):
            mean_map_at_k([], [], [], k=-2)
        with pytest.raises(ValueError):
            mean_mrr_at_k([], [], [], k=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            mean_map_at_k([], [], [], k=1.5)  # type: ignore[arg-type]


# Adversarial diversity, exposure Gini, shares, and coverage


class TestStressDiversityAndFairness:
    def test_ild_zero_and_mixed_embeddings(self) -> None:
        assert intra_list_diversity(np.empty((0, 4))) == 0.0
        assert intra_list_diversity(np.zeros((1, 4))) == 0.0
        ild_zeros = intra_list_diversity(np.zeros((5, 4)))
        assert math.isfinite(ild_zeros) and ild_zeros == pytest.approx(1.0, abs=1e-12)

        mixed = np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        ild_mixed = intra_list_diversity(mixed)
        # Pair sims: (0,1)=0, (0,2)=1, (1,2)=0 -> dists: 1, 0, 1 -> mean=2/3
        assert math.isfinite(ild_mixed) and ild_mixed == pytest.approx(2.0 / 3.0, abs=1e-12)

        zero_cols = np.zeros((3, 0), dtype=np.float64)
        ild_zcol = intra_list_diversity(zero_cols)
        assert math.isfinite(ild_zcol)

    def test_ild_huge_embeddings_1e160_and_1e200_overflow(self) -> None:
        # Identical vectors scaled by 1e160 or 1e200 have cosine similarity 1 -> ILD == 0.0.
        for scale in (1e160, 1e200):
            emb = np.full((3, 4), scale, dtype=np.float64)
            got = intra_list_diversity(emb)
            assert got == pytest.approx(0.0, abs=1e-12), (
                f"ILD overflowed for identical vectors at scale={scale}: got {got}"
            )

        opp = np.array([[1e200, 1e200], [-1e200, -1e200]], dtype=np.float64)
        got_opp = intra_list_diversity(opp)
        assert got_opp == pytest.approx(2.0, abs=1e-12), (
            f"ILD overflowed for opposite vectors at scale=1e200: got {got_opp}"
        )

    def test_ild_tiny_embeddings_1e_minus_200_underflow(self) -> None:
        for scale in (1e-200, 1e-320):
            emb = np.full((3, 4), scale, dtype=np.float64)
            got = intra_list_diversity(emb)
            assert got == pytest.approx(0.0, abs=1e-12), (
                f"ILD underflowed for identical vectors at scale={scale}: got {got}"
            )

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        n=st.integers(min_value=2, max_value=10),
        d=st.integers(min_value=1, max_value=8),
        exp=st.integers(min_value=-250, max_value=250),
        data=st.data(),
    )
    def test_ild_scale_invariance_hypothesis(
        self, n: int, d: int, exp: int, data: st.DataObject
    ) -> None:
        base = np.asarray(
            data.draw(
                st.lists(
                    st.lists(
                        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
                        min_size=d,
                        max_size=d,
                    ),
                    min_size=n,
                    max_size=n,
                )
            ),
            dtype=np.float64,
        )
        # Skip rows that are exactly zero so scaling always preserves non-zero norm.
        if np.any(np.linalg.norm(base, axis=1) < 1e-3):
            return
        scale = 10.0**exp
        ref = intra_list_diversity(base)
        got = intra_list_diversity(base * scale)
        np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)

    def test_ild_similarity_matrix_clamping(self) -> None:
        # Tiny floating-point overshoot should clamp cleanly to 0.0.
        sim_tiny = np.array([[1.0, 1.0000002], [1.0000002, 1.0]])
        assert intra_list_diversity(sim_tiny, is_similarity_matrix=True) == pytest.approx(0.0, abs=1e-12)

        # Non-square matrix raises ValueError.
        with pytest.raises(ValueError):
            intra_list_diversity(np.ones((2, 3)), is_similarity_matrix=True)

        # Non-finite values raise ValueError.
        with pytest.raises(ValueError):
            intra_list_diversity(np.array([[1.0, np.nan], [np.nan, 1.0]]), is_similarity_matrix=True)
        with pytest.raises(ValueError):
            intra_list_diversity(np.array([[1.0, np.inf], [0.0, 1.0]]))

    def test_ild_similarity_matrix_asymmetry_rejected(self) -> None:
        # Asymmetric matrix yields different values when transposed; should raise ValueError.
        asym = np.array([[1.0, 1.0], [-1.0, 1.0]])
        with pytest.raises(ValueError):
            intra_list_diversity(asym, is_similarity_matrix=True)

    def test_ild_similarity_matrix_wild_out_of_range_rejected(self) -> None:
        wild = np.array([[1.0, 50.0], [50.0, 1.0]])
        with pytest.raises(ValueError):
            intra_list_diversity(wild, is_similarity_matrix=True)

    def test_exposure_gini_eta_variants(self) -> None:
        slates = [["A", "B", "C"]]
        assert exposure_gini(slates, attention_fn="power", eta=0.0) == pytest.approx(0.0, abs=1e-12)
        g_steep = exposure_gini(slates, attention_fn="power", eta=10.0)
        assert math.isfinite(g_steep) and 0.0 <= g_steep <= 1.0

        with pytest.raises(ValueError):
            exposure_gini(slates, attention_fn="power", eta=-1.0)

    @pytest.mark.parametrize("bad_eta", [float("nan"), float("inf"), float("-inf")])
    def test_exposure_gini_nonfinite_eta_rejected(self, bad_eta: float) -> None:
        with pytest.raises(ValueError):
            exposure_gini([["A", "B", "C"]], attention_fn="power", eta=bad_eta)

    def test_exposure_gini_invalid_attention_fn_on_empty_slate(self) -> None:
        with pytest.raises(ValueError):
            exposure_gini([], attention_fn="bogus")

    def test_brand_exposure_shares_invalid_attention_fn_on_empty_slate(self) -> None:
        with pytest.raises(ValueError):
            brand_exposure_shares([], attention_fn="bogus")

    @pytest.mark.parametrize("bad_eta", [-1.0, float("nan"), float("inf")])
    def test_brand_exposure_shares_invalid_eta_rejected(self, bad_eta: float) -> None:
        with pytest.raises(ValueError):
            brand_exposure_shares([["A", "B"]], attention_fn="power", eta=bad_eta)

    def test_exposure_gini_monopoly_1000_brands_and_duplicates(self) -> None:
        all_brands = [f"brand_{i}" for i in range(1000)]
        got = exposure_gini([["brand_0"] * 10], all_brands=all_brands)
        assert got == pytest.approx(999.0 / 1000.0, abs=1e-12)

        dup_brands = all_brands + ["brand_0", "brand_5", "brand_999"]
        assert exposure_gini([["brand_0"] * 10], all_brands=dup_brands) == pytest.approx(
            got, abs=1e-12
        )

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        slates=st.lists(
            st.lists(st.sampled_from(["A", "B", "C", "D", "E", ""]), min_size=0, max_size=12),
            min_size=0,
            max_size=10,
        ),
        attention_fn=st.sampled_from(["log", "power"]),
        eta=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_exposure_gini_and_shares_invariants_hypothesis(
        self, slates: list[list[str]], attention_fn: str, eta: float
    ) -> None:
        g = exposure_gini(slates, attention_fn=attention_fn, eta=eta)
        assert math.isfinite(g) and 0.0 <= g <= 1.0
        shares = brand_exposure_shares(slates, attention_fn=attention_fn, eta=eta)
        if any(len(s) > 0 for s in slates):
            assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
            assert all(v >= 0.0 for v in shares.values())
        else:
            assert shares == {}

    def test_exposure_gini_coverage_weird_unicode_empty_and_missing_collision(self) -> None:
        # Empty slates
        assert exposure_gini([]) == 0.0
        assert exposure_gini([[], []]) == 0.0
        assert brand_exposure_shares([]) == {}
        assert brand_exposure_shares([[], []]) == {}
        cov_empty = brand_coverage([[], []], all_brands=["A", "B"])
        assert cov_empty["unique_brands_shown"] == 0
        assert cov_empty["catalog_coverage"] == 0.0
        assert cov_empty["mean_unique_brands_per_slate"] == 0.0

        # None / empty / whitespace brands collapsed into one bucket
        g_missing = exposure_gini([[None, "", "   ", "\t\n"]])  # type: ignore[list-item]
        assert g_missing == 0.0

        # Unicode / RTL / emoji brands: exact analytical Gini for 2 swapped-pair slates.
        uni_slates = [["متجر", "🛒", "café", "日本語"], ["🛒", "متجر", "日本語", "café"]]
        cov_uni = brand_coverage(uni_slates, all_brands=["متجر", "🛒", "café", "日本語"])
        assert cov_uni["unique_brands_shown"] == 4
        assert cov_uni["catalog_coverage"] == pytest.approx(1.0)
        hi = 1.0 / np.log2(2.0) + 1.0 / np.log2(3.0)
        lo = 1.0 / np.log2(4.0) + 1.0 / np.log2(5.0)
        exp_uni_gini = (hi - lo) / (2.0 * (hi + lo))
        assert exposure_gini(uni_slates) == pytest.approx(exp_uni_gini, abs=1e-12)

    def test_missing_brand_sentinel_collision(self) -> None:
        # Literal sentinel string "__MISSING_BRAND__" must NOT silently collide with None!
        cov_collision = brand_coverage([["__MISSING_BRAND__", None]])  # type: ignore[list-item]
        assert cov_collision["unique_brands_shown"] == 2, (
            "Literal '__MISSING_BRAND__' silently collided with None"
        )

    def test_brand_coverage_out_of_catalog_consistency(self) -> None:
        cov = brand_coverage([["X", "Y"]], all_brands=["A", "B"])
        # Note: unique_brands_shown=2 while catalog_coverage=0.0 (only counts shown & universe).
        assert cov["unique_brands_shown"] <= cov["catalog_brands"] or cov["catalog_coverage"] == 0.0
        assert 0.0 <= float(cov["catalog_coverage"]) <= 1.0


# Adversarial splits, grouping, and leakage checks


class TestStressSplitsAndLeakage:
    def test_huge_64bit_and_negative_query_ids(self) -> None:
        huge_qids = np.array(
            [2**62 + i for i in range(20) for _ in range(3)],
            dtype=np.int64,
        )
        rng = np.random.default_rng(7)
        rng.shuffle(huge_qids)
        tr, va, te = split_by_query_id(huge_qids, train_frac=0.7, val_frac=0.15, seed=1)
        np.testing.assert_array_equal(tr.astype(int) + va.astype(int) + te.astype(int), 1)
        data_mslr.assert_zero_query_leakage(huge_qids[tr], huge_qids[va], huge_qids[te])
        metrics.assert_zero_query_leakage(huge_qids[tr], huge_qids[va], huge_qids[te])

        order, uq, sizes = compute_group_slices(huge_qids)
        assert uq.size == 20
        assert np.all(np.diff(huge_qids[order]) >= 0)
        assert np.all(sizes == 3)

        # Negative and int64 extremes
        neg_qids = np.array([np.iinfo(np.int64).max, -100, np.iinfo(np.int64).min, -100, 0, np.iinfo(np.int64).min])
        order_n, uq_n, sizes_n = compute_group_slices(neg_qids)
        np.testing.assert_array_equal(
            uq_n,
            np.array([np.iinfo(np.int64).min, -100, 0, np.iinfo(np.int64).max], dtype=np.int64),
        )
        np.testing.assert_array_equal(sizes_n, np.array([2, 2, 1, 1], dtype=np.int64))
        assert np.all(np.diff(neg_qids[order_n]) >= 0)

    def test_uint64_query_ids_above_int64_max(self) -> None:
        q1 = np.array([2**63 + 1], dtype=np.uint64)
        q2 = np.array([2**63 + 2], dtype=np.uint64)
        # Should not overflow or wrap to negative int64.
        data_mslr.assert_zero_query_leakage(q1, q2)
        order, uq, sizes = compute_group_slices(np.array([2**63 + 2, 2**63 + 1], dtype=np.uint64))
        assert uq.dtype == np.uint64 or np.all(uq > 0)
        assert np.all(sizes == 1)

    def test_string_query_ids_in_data_mslr_and_metrics(self) -> None:
        qids = np.array(["q_b", "q_a", "q_b", "q_c", "q_a", "q_d"])
        # metrics.assert_zero_query_leakage handles strings:
        metrics.assert_zero_query_leakage(qids[:2], qids[3:4])

        # data_mslr functions cast unconditionally to int64:
        tr, va, te = split_by_query_id(qids, train_frac=0.5, val_frac=0.25, seed=0)
        assert int(tr.sum() + va.sum() + te.sum()) == len(qids)
        order, uq, sizes = compute_group_slices(qids)
        assert len(uq) == 4
        assert int(sizes.sum()) == len(qids)
        data_mslr.assert_zero_query_leakage(np.array(["q1"]), np.array(["q2"]))

    def test_numeric_string_query_ids_no_false_collision(self) -> None:
        # "01" and "1" are distinct string IDs, should not silently cast to int64(1).
        data_mslr.assert_zero_query_leakage(np.array(["01"]), np.array(["1"]))

    @settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(
        qids=st.lists(
            st.one_of(
                st.integers(min_value=-10, max_value=10),
                st.integers(min_value=2**62, max_value=2**62 + 10),
            ),
            min_size=0,
            max_size=80,
        ),
        train_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        val_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=0, max_value=1000),
    )
    def test_split_and_group_slices_hypothesis(
        self, qids: list[int], train_frac: float, val_frac: float, seed: int
    ) -> None:
        if train_frac + val_frac <= 0.0 or train_frac + val_frac > 1.0:
            return
        q_arr = np.asarray(qids, dtype=np.int64)
        tr, va, te = split_by_query_id(q_arr, train_frac=train_frac, val_frac=val_frac, seed=seed)
        assert tr.shape == va.shape == te.shape == q_arr.shape
        np.testing.assert_array_equal(tr.astype(int) + va.astype(int) + te.astype(int), 1)
        data_mslr.assert_zero_query_leakage(q_arr[tr], q_arr[va], q_arr[te])

        order, uq, sizes = compute_group_slices(q_arr)
        assert order.shape == q_arr.shape
        assert int(sizes.sum()) == q_arr.size
        grouped = q_arr[order]
        if grouped.size > 1:
            assert np.all(np.diff(grouped) >= 0)
        # Verify mergesort stability: original indices inside every group are strictly increasing.
        start = 0
        for q, sz in zip(uq.tolist(), sizes.tolist()):
            grp_orig_idx = order[start : start + sz]
            assert np.all(q_arr[grp_orig_idx] == q)
            assert np.all(np.diff(grp_orig_idx) > 0)
            start += sz

    @pytest.mark.parametrize("n_queries", [0, 1, 2, 3])
    def test_split_by_query_id_tiny_n_queries(self, n_queries: int) -> None:
        qids = np.repeat(np.arange(n_queries, dtype=np.int64), 2)
        tr, va, te = split_by_query_id(qids, train_frac=0.7, val_frac=0.15, seed=42)
        np.testing.assert_array_equal(tr.astype(int) + va.astype(int) + te.astype(int), 1)
        data_mslr.assert_zero_query_leakage(qids[tr], qids[va], qids[te])

    @pytest.mark.parametrize(
        "train_frac,val_frac",
        [
            (1.0 + 1e-13, 0.0),
            (0.5, 0.5 + 5e-13),
            (0.6, 0.5),
            (-1e-15, 0.5),
            (0.5, -0.1),
            (0.0, 0.0),
            (float("nan"), 0.2),
            (0.2, float("inf")),
            (True, False),
        ],
    )
    def test_split_by_query_id_invalid_fracs_rejected(
        self, train_frac: float, val_frac: float
    ) -> None:
        with pytest.raises(ValueError):
            split_by_query_id(np.array([1, 2, 3, 4]), train_frac=train_frac, val_frac=val_frac)

    def test_split_by_query_id_sum_one_float_imprecision(self) -> None:
        # 0.1 + 0.2 == 0.30000000000000004, so 0.7 + (0.1 + 0.2) > 1.0 slightly.
        qids = np.arange(10, dtype=np.int64)
        tr, va, te = split_by_query_id(qids, train_frac=0.7, val_frac=0.1 + 0.2, seed=42)
        assert int(te.sum()) == 0
        assert int(tr.sum() + va.sum()) == 10

    def test_assert_zero_query_leakage_int_vs_float_and_truncation(self) -> None:
        # int 1 vs float 1.0 MUST raise AssertionError in both helpers.
        with pytest.raises(AssertionError):
            data_mslr.assert_zero_query_leakage(np.array([1, 2]), np.array([1.0, 3.0]))
        with pytest.raises(AssertionError):
            metrics.assert_zero_query_leakage(np.array([1, 2]), np.array([1.0, 3.0]))

        # Distinct floats 1.2 and 1.8 must NOT falsely collide via int64 truncation.
        metrics.assert_zero_query_leakage(np.array([1.2]), np.array([1.8]))
        data_mslr.assert_zero_query_leakage(np.array([1.2]), np.array([1.8]))

        # Huge 64-bit ints differing only below float64 precision must NOT collide.
        a = np.array([2**62 + 1], dtype=np.int64)
        b = np.array([2**62 + 2], dtype=np.int64)
        data_mslr.assert_zero_query_leakage(a, b)
        metrics.assert_zero_query_leakage(a, b)

    def test_assert_zero_query_leakage_3plus_splits_and_empty(self) -> None:
        data_mslr.assert_zero_query_leakage(np.array([], dtype=np.int64), np.array([1]), np.array([]))
        metrics.assert_zero_query_leakage(np.array([], dtype=np.int64), np.array([1]), np.array([]))

        with pytest.raises(AssertionError):
            data_mslr.assert_zero_query_leakage(np.array([1, 2]), np.array([3]), np.array([4]), np.array([2]))
        with pytest.raises(AssertionError):
            metrics.assert_zero_query_leakage(np.array([1, 2]), np.array([3]), np.array([4]), np.array([2]))

    def test_metrics_assert_zero_query_leakage_mapping_annotation(self) -> None:
        # metrics.assert_zero_query_leakage type-annotates Mapping[str, np.ndarray].
        metrics.assert_zero_query_leakage({"a": np.array([1, 2])}, {"b": np.array([3, 4])})

    def test_data_mslr_assert_zero_query_leakage_2d_rejected(self) -> None:
        # 2D arrays should raise ValueError rather than silently raveling.
        with pytest.raises(ValueError):
            data_mslr.assert_zero_query_leakage(np.array([[1, 2]]), np.array([[3, 4]]))

    def test_metrics_assert_zero_query_leakage_2d_rejected(self) -> None:
        # 2D arrays should raise ValueError rather than TypeError: unhashable type: 'list'.
        with pytest.raises(ValueError):
            metrics.assert_zero_query_leakage(np.array([[1, 2]]), np.array([[3, 4]]))

    def test_data_mslr_assert_zero_query_leakage_nan_qids(self) -> None:
        with pytest.raises(ValueError):
            data_mslr.assert_zero_query_leakage(np.array([np.nan]), np.array([1.0]))

    def test_metrics_assert_zero_query_leakage_nan_qids(self) -> None:
        # Two distinct NaN objects in Python sets do NOT compare equal via hash/eq in numpy float conversion?
        # Check whether NaN leakage is detected or raises ValueError!
        with pytest.raises((AssertionError, ValueError)):
            metrics.assert_zero_query_leakage(np.array([np.nan]), np.array([np.nan]))

    def test_data_mslr_compute_group_slices_string_qids(self) -> None:
        qids = np.array(["q_b", "q_a", "q_b", "q_c", "q_a", "q_d"])
        _, uq, sizes = compute_group_slices(qids)
        assert len(uq) == 4
        assert int(sizes.sum()) == len(qids)

    def test_data_mslr_assert_zero_query_leakage_string_qids(self) -> None:
        data_mslr.assert_zero_query_leakage(np.array(["q1"]), np.array(["q2"]))

    def test_compute_group_slices_float_truncation_gap(self) -> None:
        # Distinct float query_ids 1.2 and 1.8 must not silently collapse into one group [1].
        qids = np.array([1.2, 1.8, 1.2], dtype=np.float64)
        _, uq, sizes = compute_group_slices(qids)
        assert uq.size == 2, f"Float query_ids truncated and merged into {uq}"
        np.testing.assert_array_equal(sizes, np.array([2, 1]))

    def test_compute_group_slices_empty_single_and_2d(self) -> None:
        order, uq, sizes = compute_group_slices(np.array([], dtype=np.int64))
        assert order.size == uq.size == sizes.size == 0

        order1, uq1, sizes1 = compute_group_slices(np.array([42]))
        np.testing.assert_array_equal(order1, [0])
        np.testing.assert_array_equal(uq1, [42])
        np.testing.assert_array_equal(sizes1, [1])

        with pytest.raises(ValueError):
            compute_group_slices(np.array([[1, 2]]))

    def test_get_mslr_stats_nan_labels(self) -> None:
        X = np.zeros((2, 3), dtype=np.float32)
        y = np.array([np.nan, 0.0], dtype=np.float64)
        q = np.array([1, 1], dtype=np.int64)
        stats = get_mslr_stats(X, y, q)
        assert stats["nan_count"] == 1
        assert stats["n_queries"] == 1
