"""Exact verification tests for from-scratch ranking and diversity metrics."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import dcg_score, ndcg_score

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


class TestNDCGAndDCGExactMatch:
    @pytest.mark.parametrize("k", [1, 3, 5, 10, None])
    def test_linear_gain_matches_sklearn(self, k: int | None) -> None:
        rng = np.random.default_rng(42)
        for _ in range(30):
            n = int(rng.integers(2, 40))
            y_true = rng.integers(0, 5, size=n).astype(np.float64)
            y_score = rng.normal(size=n)
            got_dcg = dcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
            exp_dcg = dcg_score([y_true], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got_dcg, exp_dcg, atol=1e-6, rtol=1e-6)

            got_ndcg = ndcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
            exp_ndcg = ndcg_score([y_true], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got_ndcg, exp_ndcg, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("k", [1, 3, 5, 10, None])
    def test_exponential_gain_matches_sklearn_on_gains(self, k: int | None) -> None:
        rng = np.random.default_rng(123)
        for _ in range(30):
            n = int(rng.integers(2, 35))
            y_true = rng.integers(0, 5, size=n).astype(np.float64)
            y_score = rng.normal(size=n)
            gains = (2.0 ** y_true) - 1.0
            got = ndcg_at_k(y_true, y_score, k=k, gain_type="exponential", ignore_ties=False)
            exp = ndcg_score([gains], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got, exp, atol=1e-6, rtol=1e-6)

    @pytest.mark.parametrize("k", [1, 2, 3, 5])
    def test_tie_averaging_matches_sklearn(self, k: int) -> None:
        y_true = np.array([4.0, 0.0, 3.0, 1.0, 2.0, 0.0])
        y_score = np.array([0.5, 0.5, 0.5, 0.2, 0.2, 0.1])
        gains = (2.0 ** y_true) - 1.0

        got_lin = ndcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
        exp_lin = ndcg_score([y_true], [y_score], k=k, ignore_ties=False)
        np.testing.assert_allclose(got_lin, exp_lin, atol=1e-6)

        got_exp = ndcg_at_k(y_true, y_score, k=k, gain_type="exponential", ignore_ties=False)
        exp_exp = ndcg_score([gains], [y_score], k=k, ignore_ties=False)
        np.testing.assert_allclose(got_exp, exp_exp, atol=1e-6)

    def test_all_constant_scores_match_sklearn(self) -> None:
        y_true = np.array([3.0, 0.0, 1.0, 2.0, 0.0, 4.0])
        y_score = np.full_like(y_true, 0.42)
        for k in (1, 3, 6, 10):
            got = ndcg_at_k(y_true, y_score, k=k, gain_type="linear", ignore_ties=False)
            exp = ndcg_score([y_true], [y_score], k=k, ignore_ties=False)
            np.testing.assert_allclose(got, exp, atol=1e-6)

    def test_zero_relevant_query_returns_zero_matching_sklearn(self) -> None:
        y_true = np.zeros(8, dtype=np.float64)
        y_score = np.array([0.9, 0.2, 0.5, 0.1, 0.3, 0.8, 0.4, 0.0])
        assert ndcg_at_k(y_true, y_score, k=10, gain_type="linear") == 0.0
        assert ndcg_at_k(y_true, y_score, k=10, gain_type="exponential") == 0.0
        assert ndcg_score([y_true], [y_score], k=10) == 0.0

    def test_empty_and_single_doc_queries(self) -> None:
        assert ndcg_at_k([], [], k=10) == 0.0
        assert ndcg_at_k([0.0], [0.5], k=10) == 0.0
        assert ndcg_at_k([3.0], [0.5], k=10) == 1.0
        assert ndcg_at_k([3.0, 2.0, 1.0], [3.0, 2.0, 1.0], k=3) == pytest.approx(1.0, abs=1e-12)

    def test_mean_ndcg_non_contiguous_qids(self) -> None:
        y_true = np.array([3, 0, 0, 2, 0, 1], dtype=np.float64)
        y_score = np.array([0.9, 0.1, 0.2, 0.8, 0.7, 0.3], dtype=np.float64)
        qids = np.array([10, 20, 10, 20, 10, 20])
        expected = 0.5 * (
            ndcg_at_k([3, 0, 0], [0.9, 0.2, 0.7], k=10)
            + ndcg_at_k([0, 2, 1], [0.1, 0.8, 0.3], k=10)
        )
        np.testing.assert_allclose(mean_ndcg_at_k(y_true, y_score, qids, k=10), expected, atol=1e-12)

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            ndcg_at_k([1, 2], [0.5], k=5)
        with pytest.raises(ValueError):
            ndcg_at_k([-1, 2], [0.5, 0.1], k=5)
        with pytest.raises(ValueError):
            ndcg_at_k([1, 2], [0.5, 0.1], k=0)
        with pytest.raises(ValueError):
            ndcg_at_k([1, np.nan], [0.5, 0.1], k=5)
        with pytest.raises(ValueError):
            ndcg_at_k([1, 2], [0.5, np.inf], k=5)
        with pytest.raises(ValueError):
            ndcg_at_k([2000.0, 0.0], [0.5, 0.1], k=5, gain_type="exponential")


class TestMRRAndMAP:
    def test_mrr_analytic(self) -> None:
        assert mrr_at_k([0, 0, 1, 1], [0.9, 0.8, 0.7, 0.6], k=10) == pytest.approx(1.0 / 3.0)
        assert mrr_at_k([0, 0, 1], [0.9, 0.8, 0.7], k=2) == 0.0
        assert mrr_at_k([0, 0, 0], [0.9, 0.8, 0.7], k=10) == 0.0
        # Two tied items: 1 relevant, 1 irrelevant -> E[1/r] = 0.5*(1/1 + 1/2) = 0.75
        assert mrr_at_k([1, 0], [0.5, 0.5], k=2, ignore_ties=False) == pytest.approx(0.75)

    def test_map_analytic(self) -> None:
        # Ranked relevance: [1, 0, 1, 0, 1] -> P@1=1, P@3=2/3, P@5=3/5 -> avg = (1 + 2/3 + 3/5)/3
        y_true = [1, 0, 1, 0, 1]
        y_score = [5, 4, 3, 2, 1]
        expected = (1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 3.0
        assert map_at_k(y_true, y_score, k=10) == pytest.approx(expected, abs=1e-12)
        assert map_at_k([0, 0, 0], [3, 2, 1], k=10) == 0.0
        assert map_at_k([0, 1, 0, 1], [4, 3, 2, 1], k=2) == pytest.approx(0.5 / 2.0)

    def test_grouped_metrics_and_evaluate(self) -> None:
        y_true = np.array([2, 0, 0, 0, 1, 0])
        y_score = np.array([0.9, 0.1, 0.8, 0.7, 0.6, 0.2])
        qids = np.array([1, 1, 2, 2, 3, 3])
        summary = evaluate_ranking_predictions(y_true, y_score, qids, ks=(5, 10))
        assert summary["n_queries"] == 3
        assert summary["n_docs"] == 6
        assert summary["zero_relevant_queries"] == 1
        assert summary["mrr@10"] == pytest.approx(mean_mrr_at_k(y_true, y_score, qids, k=10))
        assert summary["map@10"] == pytest.approx(mean_map_at_k(y_true, y_score, qids, k=10))


class TestDiversityAndFairness:
    def test_ild_analytic(self) -> None:
        orth = np.eye(3)
        assert intra_list_diversity(orth) == pytest.approx(1.0, abs=1e-12)
        identical = np.ones((4, 3))
        assert intra_list_diversity(identical) == pytest.approx(0.0, abs=1e-12)
        assert intra_list_diversity(np.zeros((1, 4))) == 0.0
        assert intra_list_diversity(np.zeros((3, 4))) == pytest.approx(1.0, abs=1e-12)
        sim = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
        # pairwise dists: 0.5, 1.0, 0.5 -> mean = 2/3
        assert intra_list_diversity(sim, is_similarity_matrix=True) == pytest.approx(2.0 / 3.0)

    def test_exposure_gini_monopoly_and_equality(self) -> None:
        # Monopoly: 1 brand gets all exposure out of m=5 brands -> Gini = (5-1)/5 = 0.8
        slates = [["A", "A", "A"]]
        all_brands = ["A", "B", "C", "D", "E"]
        assert exposure_gini(slates, all_brands=all_brands) == pytest.approx(0.8, abs=1e-12)

        # Perfect equality across 4 brands across 4 rotated queries
        rot_slates = [
            ["A", "B", "C", "D"],
            ["B", "C", "D", "A"],
            ["C", "D", "A", "B"],
            ["D", "A", "B", "C"],
        ]
        assert exposure_gini(rot_slates, all_brands=["A", "B", "C", "D"]) == pytest.approx(0.0, abs=1e-12)
        assert exposure_gini([["A"]], all_brands=["A"]) == 0.0

        shares = brand_exposure_shares(rot_slates)
        for v in shares.values():
            assert v == pytest.approx(0.25, abs=1e-12)

        cov = brand_coverage([["A", "B", "A"]], all_brands=all_brands)
        assert cov["unique_brands_shown"] == 2
        assert cov["catalog_coverage"] == pytest.approx(0.4)
        assert cov["mean_unique_brands_per_slate"] == pytest.approx(2.0)
