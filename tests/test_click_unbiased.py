"""Unit tests for PBM click simulation and IPS debiasing utilities."""

from __future__ import annotations

import numpy as np
import pytest

from ltr.click_sim import (
    compute_logged_ranks,
    examination_propensity,
    relevance_probability,
    simulate_pbm_clicks,
    split_disjoint_train_queries,
    train_weak_logging_ranker,
)
from ltr.metrics import assert_zero_query_leakage
from ltr.unbiased import compute_ips_weights, compute_weight_diagnostics


class TestExaminationPropensity:
    def test_exact_values_and_monotonicity(self) -> None:
        ranks = np.array([1, 2, 4, 8, 10])
        np.testing.assert_allclose(examination_propensity(ranks, eta=0.0), np.ones(5))
        np.testing.assert_allclose(
            examination_propensity(ranks, eta=1.0),
            np.array([1.0, 0.5, 0.25, 0.125, 0.1]),
            rtol=1e-12,
        )
        p_15 = examination_propensity(ranks, eta=1.5)
        np.testing.assert_allclose(p_15, np.power(1.0 / ranks, 1.5), rtol=1e-12)
        assert np.all(np.diff(p_15) < 0.0)

    @pytest.mark.parametrize("bad_ranks", [[0, 1, 2], [-1, 2], [1.0, np.nan], [1.0, np.inf]])
    def test_invalid_ranks_raise(self, bad_ranks: list[float]) -> None:
        with pytest.raises(ValueError):
            examination_propensity(bad_ranks, eta=1.0)

    @pytest.mark.parametrize("bad_eta", [-0.1, np.nan, np.inf, True])
    def test_invalid_eta_raises(self, bad_eta: float) -> None:
        with pytest.raises(ValueError):
            examination_propensity([1, 2, 3], eta=bad_eta)

    def test_empty_input(self) -> None:
        out = examination_propensity([], eta=1.0)
        assert out.shape == (0,)
        assert out.dtype == np.float64


class TestRelevanceProbability:
    def test_monotonicity_and_bounds(self) -> None:
        labels = np.array([0, 1, 2, 3, 4], dtype=np.float64)
        probs = relevance_probability(labels, click_noise_neg=0.05, max_label=4.0)
        assert probs[0] == pytest.approx(0.05)
        assert probs[-1] == pytest.approx(1.0)
        assert np.all(np.diff(probs) > 0.0)
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        expected = 0.05 + 0.95 * ((2.0 ** labels - 1.0) / 15.0)
        np.testing.assert_allclose(probs, expected, atol=1e-12)

    def test_labels_above_max_clip_cleanly_without_overflow(self) -> None:
        probs = relevance_probability(np.array([0.0, 4.0, 2000.0]), click_noise_neg=0.1, max_label=4.0)
        np.testing.assert_allclose(probs, np.array([0.1, 1.0, 1.0]), atol=1e-12)

    @pytest.mark.parametrize("bad_noise", [-0.01, 1.0, 1.5, np.nan, True])
    def test_invalid_noise_raises(self, bad_noise: float) -> None:
        with pytest.raises(ValueError):
            relevance_probability([0, 1, 2], click_noise_neg=bad_noise)

    def test_negative_label_raises(self) -> None:
        with pytest.raises(ValueError):
            relevance_probability([0, -1, 2])


class TestComputeLoggedRanksAndWeakPolicy:
    def test_ranks_per_query_non_contiguous_and_tie_break(self) -> None:
        # qid=10 has rows [0, 2, 4] with scores [1.0, 2.0, 1.0] -> ranks [2, 1, 3]
        # qid=20 has rows [1, 3] with scores [5.0, 5.0] -> ranks [1, 2]
        qids = np.array([10, 20, 10, 20, 10])
        scores = np.array([1.0, 5.0, 2.0, 5.0, 1.0])
        ranks = compute_logged_ranks(scores, qids)
        assert ranks.dtype == np.int32
        np.testing.assert_array_equal(ranks, np.array([2, 1, 1, 2, 3], dtype=np.int32))

    def test_weak_logging_ranker_trains_and_predicts(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(200, 6))
        y = np.clip(np.round(2.0 + X[:, 0] + 0.5 * X[:, 1]), 0, 4)
        model = train_weak_logging_ranker(X, y, seed=42)
        preds = model.predict(X)
        assert preds.shape == (200,)
        assert np.unique(preds).size <= 4
        assert np.corrcoef(preds, y)[0, 1] > 0.5

    def test_split_disjoint_train_queries(self) -> None:
        qids = np.repeat(np.arange(20), 5)
        X = np.zeros((100, 3))
        y = np.zeros(100)
        splits = split_disjoint_train_queries(X, y, qids, n_logging=6, n_click_train=10, seed=42)
        assert np.unique(splits["qids_log"]).size == 6
        assert np.unique(splits["qids_click"]).size == 10
        assert_zero_query_leakage(splits["qids_log"], splits["qids_click"])


class TestSimulatePBMClicks:
    def test_click_concentration_increases_with_eta(self) -> None:
        rng = np.random.default_rng(123)
        n_queries = 40
        docs_per_q = 30
        qids = np.repeat(np.arange(n_queries), docs_per_q)
        y_true = rng.integers(0, 5, size=n_queries * docs_per_q).astype(np.float64)
        logging_scores = rng.normal(size=n_queries * docs_per_q)

        shares_top5 = []
        for eta in (0.5, 1.0, 1.5):
            sim = simulate_pbm_clicks(
                y_true=y_true,
                logging_scores=logging_scores,
                qids=qids,
                eta=eta,
                click_noise_neg=0.05,
                n_sessions=40,
                seed=42,
            )
            assert sim["click_counts"].dtype == np.int32
            assert sim["binary_clicks"].dtype == np.int8
            assert sim["logged_ranks"].dtype == np.int32
            assert sim["true_propensities"].dtype == np.float64
            assert sim["n_sessions"] == 40
            assert sim["eta"] == eta
            assert set(sim["stats"]["rank_histogram_1_to_30"].keys()) == {str(i) for i in range(1, 31)}
            shares_top5.append(sim["stats"]["pct_clicks_top5"])

        assert shares_top5[2] > shares_top5[1] > shares_top5[0]

    def test_monte_carlo_ips_unbiasedness(self) -> None:
        y_true = np.array([0, 1, 2, 3, 4, 0, 2, 4], dtype=np.float64)
        logging_scores = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=np.float64)
        qids = np.zeros(8, dtype=np.int64)
        n_sessions = 10_000

        sim = simulate_pbm_clicks(
            y_true=y_true,
            logging_scores=logging_scores,
            qids=qids,
            eta=1.0,
            click_noise_neg=0.05,
            n_sessions=n_sessions,
            seed=2026,
        )
        ips_est = sim["click_counts"] / (n_sessions * sim["true_propensities"])
        true_rel = relevance_probability(y_true, click_noise_neg=0.05, max_label=4.0)
        np.testing.assert_allclose(ips_est, true_rel, atol=0.03)

    def test_empty_and_invalid_sessions(self) -> None:
        empty = simulate_pbm_clicks([], [], [], eta=1.0, n_sessions=10, seed=42)
        assert empty["click_counts"].size == 0
        assert empty["stats"]["total_clicks"] == 0
        assert empty["stats"]["ctr"] == 0.0
        assert empty["stats"]["pos_click_rate_vs_neg_click_rate"]["ratio"] is None

        with pytest.raises(ValueError):
            simulate_pbm_clicks([1.0], [0.5], [1], eta=1.0, n_sessions=0)
        with pytest.raises(ValueError):
            simulate_pbm_clicks([1.0], [0.5], [1], eta=1.0, n_sessions=True)


class TestComputeIPSWeights:
    def test_unclipped_and_clipped_bounds(self) -> None:
        props = np.array([1.0, 0.5, 0.1, 0.02, 0.005])
        unclipped = compute_ips_weights(props, clip_tau=None)
        np.testing.assert_allclose(unclipped, np.array([1.0, 2.0, 10.0, 50.0, 200.0]))

        clipped = compute_ips_weights(props, clip_tau=0.05)
        np.testing.assert_allclose(clipped, np.array([1.0, 2.0, 10.0, 20.0, 20.0]))
        assert float(np.max(clipped)) <= 20.0 + 1e-12

    @pytest.mark.parametrize("bad_props", [[0.0, 0.5], [-0.1, 0.5], [np.nan, 0.5], [np.inf, 0.5]])
    def test_invalid_propensities_raise(self, bad_props: list[float]) -> None:
        with pytest.raises(ValueError):
            compute_ips_weights(bad_props)

    @pytest.mark.parametrize("bad_tau", [0.0, -0.05, 1.01, np.nan, np.inf, True])
    def test_invalid_clip_tau_raises(self, bad_tau: float) -> None:
        with pytest.raises(ValueError):
            compute_ips_weights([0.5, 0.2], clip_tau=bad_tau)
        with pytest.raises(ValueError):
            compute_ips_weights([], clip_tau=bad_tau)


class TestComputeWeightDiagnostics:
    def test_uniform_weights_exact_ess(self) -> None:
        weights = np.array([2.5, 2.5, 2.5, 99.0])  # last doc has 0 clicks
        clicks = np.array([3, 1, 6, 0])
        diag = compute_weight_diagnostics(weights, clicks)
        assert diag["total_clicks"] == 10
        assert diag["n_clicked_docs"] == 3
        assert diag["ess"] == pytest.approx(10.0, rel=1e-12)
        assert diag["ess_ratio"] == pytest.approx(1.0, rel=1e-12)
        assert diag["mean_weight"] == pytest.approx(2.5, rel=1e-12)
        assert diag["weight_std"] == pytest.approx(0.0, abs=1e-12)
        assert diag["max_weight"] == pytest.approx(2.5)
        assert diag["p95_weight"] == pytest.approx(2.5)
        assert diag["p99_weight"] == pytest.approx(2.5)

    def test_skewed_weights_collapse_ess(self) -> None:
        weights = np.array([1.0, 1.0, 1.0, 100.0])
        clicks = np.array([10, 10, 10, 1])  # 1 tail click dominates sum(w^2)
        diag = compute_weight_diagnostics(weights, clicks)
        expected_ess = (130.0 ** 2) / (30.0 * 1.0 + 10_000.0)
        assert diag["total_clicks"] == 31
        assert diag["ess"] == pytest.approx(expected_ess, rel=1e-12)
        assert diag["ess_ratio"] < 0.1
        assert diag["max_weight"] == pytest.approx(100.0)
        assert diag["p99_weight"] == pytest.approx(100.0)

    def test_zero_clicks_returns_zeros(self) -> None:
        diag = compute_weight_diagnostics([1.0, 5.0], [0, 0])
        assert diag["total_clicks"] == 0
        assert diag["ess"] == 0.0
        assert diag["ess_ratio"] == 0.0
        assert diag["max_weight"] == 0.0
