"""Unit and numerical verification tests for from-scratch LambdaMART."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from ltr.lambdamart import (
    FromScratchLambdaMART,
    PointwiseMSERanker,
    compute_query_lambdas,
)
from ltr.metrics import mean_ndcg_at_k


def _brute_force_delta_ndcg(
    y: np.ndarray, scores: np.ndarray, truncation_k: int | None = None
) -> np.ndarray:
    """Reference O(n^3 log n) brute-force swap |delta NDCG_ij| via full re-sorting."""
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n = y_arr.size
    gains = (2.0 ** y_arr) - 1.0
    k_eff = n if truncation_k is None else min(truncation_k, n)
    ideal_disc = 1.0 / np.log2(np.arange(1, k_eff + 1, dtype=np.float64) + 1.0)
    idcg = float(np.sum(np.sort(gains)[::-1][:k_eff] * ideal_disc))
    if idcg <= 0.0:
        return np.zeros((n, n), dtype=np.float64)

    order = np.argsort(-s_arr, kind="mergesort")
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n, dtype=np.int64)

    def _ndcg_for_order(ord_idx: np.ndarray) -> float:
        top = ord_idx[:k_eff]
        return float(np.sum(gains[top] * ideal_disc) / idcg)

    base_ndcg = _ndcg_for_order(order)
    delta = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            swapped = order.copy()
            swapped[pos[i]], swapped[pos[j]] = swapped[pos[j]], swapped[pos[i]]
            delta[i, j] = abs(_ndcg_for_order(swapped) - base_ndcg)
    return delta


def _pairwise_loss_fixed_weights(
    scores: np.ndarray,
    active_mask: np.ndarray,
    fixed_weights: np.ndarray,
    sigma: float,
) -> float:
    """Explicit pairwise logistic cross-entropy loss with fixed pair weights."""
    total = 0.0
    n = scores.size
    for i in range(n):
        for j in range(n):
            if active_mask[i, j]:
                # -log(expit(sigma * (s_i - s_j))) = logaddexp(0, -sigma * (s_i - s_j))
                total += fixed_weights[i, j] * np.logaddexp(0.0, -sigma * (scores[i] - scores[j]))
    return float(total)


def _make_synthetic_ranking_data(
    n_queries: int = 40,
    docs_per_query: int = 20,
    n_features: int = 8,
    seed: int = 42,
    nan_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_queries * docs_per_query
    X = rng.normal(size=(n, n_features))
    true_w = rng.normal(size=n_features)
    latent = X @ true_w + 0.15 * rng.normal(size=n)
    qids = np.repeat(np.arange(n_queries, dtype=np.int64) * 3 + 7, docs_per_query)
    y = np.zeros(n, dtype=np.float64)
    for q in range(n_queries):
        sl = slice(q * docs_per_query, (q + 1) * docs_per_query)
        edges = np.quantile(latent[sl], [0.35, 0.60, 0.80, 0.92])
        y[sl] = np.digitize(latent[sl], edges).astype(np.float64)
    if nan_fraction > 0.0:
        nan_mask = rng.random(X.shape) < nan_fraction
        X = X.copy()
        X[nan_mask] = np.nan
    return X, y, qids


class TestDeltaNDCGAndGradients:
    @pytest.mark.parametrize("truncation_k", [None, 3, 5])
    def test_vectorized_delta_ndcg_matches_brute_force(self, truncation_k: int | None) -> None:
        rng = np.random.default_rng(101)
        y = np.array([4.0, 2.0, 0.0, 3.0, 1.0, 0.0, 2.0, 4.0])
        # Include ties to verify mergesort rank consistency.
        scores = rng.normal(size=y.size)
        scores[2] = scores[5]
        sigma = 1.0

        delta_bf = _brute_force_delta_ndcg(y, scores, truncation_k=truncation_k)
        mask = y[:, None] > y[None, :]
        rho = expit(-sigma * (scores[:, None] - scores[None, :]))
        lam_bf = np.where(mask, -sigma * rho * delta_bf, 0.0)
        h_bf = np.where(mask, (sigma ** 2) * rho * (1.0 - rho) * delta_bf, 0.0)
        expected_g = np.sum(lam_bf, axis=1) - np.sum(lam_bf, axis=0)
        expected_h = np.sum(h_bf, axis=1) + np.sum(h_bf, axis=0)

        got_g, got_h = compute_query_lambdas(
            y, scores, sigma=sigma, truncation_k=truncation_k
        )
        np.testing.assert_allclose(got_g, expected_g, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(got_h, expected_h, atol=1e-12, rtol=1e-12)
        assert float(np.sum(got_g)) == pytest.approx(0.0, abs=1e-12)

    @pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize("use_ips", [False, True])
    @pytest.mark.parametrize("truncation_k", [None, 3])
    def test_central_finite_difference_grad_and_hess(
        self, sigma: float, use_ips: bool, truncation_k: int | None
    ) -> None:
        # Distinct well-separated scores ensure finite-diff perturbations do not cross rank boundaries.
        y = np.array([4.0, 0.0, 3.0, 1.0, 2.0, 0.0])
        scores = np.array([0.8, -0.9, 0.3, 1.4, -0.2, 0.55])
        ips = np.array([1.2, 2.5, 3.1, 0.7, 1.8, 4.0]) if use_ips else None

        delta_bf = _brute_force_delta_ndcg(y, scores, truncation_k=truncation_k)
        mask = y[:, None] > y[None, :]
        pair_w = delta_bf if ips is None else (ips[:, None] * delta_bf)

        got_g, got_h = compute_query_lambdas(
            y, scores, sigma=sigma, ips_weights=ips, truncation_k=truncation_k
        )

        eps_g = 1e-6
        eps_h = 1e-4
        base_loss = _pairwise_loss_fixed_weights(scores, mask, pair_w, sigma)
        fd_g = np.zeros_like(scores)
        fd_h = np.zeros_like(scores)
        for i in range(scores.size):
            s_plus = scores.copy()
            s_minus = scores.copy()
            s_plus[i] += eps_g
            s_minus[i] -= eps_g
            l_plus = _pairwise_loss_fixed_weights(s_plus, mask, pair_w, sigma)
            l_minus = _pairwise_loss_fixed_weights(s_minus, mask, pair_w, sigma)
            fd_g[i] = (l_plus - l_minus) / (2.0 * eps_g)

            s_plus_h = scores.copy()
            s_minus_h = scores.copy()
            s_plus_h[i] += eps_h
            s_minus_h[i] -= eps_h
            l_plus_h = _pairwise_loss_fixed_weights(s_plus_h, mask, pair_w, sigma)
            l_minus_h = _pairwise_loss_fixed_weights(s_minus_h, mask, pair_w, sigma)
            fd_h[i] = (l_plus_h - 2.0 * base_loss + l_minus_h) / (eps_h ** 2)

        np.testing.assert_allclose(got_g, fd_g, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got_h, fd_h, atol=1e-4, rtol=1e-4)

    def test_pair_weights_matrix_and_custom_mask_finite_diff(self) -> None:
        y = np.array([1.0, 1.0, 0.0, 1.0])
        scores = np.array([0.4, -0.3, 0.1, 0.9])
        sigma = 1.3
        # Symmetric overlapping session pairs where both (0, 1) and (1, 0) are active.
        custom_mask = np.array(
            [
                [False, True, True, False],
                [True, False, True, False],
                [False, False, False, False],
                [True, False, True, False],
            ]
        )
        pwm = np.array(
            [
                [0.0, 0.4, 1.5, 0.0],
                [0.9, 0.0, 0.6, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.3, 0.0, 2.0, 0.0],
            ]
        )
        got_g, got_h = compute_query_lambdas(
            y,
            scores,
            sigma=sigma,
            pair_weights_matrix=pwm,
            custom_pair_mask=custom_mask,
            use_delta_ndcg=False,
        )
        eps = 1e-5
        base = _pairwise_loss_fixed_weights(scores, custom_mask, pwm, sigma)
        fd_g = np.zeros_like(scores)
        fd_h = np.zeros_like(scores)
        for i in range(scores.size):
            sp, sm = scores.copy(), scores.copy()
            sp[i] += eps
            sm[i] -= eps
            lp = _pairwise_loss_fixed_weights(sp, custom_mask, pwm, sigma)
            lm = _pairwise_loss_fixed_weights(sm, custom_mask, pwm, sigma)
            fd_g[i] = (lp - lm) / (2.0 * eps)
            fd_h[i] = (lp - 2.0 * base + lm) / (eps ** 2)

        np.testing.assert_allclose(got_g, fd_g, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(got_h, fd_h, atol=1e-4, rtol=1e-4)

    def test_pair_weights_matrix_overrides_ips_and_intersects_y_order(self) -> None:
        y = np.array([3.0, 1.0, 0.0])
        scores = np.array([0.1, 0.2, 0.3])
        # Entry (2, 0) has y_2 < y_0 so must be ignored without custom_pair_mask.
        pwm = np.array(
            [
                [0.0, 0.0, 2.5],
                [0.0, 0.0, 0.0],
                [9.0, 0.0, 0.0],
            ]
        )
        g_pwm, h_pwm = compute_query_lambdas(
            y,
            scores,
            ips_weights=np.array([100.0, 100.0, 100.0]),
            pair_weights_matrix=pwm,
        )
        g_only_02, h_only_02 = compute_query_lambdas(
            y,
            scores,
            pair_weights_matrix=np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )
        np.testing.assert_allclose(g_pwm, g_only_02, atol=1e-12)
        np.testing.assert_allclose(h_pwm, h_only_02, atol=1e-12)
        assert g_pwm[1] == 0.0
        assert h_pwm[1] == 0.0

    def test_edge_cases_zero_idcg_equal_labels_single_and_empty(self) -> None:
        # All zero labels -> IDCG == 0
        g0, h0 = compute_query_lambdas(np.zeros(5), np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        np.testing.assert_array_equal(g0, np.zeros(5))
        np.testing.assert_array_equal(h0, np.zeros(5))

        # Equal positive relevance labels -> no valid pairs
        ge, he = compute_query_lambdas(np.full(4, 3.0), np.array([0.1, 0.9, -0.5, 0.2]))
        np.testing.assert_array_equal(ge, np.zeros(4))
        np.testing.assert_array_equal(he, np.zeros(4))

        # Single-doc query
        gs, hs = compute_query_lambdas(np.array([4.0]), np.array([0.5]))
        np.testing.assert_array_equal(gs, np.zeros(1))
        np.testing.assert_array_equal(hs, np.zeros(1))

        # Empty query
        g_empty, h_empty = compute_query_lambdas(np.array([]), np.array([]))
        assert g_empty.shape == (0,)
        assert h_empty.shape == (0,)

    @pytest.mark.parametrize(
        "scores,sigma",
        [
            (np.array([1e6, -1e6, 0.0, 1e6]), 1.0),
            (np.array([-1e300, 1e300, 0.0, 1e100]), 1.0),
            (np.array([1.0, 0.5, -0.5, 0.0]), 1e-6),
            (np.array([1.0, 0.5, -0.5, 0.0]), 1e3),
            (np.array([1.0, 0.5, -0.5, 0.0]), 1e6),
            (np.array([1.0, 1.0, -0.5, 0.0]), 1e200),
            (np.array([1e6, -1e6, 5e5, -5e5]), 1e6),
        ],
    )
    def test_extreme_scores_and_sigma_no_nan_inf(
        self, scores: np.ndarray, sigma: float
    ) -> None:
        y = np.array([4.0, 0.0, 2.0, 1.0])
        g, h = compute_query_lambdas(y, scores, sigma=sigma)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        assert np.all(h >= 0.0)

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, 2.0]), np.array([0.5]))
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([-1.0, 2.0]), np.array([0.5, 0.1]))
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, np.nan]), np.array([0.5, 0.1]))
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, 0.0]), np.array([0.5, np.inf]))
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, 0.0]), np.array([0.5, 0.1]), sigma=0.0)
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, 0.0]), np.array([0.5, 0.1]), sigma=-1.0)
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1001.0, 0.0]), np.array([0.5, 0.1]))
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([1.0, 0.0]), np.array([0.5, 0.1]), truncation_k=0)
        with pytest.raises(ValueError):
            compute_query_lambdas(
                np.array([1.0, 0.0]),
                np.array([0.5, 0.1]),
                ips_weights=np.array([-0.1, 1.0]),
            )
        with pytest.raises(ValueError):
            compute_query_lambdas(
                np.array([1.0, 0.0]),
                np.array([0.5, 0.1]),
                pair_weights_matrix=np.ones((3, 3)),
            )


class TestFromScratchLambdaMART:
    def test_improves_ndcg_on_synthetic_data(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=50, docs_per_query=20, seed=42)
        train_mask = qids < qids[35 * 20]
        val_mask = ~train_mask

        baseline_ndcg = mean_ndcg_at_k(y[val_mask], np.zeros(np.sum(val_mask)), qids[val_mask], k=10)
        model = FromScratchLambdaMART(
            n_estimators=25,
            learning_rate=0.15,
            max_depth=4,
            min_samples_leaf=8,
            seed=42,
        )
        model.fit(
            X[train_mask],
            y[train_mask],
            qids[train_mask],
            eval_set=(X[val_mask], y[val_mask], qids[val_mask]),
        )
        preds = model.predict(X[val_mask])
        val_ndcg = mean_ndcg_at_k(y[val_mask], preds, qids[val_mask], k=10)

        assert val_ndcg > baseline_ndcg + 0.15
        assert len(model.history_) == 25
        assert "val_ndcg@10" in model.history_[0]
        assert model.history_[-1]["train_ndcg@10"] > model.history_[0]["train_ndcg@10"]
        assert model.train_time_s_ > 0.0
        assert model.grad_diagnostics_["n_trees_fit"] == 25
        assert model.grad_diagnostics_["n_iterations_skipped"] == 0

    def test_unsorted_non_contiguous_qids_and_row_alignment(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=20, docs_per_query=15, seed=7)
        rng = np.random.default_rng(99)

        m_sorted = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=5, seed=42)
        m_sorted.fit(X, y, qids)
        p_sorted = m_sorted.predict(X)

        # 1. Permute query order while preserving within-query order -> mergesort tie ranks match
        # identically, proving exact invariance to query order & exact row alignment.
        unique_q = np.unique(qids)
        q_perm = rng.permutation(unique_q)
        block_perm = np.concatenate([np.flatnonzero(qids == q) for q in q_perm])
        inv_block = np.empty_like(block_perm)
        inv_block[block_perm] = np.arange(block_perm.size)

        m_block = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=5, seed=42)
        m_block.fit(X[block_perm], y[block_perm], qids[block_perm])
        p_block_aligned = m_block.predict(X[block_perm])[inv_block]
        np.testing.assert_allclose(p_block_aligned, p_sorted, atol=1e-12, rtol=1e-12)

        # 2. Fully interleaved non-contiguous rows (breaks query contiguity and initial zero-score
        # tie order inside each query): verify exact predict row alignment, zero cross-query
        # gradient leakage, and comparable ranking quality.
        perm = rng.permutation(y.size)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(perm.size)

        m_perm = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=5, seed=42)
        m_perm.fit(X[perm], y[perm], qids[perm])
        np.testing.assert_array_equal(m_perm.predict(X[perm])[inv_perm], m_perm.predict(X))

        ndcg_sorted = mean_ndcg_at_k(y, p_sorted, qids, k=10)
        ndcg_perm = mean_ndcg_at_k(y, m_perm.predict(X), qids, k=10)
        baseline = mean_ndcg_at_k(y, np.zeros_like(y), qids, k=10)
        assert ndcg_perm > baseline + 0.10
        assert abs(ndcg_sorted - ndcg_perm) < 0.05

        # Verify Newton leaf update on interleaved data matches exact per-query isolated grads.
        m_one = FromScratchLambdaMART(
            n_estimators=1, max_depth=2, min_samples_leaf=4, reg_lambda=1.0, seed=42
        )
        m_one.fit(X[perm], y[perm], qids[perm])
        grads_iso = np.zeros(y.size, dtype=np.float64)
        hess_iso = np.zeros(y.size, dtype=np.float64)
        for q in unique_q:
            idx = np.flatnonzero(qids[perm] == q)
            gq, hq = compute_query_lambdas(y[perm][idx], np.zeros(idx.size))
            grads_iso[idx] = gq
            hess_iso[idx] = hq
        leaf_ids = m_one.trees_[0].apply(X[perm])
        for leaf in np.unique(leaf_ids):
            mask_l = leaf_ids == leaf
            exp_step = float(
                np.clip(
                    -np.sum(grads_iso[mask_l]) / (np.sum(hess_iso[mask_l]) + 1.0),
                    -10.0,
                    10.0,
                )
            )
            assert m_one.trees_[0].tree_.value[leaf, 0, 0] == pytest.approx(exp_step, abs=1e-12)

    def test_bitwise_deterministic_under_seed(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=15, docs_per_query=12, seed=11)
        m1 = FromScratchLambdaMART(n_estimators=12, max_depth=3, min_samples_leaf=5, seed=42)
        m2 = FromScratchLambdaMART(n_estimators=12, max_depth=3, min_samples_leaf=5, seed=42)
        p1 = m1.fit(X, y, qids).predict(X)
        p2 = m2.fit(X, y, qids).predict(X)
        np.testing.assert_array_equal(p1, p2)

    def test_handles_nan_features_and_rejects_inf(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(
            n_queries=25, docs_per_query=15, seed=21, nan_fraction=0.10
        )
        model = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=5, seed=42)
        model.fit(X, y, qids)
        preds = model.predict(X)
        assert preds.shape == (y.size,)
        assert np.all(np.isfinite(preds))

        X_inf = X.copy()
        X_inf[0, 0] = np.inf
        with pytest.raises(ValueError, match="Inf"):
            model.fit(X_inf, y, qids)
        with pytest.raises(ValueError, match="Inf"):
            model.predict(X_inf)

    def test_newton_leaf_update_matches_manual_formula(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=6, docs_per_query=8, seed=5)
        reg_lambda = 2.5
        max_leaf_step = 0.25
        model = FromScratchLambdaMART(
            n_estimators=1,
            learning_rate=0.2,
            max_depth=2,
            min_samples_leaf=4,
            sigma=1.2,
            reg_lambda=reg_lambda,
            max_leaf_step=max_leaf_step,
            seed=42,
        )
        model.fit(X, y, qids)

        grads = np.zeros_like(y)
        hess = np.zeros_like(y)
        for q in np.unique(qids):
            idx = np.flatnonzero(qids == q)
            gq, hq = compute_query_lambdas(y[idx], np.zeros(idx.size), sigma=1.2)
            grads[idx] = gq
            hess[idx] = hq

        tree = model.trees_[0]
        leaf_ids = tree.apply(X)
        for leaf in np.unique(leaf_ids):
            in_leaf = leaf_ids == leaf
            expected = -np.sum(grads[in_leaf]) / (np.sum(hess[in_leaf]) + reg_lambda)
            expected = float(np.clip(expected, -max_leaf_step, max_leaf_step))
            assert tree.tree_.value[leaf, 0, 0] == pytest.approx(expected, abs=1e-12)

    def test_degenerate_all_zero_labels_skips_cleanly(self) -> None:
        X, _, qids = _make_synthetic_ranking_data(n_queries=5, docs_per_query=6, seed=3)
        y_zero = np.zeros(X.shape[0], dtype=np.float64)
        model = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=2, seed=42)
        model.fit(X, y_zero, qids)
        assert len(model.trees_) == 0
        assert model.grad_diagnostics_["n_iterations_skipped"] == 1
        np.testing.assert_array_equal(model.predict(X), np.zeros(X.shape[0]))

    def test_single_session_click_counts_matches_ips_mode(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=15, docs_per_query=10, seed=13)
        clicks = (y >= 3.0).astype(np.float64)
        ips = np.linspace(1.0, 4.0, y.size)

        m_ips = FromScratchLambdaMART(n_estimators=8, max_depth=3, min_samples_leaf=4, seed=42)
        p_ips = m_ips.fit(X, clicks, qids, ips_weights=ips).predict(X)

        m_sess = FromScratchLambdaMART(n_estimators=8, max_depth=3, min_samples_leaf=4, seed=42)
        p_sess = m_sess.fit(
            X, clicks, qids, ips_weights=ips, click_counts=clicks, n_sessions=1
        ).predict(X)

        np.testing.assert_allclose(p_sess, p_ips, atol=1e-12, rtol=1e-12)

    def test_multi_session_click_counts_trains_and_improves_ndcg(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=35, docs_per_query=15, seed=31)
        rng = np.random.default_rng(31)
        n_sessions = 10
        click_prob = np.clip(0.05 + 0.18 * y, 0.0, 0.95)
        click_counts = rng.binomial(n=n_sessions, p=click_prob).astype(np.float64)
        ips = np.ones(y.size, dtype=np.float64) * 1.5

        model = FromScratchLambdaMART(n_estimators=15, max_depth=3, min_samples_leaf=6, seed=42)
        model.fit(
            X,
            (click_counts > 0).astype(np.float64),
            qids,
            ips_weights=ips,
            click_counts=click_counts,
            n_sessions=n_sessions,
        )
        preds = model.predict(X)
        assert np.all(np.isfinite(preds))
        assert mean_ndcg_at_k(y, preds, qids, k=10) > mean_ndcg_at_k(y, np.zeros_like(y), qids, k=10)

    def test_unfitted_and_mismatch_errors(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(n_queries=4, docs_per_query=6, seed=1)
        model = FromScratchLambdaMART()
        with pytest.raises(RuntimeError, match="not fitted"):
            model.predict(X)
        with pytest.raises(ValueError):
            model.fit(X, y, qids, click_counts=y)
        model.fit(X, y, qids)
        with pytest.raises(ValueError, match="Feature count mismatch"):
            model.predict(X[:, :-1])


class TestPointwiseMSERanker:
    def test_runs_deterministically_and_handles_nan(self) -> None:
        X, y, qids = _make_synthetic_ranking_data(
            n_queries=30, docs_per_query=15, seed=42, nan_fraction=0.05
        )
        r1 = PointwiseMSERanker(n_estimators=20, max_depth=3, min_samples_leaf=5, seed=42)
        r2 = PointwiseMSERanker(n_estimators=20, max_depth=3, min_samples_leaf=5, seed=42)
        p1 = r1.fit(X, y, qids).predict(X)
        p2 = r2.fit(X, y, qids).predict(X)

        np.testing.assert_array_equal(p1, p2)
        assert r1.train_time_s_ > 0.0
        assert mean_ndcg_at_k(y, p1, qids, k=10) > mean_ndcg_at_k(y, np.zeros_like(y), qids, k=10)

        with pytest.raises(RuntimeError, match="not fitted"):
            PointwiseMSERanker().predict(X)
        X_inf = X.copy()
        X_inf[0, 0] = -np.inf
        with pytest.raises(ValueError, match="Inf"):
            r1.predict(X_inf)
