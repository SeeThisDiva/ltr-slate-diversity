"""Adversarial stress & numerical torture tests for LambdaMART, PBM click_sim, and IPS."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from ltr.click_sim import (
    compute_logged_ranks,
    examination_propensity,
    relevance_probability,
    simulate_pbm_clicks,
    split_disjoint_train_queries,
    train_weak_logging_ranker,
)
from ltr.lambdamart import (
    FromScratchLambdaMART,
    PointwiseMSERanker,
    compute_query_lambdas,
)
from ltr.metrics import mean_ndcg_at_k
from ltr.unbiased import compute_ips_weights, compute_weight_diagnostics


def _brute_force_delta_ndcg(
    y: np.ndarray, scores: np.ndarray, truncation_k: int | None = None
) -> np.ndarray:
    """Reference brute-force swap |delta NDCG_ij| via full re-sorting."""
    y_arr = np.asarray(y, dtype=np.float64)
    s_arr = np.asarray(scores, dtype=np.float64)
    n = y_arr.size
    gains = np.expm1(y_arr * np.log(2.0))
    k_eff = n if truncation_k is None else min(truncation_k, n)
    ideal_disc = 1.0 / np.log2(np.arange(1, k_eff + 1, dtype=np.float64) + 1.0)
    idcg = float(np.sum(np.sort(gains)[::-1][:k_eff] * ideal_disc))
    if idcg <= 0.0:
        return np.zeros((n, n), dtype=np.float64)

    order = np.argsort(-s_arr, kind="mergesort")
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n, dtype=np.int64)

    def _ndcg(ord_idx: np.ndarray) -> float:
        return float(np.sum(gains[ord_idx[:k_eff]] * ideal_disc) / idcg)

    base = _ndcg(order)
    delta = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            swapped = order.copy()
            swapped[pos[i]], swapped[pos[j]] = swapped[pos[j]], swapped[pos[i]]
            delta[i, j] = abs(_ndcg(swapped) - base)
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
                total += fixed_weights[i, j] * float(
                    np.logaddexp(0.0, -sigma * (scores[i] - scores[j]))
                )
    return float(total)


def _central_fd_grad_hess(
    scores: np.ndarray,
    active_mask: np.ndarray,
    fixed_weights: np.ndarray,
    sigma: float,
    eps_g: float = 1e-6,
    eps_h: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    base_loss = _pairwise_loss_fixed_weights(scores, active_mask, fixed_weights, sigma)
    fd_g = np.zeros_like(scores, dtype=np.float64)
    fd_h = np.zeros_like(scores, dtype=np.float64)
    for i in range(scores.size):
        sp, sm = scores.copy(), scores.copy()
        sp[i] += eps_g
        sm[i] -= eps_g
        lp = _pairwise_loss_fixed_weights(sp, active_mask, fixed_weights, sigma)
        lm = _pairwise_loss_fixed_weights(sm, active_mask, fixed_weights, sigma)
        fd_g[i] = (lp - lm) / (2.0 * eps_g)

        sph, smh = scores.copy(), scores.copy()
        sph[i] += eps_h
        smh[i] -= eps_h
        lph = _pairwise_loss_fixed_weights(sph, active_mask, fixed_weights, sigma)
        lmh = _pairwise_loss_fixed_weights(smh, active_mask, fixed_weights, sigma)
        fd_h[i] = (lph - 2.0 * base_loss + lmh) / (eps_h ** 2)
    return fd_g, fd_h


def _make_synthetic_data(
    n_queries: int = 20,
    docs_per_query: int = 12,
    n_features: int = 6,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = n_queries * docs_per_query
    X = rng.normal(size=(n, n_features))
    w = rng.normal(size=n_features)
    latent = X @ w + 0.1 * rng.normal(size=n)
    qids = np.repeat(np.arange(n_queries, dtype=np.int64) * 5 + 3, docs_per_query)
    y = np.zeros(n, dtype=np.float64)
    for q in range(n_queries):
        sl = slice(q * docs_per_query, (q + 1) * docs_per_query)
        edges = np.quantile(latent[sl], [0.35, 0.65, 0.85])
        y[sl] = np.digitize(latent[sl], edges).astype(np.float64)
    return X, y, qids


def _build_random_fd_configs() -> list[dict]:
    rng = np.random.default_rng(20261230)
    configs: list[dict] = []
    trunc_choices: list[int | None] = [None, 3, 5, 10]
    sigma_choices = [0.05, 0.1, 0.3, 0.7, 1.0, 2.0, 3.5, 5.0]
    modes = ["unweighted", "ips", "pwm_default_mask", "pwm_custom_mask", "no_delta"]

    for idx in range(30):
        n = int(rng.integers(2, 21))
        label_kind = idx % 4
        if label_kind == 0:
            y = rng.integers(0, 5, size=n).astype(np.float64)
        elif label_kind == 1:
            y = np.round(rng.uniform(0.0, 4.0, size=n), 2)
        elif label_kind == 2:
            # Force label ties
            pool = np.array([0.0, 0.5, 1.0, 2.5, 2.5])
            y = rng.choice(pool, size=n)
        else:
            y = rng.integers(0, 2, size=n).astype(np.float64)

        # Ensure at least one pair with y_i > y_j for most configs
        if np.all(y == y[0]):
            y[0] = y[0] + 1.0

        # Distinct scores with minimum gap >= 0.05 so FD never crosses rank ties
        base = rng.permutation(n).astype(np.float64) * 0.12
        scores = base + rng.uniform(-0.02, 0.02, size=n) - np.mean(base)

        sigma = float(sigma_choices[idx % len(sigma_choices)])
        truncation_k = trunc_choices[(idx // 2) % len(trunc_choices)]
        mode = modes[idx % len(modes)]

        ips = None
        pwm = None
        custom_mask = None
        use_delta_ndcg = True

        if mode == "ips":
            ips = rng.uniform(0.1, 5.0, size=n)
            if n >= 3:
                ips[int(rng.integers(0, n))] = 0.0  # test zero IPS weight masking
        elif mode == "pwm_default_mask":
            pwm = rng.uniform(0.0, 3.0, size=(n, n))
            pwm[rng.random((n, n)) < 0.3] = 0.0
        elif mode == "pwm_custom_mask":
            pwm = rng.uniform(0.0, 3.0, size=(n, n))
            custom_mask = rng.random((n, n)) < 0.35
            np.fill_diagonal(custom_mask, False)
            use_delta_ndcg = bool(idx % 2 == 0)
        elif mode == "no_delta":
            use_delta_ndcg = False
            if idx % 2 == 0:
                ips = rng.uniform(0.2, 4.0, size=n)

        configs.append(
            {
                "id": f"cfg_{idx:02d}_{mode}_n{n}_s{sigma}_k{truncation_k}",
                "y": y,
                "scores": scores,
                "sigma": sigma,
                "truncation_k": truncation_k,
                "ips_weights": ips,
                "pair_weights_matrix": pwm,
                "custom_pair_mask": custom_mask,
                "use_delta_ndcg": use_delta_ndcg,
            }
        )
    return configs


_FD_CONFIGS = _build_random_fd_configs()


class TestComputeQueryLambdasFiniteDiffTorture:
    @pytest.mark.parametrize("cfg", _FD_CONFIGS, ids=[c["id"] for c in _FD_CONFIGS])
    def test_randomized_central_finite_diff_30_configs(self, cfg: dict) -> None:
        y = cfg["y"]
        scores = cfg["scores"]
        sigma = cfg["sigma"]
        truncation_k = cfg["truncation_k"]
        ips = cfg["ips_weights"]
        pwm = cfg["pair_weights_matrix"]
        custom_mask = cfg["custom_pair_mask"]
        use_delta_ndcg = cfg["use_delta_ndcg"]

        got_g, got_h = compute_query_lambdas(
            y,
            scores,
            sigma=sigma,
            ips_weights=ips,
            pair_weights_matrix=pwm,
            truncation_k=truncation_k,
            custom_pair_mask=custom_mask,
            use_delta_ndcg=use_delta_ndcg,
        )

        if custom_mask is not None:
            mask = custom_mask.copy()
            np.fill_diagonal(mask, False)
        else:
            mask = y[:, None] > y[None, :]

        n = y.size
        if pwm is not None:
            pair_w = pwm
            mask = mask & (pair_w != 0.0)
        elif ips is not None:
            pair_w = np.broadcast_to(ips[:, None], (n, n))
            mask = mask & (pair_w != 0.0)
        else:
            pair_w = np.ones((n, n), dtype=np.float64)

        if use_delta_ndcg:
            delta_bf = _brute_force_delta_ndcg(y, scores, truncation_k=truncation_k)
            fixed_w = pair_w * delta_bf
        else:
            fixed_w = pair_w

        fd_g, fd_h = _central_fd_grad_hess(
            scores, mask, fixed_w, sigma=sigma, eps_g=1e-6, eps_h=1e-4
        )

        assert np.all(np.isfinite(got_g))
        assert np.all(np.isfinite(got_h))
        assert np.all(got_h >= 0.0)
        # Conservation law: sum of pairwise gradients across docs must be zero
        scale = max(1.0, float(np.sum(np.abs(got_g))))
        assert float(np.sum(got_g)) == pytest.approx(0.0, abs=1e-11 * scale)
        np.testing.assert_allclose(got_g, fd_g, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(got_h, fd_h, atol=1e-4, rtol=1e-3)

    def test_exact_tied_scores_fixed_weight_fd_and_mergesort_discontinuity(self) -> None:
        # All exact ties s_i == s_j
        y = np.array([4.0, 0.0, 2.0, 0.0])
        scores = np.array([0.5, 0.5, 0.5, 0.5])
        sigma = 1.7

        got_g, got_h = compute_query_lambdas(y, scores, sigma=sigma)
        delta_bf = _brute_force_delta_ndcg(y, scores)
        mask = y[:, None] > y[None, :]
        fd_g, fd_h = _central_fd_grad_hess(scores, mask, delta_bf, sigma=sigma)

        np.testing.assert_allclose(got_g, fd_g, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(got_h, fd_h, atol=1e-4, rtol=1e-3)
        assert float(np.sum(got_g)) == pytest.approx(0.0, abs=1e-12)

        # Reversing row order changes ranks under mergesort tie-breaking (documenting tie order dependence)
        rev_g, rev_h = compute_query_lambdas(y[::-1], scores[::-1], sigma=sigma)
        assert not np.allclose(rev_g[::-1], got_g, atol=1e-6), (
            "Expected mergesort tie-break to produce different lambdas when tied rows are reversed"
        )

        # Perturbing s_0 slightly below s_1 flips rank 1 <-> 2, causing a discontinuity in delta_ndcg
        s_plus = np.array([0.5 + 1e-7, 0.5, 0.5, 0.5])
        s_minus = np.array([0.5 - 1e-7, 0.5, 0.5, 0.5])
        g_plus, _ = compute_query_lambdas(y, s_plus, sigma=sigma)
        g_minus, _ = compute_query_lambdas(y, s_minus, sigma=sigma)
        # Discontinuous jump across the tie boundary
        assert np.max(np.abs(g_plus - g_minus)) > 1e-2

        # Partial ties
        y2 = np.array([3.0, 1.0, 0.0, 3.0, 0.0, 2.0])
        s2 = np.array([1.0, 0.0, 0.0, 1.0, -0.5, 0.0])
        g2, h2 = compute_query_lambdas(y2, s2, sigma=0.8, truncation_k=3)
        delta2 = _brute_force_delta_ndcg(y2, s2, truncation_k=3)
        fd_g2, fd_h2 = _central_fd_grad_hess(s2, y2[:, None] > y2[None, :], delta2, sigma=0.8)
        np.testing.assert_allclose(g2, fd_g2, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(h2, fd_h2, atol=1e-4, rtol=1e-3)

    def test_ips_weight_asymmetry_matches_joachims(self) -> None:
        y = np.array([3.0, 0.0])
        scores = np.array([0.2, 0.5])
        # Zero IPS on irrelevant doc j=1 must NOT zero out pair (0, 1)
        g_irrel_zero, h_irrel_zero = compute_query_lambdas(
            y, scores, ips_weights=np.array([2.0, 0.0])
        )
        g_both, h_both = compute_query_lambdas(
            y, scores, ips_weights=np.array([2.0, 99.0])
        )
        np.testing.assert_allclose(g_irrel_zero, g_both, atol=1e-12)
        np.testing.assert_allclose(h_irrel_zero, h_both, atol=1e-12)
        assert np.any(g_irrel_zero != 0.0)

        # Zero IPS on relevant doc i=0 MUST zero out pair (0, 1)
        g_rel_zero, h_rel_zero = compute_query_lambdas(
            y, scores, ips_weights=np.array([0.0, 99.0])
        )
        np.testing.assert_array_equal(g_rel_zero, np.zeros(2))
        np.testing.assert_array_equal(h_rel_zero, np.zeros(2))


class TestComputeQueryLambdasExtremeNumericalTorture:
    @pytest.mark.parametrize(
        "scores",
        [
            np.array([1e6, -1e6, 0.0, 1e12, -1e12]),
            np.array([1e300, -1e300, 0.0, 1e100, -1e100]),
            np.array([1e308, -1e308, 0.0, 1e307, -1e307]),
        ],
    )
    def test_extreme_scores_finite(self, scores: np.ndarray) -> None:
        y = np.array([4.0, 0.0, 2.0, 1.0, 3.0])
        g, h = compute_query_lambdas(y, scores, sigma=1.0)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        assert np.all(h >= 0.0)
        assert g[0] <= 0.0  # highest rel doc never pushed down

    @pytest.mark.parametrize("sigma", [1e-8, 1e-4, 100.0, 1e10, 1e155, 1e200])
    @pytest.mark.parametrize(
        "scores",
        [
            np.array([1.0, -1.0, 0.5, -0.5]),
            np.array([0.0, 0.0, 0.0, 0.0]),  # exact ties so rho = 0.5 even at sigma=1e200
            np.array([1e6, -1e6, 0.0, 1e-155]),
        ],
    )
    def test_extreme_sigma_finite_and_bounded(self, sigma: float, scores: np.ndarray) -> None:
        y = np.array([4.0, 0.0, 2.0, 1.0])
        g, h = compute_query_lambdas(y, scores, sigma=sigma)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        assert np.all(h >= 0.0)

    def test_sigma_1e200_tied_scores_grad_hess_cap_consistency(self) -> None:
        # At s_i == s_j and sigma=1e200, lambda_mat ~ -0.5e200 (finite, NOT capped at 1e150)
        # whereas raw_h = (1e200 * 0.5)^2 * w overflows to inf and IS capped at 1e150!
        y = np.array([4.0, 0.0])
        scores = np.array([0.0, 0.0])
        g, h = compute_query_lambdas(y, scores, sigma=1e200)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        # Check whether grad magnitude stays within _SAFE_FINITE_CAP=1e150 just like hess
        assert np.max(np.abs(g)) <= 1e150, (
            f"Grad magnitude {np.max(np.abs(g)):.3e} exceeds safe cap 1e150 while hess={np.max(h):.3e} is capped"
        )

    @pytest.mark.parametrize(
        "ips",
        [
            np.array([0.0, 1e8, 1e-8, 1e300]),
            np.array([1e300, 1e300, 0.0, 1.0]),
            np.array([1e-320, 1.0, 0.0, 1e-300]),
        ],
    )
    def test_extreme_ips_weights_finite(self, ips: np.ndarray) -> None:
        y = np.array([4.0, 3.0, 1.0, 0.0])
        scores = np.array([0.1, -0.2, 0.3, -0.4])
        g, h = compute_query_lambdas(y, scores, sigma=1.0, ips_weights=ips)
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        assert np.all(h >= 0.0)

    def test_extreme_ips_with_large_sigma_finite(self) -> None:
        y = np.array([4.0, 0.0])
        scores = np.array([0.0, 0.0])
        g, h = compute_query_lambdas(
            y, scores, sigma=1e20, ips_weights=np.array([1e300, 1.0])
        )
        assert np.all(np.isfinite(g))
        assert np.all(np.isfinite(h))
        assert np.all(h >= 0.0)
        assert float(np.sum(g)) == pytest.approx(0.0, abs=1e-9 * max(1.0, float(np.max(np.abs(g)))))

    @pytest.mark.parametrize(
        "bad_ips",
        [
            np.array([-1e-12, 1.0]),
            np.array([-1.0, 2.0]),
            np.array([np.nan, 1.0]),
            np.array([np.inf, 1.0]),
            np.array([-np.inf, 1.0]),
            np.array([1.0]),
            np.array([[1.0, 1.0]]),
        ],
    )
    def test_invalid_ips_weights_raise(self, bad_ips: np.ndarray) -> None:
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([2.0, 0.0]), np.array([0.1, 0.2]), ips_weights=bad_ips)

    @pytest.mark.parametrize(
        "bad_pwm",
        [
            np.array([[0.0, -0.1], [0.0, 0.0]]),
            np.array([[0.0, np.nan], [0.0, 0.0]]),
            np.array([[0.0, np.inf], [0.0, 0.0]]),
            np.ones((3, 3)),
            np.ones(2),
        ],
    )
    def test_invalid_pair_weights_matrix_raise(self, bad_pwm: np.ndarray) -> None:
        with pytest.raises(ValueError):
            compute_query_lambdas(
                np.array([2.0, 0.0]), np.array([0.1, 0.2]), pair_weights_matrix=bad_pwm
            )

    def test_label_overflow_guards_and_boundaries(self) -> None:
        # > 1000.0 must raise when use_delta_ndcg=True
        with pytest.raises(ValueError, match="overflow"):
            compute_query_lambdas(np.array([1001.0, 0.0]), np.array([0.5, 0.1]))

        # 999.0 and 1000.0 must succeed without overflow
        for top_y in (999.0, 1000.0):
            g, h = compute_query_lambdas(np.array([top_y, 0.0]), np.array([0.0, 0.0]), sigma=1.0)
            assert np.all(np.isfinite(g))
            assert np.all(np.isfinite(h))
            # Exact delta_ndcg for (0, 1) swap when y=[top_y, 0] is (1 - 1/log2(3))
            expected_dn = 1.0 - 1.0 / np.log2(3.0)
            assert g[0] == pytest.approx(-0.5 * expected_dn, rel=1e-12)
            assert g[1] == pytest.approx(0.5 * expected_dn, rel=1e-12)
            assert h[0] == pytest.approx(0.25 * expected_dn, rel=1e-12)

        # Negative, NaN, Inf labels must raise
        for bad_y in (
            np.array([-1e-9, 0.0]),
            np.array([-1.0, 2.0]),
            np.array([np.nan, 0.0]),
            np.array([np.inf, 0.0]),
            np.array([-np.inf, 0.0]),
        ):
            with pytest.raises(ValueError):
                compute_query_lambdas(bad_y, np.array([0.1, 0.2]))

        # With use_delta_ndcg=False, y=1001.0 doesn't compute 2^y so succeeds cleanly
        g_nd, h_nd = compute_query_lambdas(
            np.array([1001.0, 0.0]), np.array([0.0, 0.0]), use_delta_ndcg=False
        )
        np.testing.assert_allclose(g_nd, np.array([-0.5, 0.5]), atol=1e-12)
        np.testing.assert_allclose(h_nd, np.array([0.25, 0.25]), atol=1e-12)

    @pytest.mark.parametrize("bad_sigma", [0.0, -1e-9, -5.0, np.nan, np.inf, -np.inf, True])
    def test_invalid_sigma_raises(self, bad_sigma: float) -> None:
        with pytest.raises(ValueError):
            compute_query_lambdas(np.array([2.0, 0.0]), np.array([0.1, 0.2]), sigma=bad_sigma)

    @pytest.mark.parametrize("bad_k", [0, -1, True, 2.5, "3"])
    def test_invalid_truncation_k_raises(self, bad_k: object) -> None:
        with pytest.raises(ValueError):
            compute_query_lambdas(
                np.array([2.0, 0.0]), np.array([0.1, 0.2]), truncation_k=bad_k  # type: ignore[arg-type]
            )


class TestFromScratchLambdaMARTTorture:
    def test_all_zero_labels_across_all_queries(self) -> None:
        X, _, qids = _make_synthetic_data(n_queries=8, docs_per_query=6, seed=1)
        y = np.zeros(X.shape[0], dtype=np.float64)
        m = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=2, seed=42)
        m.fit(X, y, qids, eval_set=(X, y, qids))
        assert m.is_fitted_
        assert len(m.trees_) == 0
        assert m.grad_diagnostics_["n_iterations_skipped"] == 1
        np.testing.assert_array_equal(m.predict(X), np.zeros(X.shape[0]))

    def test_mixed_all_zero_single_doc_and_valid_queries(self) -> None:
        rng = np.random.default_rng(10)
        # q1: all-zero (5 docs), q2: single doc (y=4), q3..q12: valid (8 docs each)
        X_zero = rng.normal(size=(5, 4))
        y_zero = np.zeros(5)
        q_zero = np.full(5, 100)

        X_single = rng.normal(size=(1, 4))
        y_single = np.array([4.0])
        q_single = np.array([200])

        X_val, y_val, q_val = _make_synthetic_data(n_queries=10, docs_per_query=8, n_features=4, seed=2)
        X = np.vstack([X_zero, X_single, X_val])
        y = np.concatenate([y_zero, y_single, y_val])
        qids = np.concatenate([q_zero, q_single, q_val])

        m = FromScratchLambdaMART(n_estimators=12, max_depth=3, min_samples_leaf=3, seed=42)
        m.fit(X, y, qids)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds))
        assert mean_ndcg_at_k(y_val, preds[6:], q_val, k=10) > mean_ndcg_at_k(
            y_val, np.zeros_like(y_val), q_val, k=10
        )

    @pytest.mark.parametrize("const_val", [0.0, 42.0])
    def test_constant_feature_columns(self, const_val: float) -> None:
        _, y, qids = _make_synthetic_data(n_queries=8, docs_per_query=6, n_features=4, seed=3)
        X_const = np.full((y.size, 4), const_val, dtype=np.float64)
        m = FromScratchLambdaMART(n_estimators=8, max_depth=3, min_samples_leaf=2, seed=42)
        m.fit(X_const, y, qids)
        preds = m.predict(X_const)
        assert np.all(np.isfinite(preds))
        # Conservation law sum(g)==0 => root-only leaf step ~ 0
        np.testing.assert_allclose(preds, np.zeros(y.size), atol=1e-12)

    def test_all_nan_feature_column_partial_and_full(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=10, docs_per_query=8, n_features=5, seed=4)
        # One all-NaN column among valid columns
        X_one_nan = X.copy()
        X_one_nan[:, 2] = np.nan
        m1 = FromScratchLambdaMART(n_estimators=10, max_depth=3, min_samples_leaf=4, seed=42)
        m1.fit(X_one_nan, y, qids)
        p1 = m1.predict(X_one_nan)
        assert np.all(np.isfinite(p1))
        assert mean_ndcg_at_k(y, p1, qids, k=10) > mean_ndcg_at_k(y, np.zeros_like(y), qids, k=10)

        # ALL columns NaN
        X_all_nan = np.full_like(X, np.nan)
        m2 = FromScratchLambdaMART(n_estimators=5, max_depth=3, min_samples_leaf=4, seed=42)
        m2.fit(X_all_nan, y, qids)
        p2 = m2.predict(X_all_nan)
        assert np.all(np.isfinite(p2))

    @pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
    def test_X_with_inf_raises_in_fit_predict_eval(self, bad_val: float) -> None:
        X, y, qids = _make_synthetic_data(n_queries=5, docs_per_query=6, seed=5)
        X_bad = X.copy()
        X_bad[3, 1] = bad_val
        m = FromScratchLambdaMART(n_estimators=3, max_depth=2, min_samples_leaf=2, seed=42)
        with pytest.raises(ValueError, match="Inf"):
            m.fit(X_bad, y, qids)
        with pytest.raises(ValueError, match="Inf"):
            m.fit(X, y, qids, eval_set=(X_bad, y, qids))
        m.fit(X, y, qids)
        with pytest.raises(ValueError, match="Inf"):
            m.predict(X_bad)

    def test_X_with_finite_float64_overflowing_float32(self) -> None:
        # 1e300 is finite in float64 but overflows to Inf in sklearn's internal float32!
        X, y, qids = _make_synthetic_data(n_queries=5, docs_per_query=6, seed=6)
        X_huge = X.copy()
        X_huge[0, 0] = 1e300
        m = FromScratchLambdaMART(n_estimators=3, max_depth=2, min_samples_leaf=2, seed=42)
        with pytest.raises(ValueError):
            m.fit(X_huge, y, qids)

    def test_unsorted_interleaved_qids_exact_alignment_and_zero_leakage(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=12, docs_per_query=10, seed=7)
        rng = np.random.default_rng(77)
        perm = rng.permutation(y.size)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(perm.size)

        Xp, yp, qp = X[perm], y[perm], qids[perm]
        n_sessions = 6
        clicks = rng.binomial(n_sessions, np.clip(0.05 + 0.2 * yp, 0.0, 0.95)).astype(np.float64)
        ips = rng.uniform(1.0, 5.0, size=yp.size)

        # Standard mode alignment
        m = FromScratchLambdaMART(n_estimators=8, max_depth=3, min_samples_leaf=4, seed=42)
        m.fit(Xp, yp, qp, eval_set=(Xp, yp, qp))
        np.testing.assert_array_equal(m.predict(Xp)[inv_perm], m.predict(X))

        # Session click_counts mode: verify iter-0 Newton leaf updates match manual isolated query loop
        ms = FromScratchLambdaMART(
            n_estimators=1, max_depth=2, min_samples_leaf=4, reg_lambda=1.5, max_leaf_step=None, seed=42
        )
        ms.fit(Xp, (clicks > 0).astype(np.float64), qp, ips_weights=ips, click_counts=clicks, n_sessions=n_sessions)

        g_iso = np.zeros_like(yp)
        h_iso = np.zeros_like(yp)
        for q in np.unique(qp):
            idx = np.flatnonzero(qp == q)
            c_q = clicks[idx]
            p_q = c_q / float(n_sessions)
            mask_q = (c_q[:, None] > 0.0) & (c_q[None, :] < float(n_sessions))
            np.fill_diagonal(mask_q, False)
            y_bin_q = (c_q > 0.0).astype(np.float64)
            gains = y_bin_q
            if np.sum(gains) == 0.0 or not np.any(mask_q):
                continue
            k_eff = gains.size
            idcg_q = float(np.sum(np.sort(gains)[::-1] / np.log2(np.arange(1, k_eff + 1) + 1.0)))
            discounts = 1.0 / np.log2(np.arange(1, k_eff + 1) + 1.0)
            # Initial scores are all 0 => mergesort keeps within-query relative order
            d_diff = np.abs(discounts[:, None] - discounts[None, :]) / idcg_q
            base_w = (p_q * ips[idx])[:, None] * (1.0 - p_q)[None, :]
            gq, hq = compute_query_lambdas(
                y_bin_q,
                np.zeros(idx.size),
                pair_weights_matrix=base_w * d_diff,
                custom_pair_mask=mask_q,
                use_delta_ndcg=False,
            )
            g_iso[idx] = gq
            h_iso[idx] = hq

        leaf_ids = ms.trees_[0].apply(Xp)
        for leaf in np.unique(leaf_ids):
            ml = leaf_ids == leaf
            expected = -float(np.sum(g_iso[ml])) / (float(np.sum(h_iso[ml])) + 1.5)
            assert ms.trees_[0].tree_.value[leaf, 0, 0] == pytest.approx(expected, abs=1e-12)

    def test_click_counts_edge_cases(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=6, docs_per_query=6, seed=8)
        n = y.size

        # All zero clicks -> skips cleanly
        m0 = FromScratchLambdaMART(n_estimators=5, max_depth=2, min_samples_leaf=2, seed=42)
        m0.fit(X, np.zeros(n), qids, click_counts=np.zeros(n), n_sessions=10)
        assert len(m0.trees_) == 0
        np.testing.assert_array_equal(m0.predict(X), np.zeros(n))

        # All clicks equal to n_sessions -> no pair has c_j < n_sessions -> skips cleanly
        ma = FromScratchLambdaMART(n_estimators=5, max_depth=2, min_samples_leaf=2, seed=42)
        ma.fit(X, np.ones(n), qids, click_counts=np.full(n, 10.0), n_sessions=10)
        assert len(ma.trees_) == 0
        np.testing.assert_array_equal(ma.predict(X), np.zeros(n))

        # click_counts > n_sessions -> must raise ValueError
        c_over = np.zeros(n)
        c_over[0] = 11.0
        with pytest.raises(ValueError, match="exceeds"):
            FromScratchLambdaMART().fit(X, y, qids, click_counts=c_over, n_sessions=10)

        # Negative click_counts -> must raise ValueError
        c_neg = np.zeros(n)
        c_neg[0] = -1.0
        with pytest.raises(ValueError, match="non-negative"):
            FromScratchLambdaMART().fit(X, y, qids, click_counts=c_neg, n_sessions=10)

        # n_sessions invalid -> must raise ValueError
        for bad_s in (0, -3, True, 2.5):
            with pytest.raises(ValueError):
                FromScratchLambdaMART().fit(
                    X, y, qids, click_counts=np.zeros(n), n_sessions=bad_s  # type: ignore[arg-type]
                )

        # NaN/Inf click_counts -> must raise ValueError
        for bad_val in (np.nan, np.inf):
            c_bad = np.zeros(n)
            c_bad[0] = bad_val
            with pytest.raises(ValueError):
                FromScratchLambdaMART().fit(X, y, qids, click_counts=c_bad, n_sessions=10)

        # Mismatched click_counts / n_sessions presence
        with pytest.raises(ValueError):
            FromScratchLambdaMART().fit(X, y, qids, click_counts=np.zeros(n))
        with pytest.raises(ValueError):
            FromScratchLambdaMART().fit(X, y, qids, n_sessions=10)

        # Fractional click_counts (checks whether accepted or rejected)
        c_frac = np.zeros(n)
        c_frac[0] = 0.5
        m_frac = FromScratchLambdaMART(n_estimators=2, max_depth=2, min_samples_leaf=2, seed=42)
        m_frac.fit(X, (c_frac > 0).astype(np.float64), qids, click_counts=c_frac, n_sessions=2)
        assert np.all(np.isfinite(m_frac.predict(X)))

    def test_extreme_unclipped_ips_1e6_max_leaf_step_none(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=15, docs_per_query=12, seed=9)
        rng = np.random.default_rng(9)
        ips = rng.choice([0.0, 1e-6, 1.0, 100.0, 1e6], size=y.size, p=[0.05, 0.1, 0.65, 0.15, 0.05])
        m = FromScratchLambdaMART(
            n_estimators=15,
            learning_rate=0.1,
            max_depth=3,
            min_samples_leaf=4,
            reg_lambda=1.0,
            max_leaf_step=None,
            seed=42,
        )
        m.fit(X, y, qids, ips_weights=ips)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds))
        for tree in m.trees_:
            assert np.all(np.isfinite(tree.tree_.value))
        assert np.isfinite(m.grad_diagnostics_["max_abs_grad_overall"])
        assert np.isfinite(m.grad_diagnostics_["max_grad_std_overall"])
        assert np.isfinite(m.grad_diagnostics_["max_abs_hess_overall"])

    def test_extreme_ips_1e300_max_leaf_step_none(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=4, docs_per_query=6, seed=10)
        ips = np.ones(y.size, dtype=np.float64)
        ips[0] = 1e300
        y[0] = 4.0
        m = FromScratchLambdaMART(
            n_estimators=3,
            learning_rate=0.1,
            max_depth=2,
            min_samples_leaf=2,
            reg_lambda=1.0,
            max_leaf_step=None,
            seed=42,
        )
        m.fit(X, y, qids, ips_weights=ips)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds))
        assert np.isfinite(m.grad_diagnostics_["max_grad_std_overall"])

    def test_extreme_sigma_1e200_max_leaf_step_none(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=4, docs_per_query=6, seed=11)
        m = FromScratchLambdaMART(
            n_estimators=3,
            learning_rate=0.1,
            max_depth=2,
            min_samples_leaf=2,
            sigma=1e200,
            reg_lambda=1.0,
            max_leaf_step=None,
            seed=42,
        )
        m.fit(X, y, qids)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds))
        assert np.isfinite(m.grad_diagnostics_["max_grad_std_overall"])

    def test_reg_lambda_zero_with_saturated_hessian(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=6, docs_per_query=8, seed=12)
        m = FromScratchLambdaMART(
            n_estimators=6,
            learning_rate=0.5,
            max_depth=3,
            min_samples_leaf=2,
            sigma=100.0,
            reg_lambda=0.0,
            max_leaf_step=None,
            seed=42,
        )
        m.fit(X, y, qids)
        preds = m.predict(X)
        assert np.all(np.isfinite(preds))

    def test_single_doc_and_min_samples_leaf_gt_n(self) -> None:
        X1 = np.array([[1.0, 2.0]])
        y1 = np.array([3.0])
        q1 = np.array([1])
        m1 = FromScratchLambdaMART(n_estimators=3, max_depth=2, min_samples_leaf=1, seed=42)
        m1.fit(X1, y1, q1)
        assert len(m1.trees_) == 0
        np.testing.assert_array_equal(m1.predict(X1), np.zeros(1))

        # n_samples = 4 < min_samples_leaf = 10
        X4 = np.arange(8, dtype=np.float64).reshape(4, 2)
        y4 = np.array([3.0, 1.0, 0.0, 2.0])
        q4 = np.array([1, 1, 1, 1])
        m4 = FromScratchLambdaMART(n_estimators=3, max_depth=2, min_samples_leaf=10, seed=42)
        m4.fit(X4, y4, q4)
        assert np.all(np.isfinite(m4.predict(X4)))

    def test_nan_qids_do_not_silently_split_single_query(self) -> None:
        # In NumPy, np.nan != np.nan causes _group_ranges to split [nan, nan, nan] into 3 single-doc groups!
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        y = np.array([4.0, 0.0, 2.0])
        q_nan = np.array([np.nan, np.nan, np.nan])
        m = FromScratchLambdaMART(n_estimators=3, max_depth=2, min_samples_leaf=1, seed=42)
        with pytest.raises(ValueError):
            m.fit(X, y, q_nan)

    def test_bitwise_determinism_all_modes(self) -> None:
        X, y, qids = _make_synthetic_data(n_queries=12, docs_per_query=10, seed=13)
        rng = np.random.default_rng(13)
        X_nan = X.copy()
        X_nan[rng.random(X_nan.shape) < 0.08] = np.nan
        ips = rng.uniform(0.5, 4.0, size=y.size)
        clicks = rng.binomial(5, np.clip(0.05 + 0.18 * y, 0.0, 0.95)).astype(np.float64)

        for use_sess in (False, True):
            kw = dict(n_estimators=10, max_depth=3, min_samples_leaf=4, seed=42)
            m1 = FromScratchLambdaMART(**kw)
            m2 = FromScratchLambdaMART(**kw)
            if use_sess:
                p1 = m1.fit(X_nan, (clicks > 0).astype(float), qids, ips_weights=ips, click_counts=clicks, n_sessions=5).predict(X_nan)
                p2 = m2.fit(X_nan, (clicks > 0).astype(float), qids, ips_weights=ips, click_counts=clicks, n_sessions=5).predict(X_nan)
            else:
                p1 = m1.fit(X_nan, y, qids, ips_weights=ips).predict(X_nan)
                p2 = m2.fit(X_nan, y, qids, ips_weights=ips).predict(X_nan)
            np.testing.assert_array_equal(p1, p2)
            assert m1.grad_diagnostics_ == m2.grad_diagnostics_


class TestClickSimTorture:
    @pytest.mark.parametrize("eta", [0.0, 0.5, 1.5, 3.0, 5.0, 10.0])
    def test_examination_propensity_rank_1000(self, eta: float) -> None:
        ranks = np.arange(1, 1001, dtype=np.int64)
        p = examination_propensity(ranks, eta=eta)
        assert p.shape == (1000,)
        assert np.all(np.isfinite(p))
        assert np.all((p > 0.0) & (p <= 1.0))
        assert p[0] == pytest.approx(1.0)
        if eta == 0.0:
            np.testing.assert_array_equal(p, np.ones(1000))
        else:
            assert np.all(np.diff(p) < 0.0)
            np.testing.assert_allclose(p, np.power(1.0 / ranks.astype(np.float64), eta), rtol=1e-12)

    def test_examination_propensity_underflow_at_extreme_eta(self) -> None:
        # eta=100, rank=1000 => 1e-300 (barely positive, finite)
        p_100 = examination_propensity([1, 1000], eta=100.0)
        assert p_100[1] > 0.0
        w_100 = compute_ips_weights(p_100, clip_tau=None)
        assert np.all(np.isfinite(w_100))

        # eta=110, rank=1000 => 1e-330 => underflows to 0.0 in float64!
        p_110 = examination_propensity([1, 1000], eta=110.0)
        assert p_110[1] == 0.0
        # Even with safe clip_tau=0.05, compute_ips_weights rejects underflowed propensity == 0.0!
        with pytest.raises(ValueError, match="strictly > 0"):
            compute_ips_weights(p_110, clip_tau=0.05)

        # eta=1075, rank=2 => 2^-1075 => underflows to 0.0
        p_1075 = examination_propensity([1, 2], eta=1075.0)
        assert p_1075[1] == 0.0

    @pytest.mark.parametrize("noise", [0.0, 0.5, 0.99])
    def test_relevance_probability_valid_noise_boundaries(self, noise: float) -> None:
        y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        p = relevance_probability(y, click_noise_neg=noise, max_label=4.0)
        assert np.all(np.isfinite(p))
        assert np.all((p >= 0.0) & (p <= 1.0))
        assert p[0] == pytest.approx(noise, abs=1e-15)
        assert p[-1] == pytest.approx(1.0, abs=1e-15)
        assert np.all(np.diff(p) > 0.0)

    @pytest.mark.parametrize("bad_noise", [1.0, -0.01, np.nan, np.inf, -np.inf, True])
    def test_relevance_probability_invalid_noise_raises(self, bad_noise: float) -> None:
        with pytest.raises(ValueError):
            relevance_probability([0.0, 1.0, 4.0], click_noise_neg=bad_noise)

    @pytest.mark.parametrize("bad_max", [0.0, -1.0, 1001.0, np.nan, np.inf, True])
    def test_relevance_probability_invalid_max_label_raises(self, bad_max: float) -> None:
        with pytest.raises(ValueError):
            relevance_probability([0.0, 1.0], max_label=bad_max)

    def test_relevance_probability_subnormal_max_label_no_nan(self) -> None:
        # When max_label = 5e-324 (smallest positive float64), max_label * ln(2) underflows to 0.0
        # => max_gain = 0.0 => gains / max_gain = 0.0 / 0.0 = NaN!
        p = relevance_probability(np.array([0.0, 5e-324]), click_noise_neg=0.05, max_label=5e-324)
        assert np.all(np.isfinite(p)), f"Got non-finite probabilities for subnormal max_label: {p}"

    def test_simulate_pbm_clicks_edge_cases(self) -> None:
        # n_sessions = 1
        sim1 = simulate_pbm_clicks([0.0, 4.0, 2.0], [3.0, 2.0, 1.0], [1, 1, 1], eta=1.0, n_sessions=1, seed=42)
        assert sim1["click_counts"].dtype == np.int32
        np.testing.assert_array_equal(sim1["click_counts"], sim1["binary_clicks"])
        assert np.all((sim1["click_counts"] == 0) | (sim1["click_counts"] == 1))

        # n_sessions invalid
        for bad_s in (0, -5, True, 1.5):
            with pytest.raises(ValueError):
                simulate_pbm_clicks([1.0], [0.5], [1], eta=1.0, n_sessions=bad_s)  # type: ignore[arg-type]

        # max_label = 0.0 must raise
        with pytest.raises(ValueError):
            simulate_pbm_clicks([0.0, 0.0], [1.0, 0.0], [1, 1], eta=1.0, n_sessions=5, max_label=0.0)

        # All-zero labels with zero noise -> 0 clicks
        sim_z0 = simulate_pbm_clicks(np.zeros(6), np.arange(6, dtype=float), np.zeros(6), eta=1.0, click_noise_neg=0.0, n_sessions=10, seed=1)
        assert sim_z0["stats"]["total_clicks"] == 0
        assert sim_z0["stats"]["ctr"] == 0.0
        assert sim_z0["stats"]["pos_click_rate_vs_neg_click_rate"]["ratio"] is None

        # All-zero labels with positive noise -> pos_rate=0, neg_rate>0, ratio=0.0
        sim_zn = simulate_pbm_clicks(np.zeros(20), np.arange(20, dtype=float), np.zeros(20), eta=0.0, click_noise_neg=0.5, n_sessions=20, seed=1)
        assert sim_zn["stats"]["total_clicks"] > 0
        assert sim_zn["stats"]["pos_click_rate_vs_neg_click_rate"]["pos_click_rate"] == 0.0
        assert sim_zn["stats"]["pos_click_rate_vs_neg_click_rate"]["ratio"] == 0.0

        # All-relevant, zero noise, eta=0 -> every doc clicked in every session
        sim_all = simulate_pbm_clicks(np.full(5, 4.0), np.arange(5, dtype=float), np.zeros(5), eta=0.0, click_noise_neg=0.0, n_sessions=10, seed=1)
        np.testing.assert_array_equal(sim_all["click_counts"], np.full(5, 10, dtype=np.int32))
        assert sim_all["stats"]["ctr"] == pytest.approx(1.0)
        assert sim_all["stats"]["pos_click_rate_vs_neg_click_rate"]["ratio"] is None

        # Single-doc queries -> all logged_ranks == 1, propensities == 1.0
        sim_s = simulate_pbm_clicks([4.0, 0.0, 2.0], [10.0, -5.0, 0.0], [1, 2, 3], eta=5.0, n_sessions=10, seed=1)
        np.testing.assert_array_equal(sim_s["logged_ranks"], np.ones(3, dtype=np.int32))
        np.testing.assert_array_equal(sim_s["true_propensities"], np.ones(3, dtype=np.float64))

        # Empty arrays
        sim_e = simulate_pbm_clicks([], [], [], eta=1.5, n_sessions=10, seed=1)
        assert sim_e["click_counts"].size == 0
        assert sim_e["stats"]["total_clicks"] == 0

        # Unsorted interleaved qids
        qids_i = np.array([20, 10, 20, 10, 10])
        scores_i = np.array([1.0, 5.0, 3.0, 5.0, 2.0])
        y_i = np.array([0.0, 4.0, 2.0, 1.0, 0.0])
        sim_i = simulate_pbm_clicks(y_i, scores_i, qids_i, eta=1.0, n_sessions=10, seed=42)
        np.testing.assert_array_equal(sim_i["logged_ranks"], np.array([2, 1, 1, 2, 3], dtype=np.int32))
        sim_i2 = simulate_pbm_clicks(y_i, scores_i, qids_i, eta=1.0, n_sessions=10, seed=42)
        np.testing.assert_array_equal(sim_i["click_counts"], sim_i2["click_counts"])

    def test_simulate_pbm_clicks_int32_overflow_large_n_sessions(self) -> None:
        # n_sessions = 3_000_000_000 > int32 max (2_147_483_647): .astype(np.int32) silently wraps negative!
        sim = simulate_pbm_clicks(
            y_true=[4.0],
            logging_scores=[1.0],
            qids=[1],
            eta=0.0,
            click_noise_neg=0.0,
            n_sessions=3_000_000_000,
            seed=1,
        )
        assert sim["click_counts"][0] == 3_000_000_000, (
            f"click_counts silently overflowed int32: got {sim['click_counts'][0]}"
        )

    def test_compute_logged_ranks_nan_qids_bug(self) -> None:
        with pytest.raises(ValueError):
            compute_logged_ranks(np.array([10.0, 5.0, 1.0]), np.array([np.nan, np.nan, np.nan]))

    def test_train_weak_logging_ranker_and_split_edges(self) -> None:
        with pytest.raises(ValueError):
            train_weak_logging_ranker(np.array([[1.0, np.nan], [2.0, 3.0]]), np.array([1.0, 0.0]))
        with pytest.raises(ValueError):
            split_disjoint_train_queries(np.zeros((4, 2)), np.zeros(4), np.array([1, 1, 2, 2]), n_logging=2, n_click_train=2)


class TestUnbiasedIPSTorture:
    def test_compute_ips_weights_clip_tau_boundaries_and_errors(self) -> None:
        props = np.array([1.0, 0.5, 1e-15])
        w_tiny = compute_ips_weights(props, clip_tau=1e-12)
        np.testing.assert_allclose(w_tiny, np.array([1.0, 2.0, 1e12]), rtol=1e-12)

        w_one = compute_ips_weights(props, clip_tau=1.0)
        np.testing.assert_array_equal(w_one, np.ones(3))

        for bad_tau in (0.0, -0.1, 1.001, np.nan, np.inf, -np.inf, True):
            with pytest.raises(ValueError):
                compute_ips_weights(props, clip_tau=bad_tau)

    @pytest.mark.parametrize(
        "bad_props",
        [
            [0.0],
            [-0.1],
            [np.inf],
            [-np.inf],
            [np.nan],
            [[0.5, 0.5]],
        ],
    )
    def test_compute_ips_weights_invalid_propensities_raise(self, bad_props: list) -> None:
        with pytest.raises(ValueError):
            compute_ips_weights(bad_props)

    def test_compute_ips_weights_subnormal_propensity_overflow_guard(self) -> None:
        with pytest.raises(ValueError):
            compute_ips_weights(np.array([1e-320]), clip_tau=None)

    def test_compute_ips_weights_propensity_gt_1(self) -> None:
        # Probabilities cannot exceed 1.0; document whether compute_ips_weights guards p > 1.0
        with pytest.raises(ValueError):
            compute_ips_weights(np.array([2.0, 0.5]), clip_tau=None)

    def test_compute_weight_diagnostics_edge_and_overflow_cases(self) -> None:
        # Zero clicks & empty
        d0 = compute_weight_diagnostics([1.0, 10.0], [0, 0])
        assert d0["total_clicks"] == 0 and d0["ess"] == 0.0 and d0["weight_std"] == 0.0
        de = compute_weight_diagnostics([], [])
        assert de["total_clicks"] == 0 and de["n_clicked_docs"] == 0

        # Single click
        d1 = compute_weight_diagnostics([10.0, 5.0, 20.0], [0, 1, 0])
        assert d1["total_clicks"] == 1
        assert d1["n_clicked_docs"] == 1
        assert d1["ess"] == pytest.approx(1.0)
        assert d1["ess_ratio"] == pytest.approx(1.0)
        assert d1["weight_std"] == pytest.approx(0.0)
        assert d1["min_weight"] == d1["max_weight"] == d1["mean_weight"] == d1["p95_weight"] == d1["p99_weight"] == 5.0

        # Validation errors
        with pytest.raises(ValueError):
            compute_weight_diagnostics([1.0, 2.0], [1])
        with pytest.raises(ValueError):
            compute_weight_diagnostics([1.0, 2.0], [-1, 2])
        with pytest.raises(ValueError):
            compute_weight_diagnostics([-1.0, 2.0], [1, 1])
        with pytest.raises(ValueError):
            compute_weight_diagnostics([1.0, np.nan], [1, 0])
        with pytest.raises(ValueError):
            compute_weight_diagnostics([1.0, np.inf], [1, 0])
        with pytest.raises(ValueError):
            compute_weight_diagnostics([1.0, 2.0], [1, np.nan])

    @pytest.mark.parametrize(
        "weights,clicks,expected_ess,expected_ess_ratio",
        [
            ([1e200, 1e200], [1, 1], 2.0, 1.0),
            ([1e155, 1e155], [1, 1], 2.0, 1.0),
            ([1e200, 1.0], [1, 1], 1.0, 0.5),
            ([1e-200, 1e-200], [1, 1], 2.0, 1.0),
        ],
    )
    def test_compute_weight_diagnostics_scale_invariance_no_overflow_underflow(
        self,
        weights: list[float],
        clicks: list[int],
        expected_ess: float,
        expected_ess_ratio: float,
    ) -> None:
        # ESS = (sum c_i w_i)^2 / sum c_i w_i^2 is scale-invariant; w^2 overflows/underflows without normalization!
        diag = compute_weight_diagnostics(weights, clicks)
        assert np.isfinite(diag["ess"]), f"ESS is non-finite ({diag['ess']}) for weights={weights}"
        assert np.isfinite(diag["ess_ratio"]), f"ess_ratio is non-finite ({diag['ess_ratio']}) for weights={weights}"
        assert np.isfinite(diag["weight_std"]), f"weight_std is non-finite ({diag['weight_std']}) for weights={weights}"
        assert diag["ess"] == pytest.approx(expected_ess, rel=1e-9)
        assert diag["ess_ratio"] == pytest.approx(expected_ess_ratio, rel=1e-9)

    def test_unclipped_variance_strictly_larger_than_clipped_under_severe_bias(self) -> None:
        rng = np.random.default_rng(2026)
        n_queries = 60
        docs_per_q = 100
        qids = np.repeat(np.arange(n_queries), docs_per_q)
        y_true = rng.integers(0, 5, size=n_queries * docs_per_q).astype(np.float64)
        logging_scores = rng.normal(size=n_queries * docs_per_q)

        sim = simulate_pbm_clicks(
            y_true=y_true,
            logging_scores=logging_scores,
            qids=qids,
            eta=1.5,
            click_noise_neg=0.05,
            n_sessions=40,
            seed=42,
        )
        props = sim["true_propensities"]
        clicks = sim["click_counts"]

        w_unclipped = compute_ips_weights(props, clip_tau=None)
        w_clipped = compute_ips_weights(props, clip_tau=0.10)

        diag_unclipped = compute_weight_diagnostics(w_unclipped, clicks)
        diag_clipped = compute_weight_diagnostics(w_clipped, clicks)

        # Confirm tail clicks actually occurred so variance comparison is non-trivial
        assert diag_unclipped["max_weight"] > 100.0
        assert diag_clipped["max_weight"] == pytest.approx(10.0)
        assert diag_unclipped["weight_std"] > diag_clipped["weight_std"]
        assert diag_unclipped["max_weight"] > diag_clipped["max_weight"]
        assert (1.0 / diag_unclipped["ess_ratio"]) > (1.0 / diag_clipped["ess_ratio"])
        assert diag_unclipped["ess_ratio"] < diag_clipped["ess_ratio"]
