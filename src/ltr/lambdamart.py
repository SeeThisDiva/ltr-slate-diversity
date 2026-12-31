"""Phase 2: From-scratch vectorized LambdaMART, pointwise MSE baseline, and Phase 2 benchmark.

Implements O(1) swap |delta NDCG_ij| pairwise gradients and exact second-order
Hessians in NumPy float64, Newton leaf updates over scikit-learn regression trees,
optional IPS / multi-session click weighting (for Phase 4), and the Phase 2
MSLR-WEB10K benchmark comparing Pointwise MSE, From-Scratch LambdaMART, and
LightGBM ``lambdarank``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor

from ltr.metrics import (
    _group_ranges,
    assert_zero_query_leakage,
    evaluate_ranking_predictions,
    mean_ndcg_at_k,
)
from ltr.utils import PeakMemoryTracker, load_config, save_phase_report, set_global_seed

__all__ = [
    "compute_query_lambdas",
    "FromScratchLambdaMART",
    "PointwiseMSERanker",
    "run_phase2_benchmark",
]

_LOG2 = float(np.log(2.0))
_SAFE_FINITE_CAP = 1e150


def _validate_positive_int_or_none(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer or None, got {type(value).__name__}")
    val = int(value)
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer or None, got {val}")
    return val


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a positive finite float, got {type(value).__name__}")
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return val


def _validate_nonneg_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a non-negative finite float, got {type(value).__name__}")
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return val


def _validate_1d_finite(arr: Any, name: str, nonneg: bool = False) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    if nonneg and out.size > 0 and np.any(out < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return out


def _validate_features(X: Any, expected_n_features: int | None = None, allow_empty: bool = False) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X must be a 2D array, got shape {arr.shape}")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    if arr.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if arr.size > 0 and np.any(np.isinf(arr)):
        raise ValueError("X contains Inf values; replace or clip infinite features before fitting/predicting")
    if expected_n_features is not None and arr.shape[1] != expected_n_features:
        raise ValueError(
            f"Feature count mismatch: expected {expected_n_features}, got {arr.shape[1]}"
        )
    return np.ascontiguousarray(arr, dtype=np.float64)


def _ranks_and_discounts(scores: np.ndarray, truncation_k: int | None = None) -> np.ndarray:
    """Compute position discounts d(r_i) = 1 / log2(r_i + 1) using mergesort tie-break."""
    n = scores.size
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(1, n + 1, dtype=np.int64)
    discounts = 1.0 / np.log2(ranks.astype(np.float64) + 1.0)
    if truncation_k is not None:
        discounts = np.where(ranks <= truncation_k, discounts, 0.0)
    return discounts


def _compute_idcg(gains: np.ndarray, truncation_k: int | None = None) -> float:
    n = gains.size
    if n == 0:
        return 0.0
    k_eff = n if truncation_k is None else min(truncation_k, n)
    sorted_gains = np.sort(gains)[::-1]
    ideal_discounts = 1.0 / np.log2(np.arange(1, k_eff + 1, dtype=np.float64) + 1.0)
    return float(np.sum(sorted_gains[:k_eff] * ideal_discounts))


def compute_query_lambdas(
    y: np.ndarray,
    scores: np.ndarray,
    sigma: float = 1.0,
    ips_weights: np.ndarray | None = None,
    pair_weights_matrix: np.ndarray | None = None,
    truncation_k: int | None = None,
    custom_pair_mask: np.ndarray | None = None,
    use_delta_ndcg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact O(1)-swap LambdaMART gradients and Hessians for one query group.

    For active directed pairs (i, j) with fixed swap weight
    ``w_ij = pair_w[i, j] * |delta NDCG_ij|`` (or ``pair_w[i, j]`` when
    ``use_delta_ndcg=False``), this differentiates the pairwise logistic loss:

        L_ij = w_ij * log(1 + exp(-sigma * (s_i - s_j)))

    yielding:

        rho_ij    = expit(-sigma * (s_i - s_j))
        lambda_ij = -sigma * rho_ij * w_ij                    (dL_ij / ds_i)
        h_ij      = sigma^2 * rho_ij * (1 - rho_ij) * w_ij    (d2L_ij / ds_i^2)

    Parameters
    ----------
    y:
        1D non-negative relevance labels of shape ``(n,)``.
    scores:
        1D current prediction scores of shape ``(n,)``.
    sigma:
        Positive logistic steepness parameter.
    ips_weights:
        Optional 1D non-negative IPS weights of shape ``(n,)`` applied to each
        active directed pair ``(i, j)`` via ``ips_weights[i]`` (Joachims et al., 2017).
        Ignored when ``pair_weights_matrix`` is provided.
    pair_weights_matrix:
        Optional 2D non-negative matrix of shape ``(n, n)`` overriding pair weights
        and restricting active pairs to non-zero entries (intersected with
        ``y[:, None] > y[None, :]``, or with ``custom_pair_mask`` when supplied).
    truncation_k:
        Optional positive rank cutoff; items ranked below ``truncation_k`` receive
        zero discount and ``IDCG`` is truncated at ``truncation_k``.
    custom_pair_mask:
        Optional 2D boolean mask of shape ``(n, n)`` overriding the default
        ``y[:, None] > y[None, :]`` pair mask (diagonal is always forced False).
    use_delta_ndcg:
        When True (default), multiplies each pair weight by exact O(1) swap
        ``|delta NDCG_ij|``. When False, uses ``1.0`` (pure pairwise RankNet /
        Propensity SVM-Rank style).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(grad, hess)`` float64 arrays of shape ``(n,)``.
    """
    y_arr = _validate_1d_finite(y, "y", nonneg=True)
    s_arr = _validate_1d_finite(scores, "scores", nonneg=False)
    if y_arr.size != s_arr.size:
        raise ValueError(f"Length mismatch: len(y)={y_arr.size} != len(scores)={s_arr.size}")
    sigma_val = _validate_positive_float(sigma, "sigma")
    k_val = _validate_positive_int_or_none(truncation_k, "truncation_k")
    n = y_arr.size

    ips_arr: np.ndarray | None = None
    if ips_weights is not None:
        ips_arr = _validate_1d_finite(ips_weights, "ips_weights", nonneg=True)
        if ips_arr.size != n:
            raise ValueError(
                f"Length mismatch: len(ips_weights)={ips_arr.size} != len(y)={n}"
            )

    pwm_arr: np.ndarray | None = None
    if pair_weights_matrix is not None:
        pwm_arr = np.asarray(pair_weights_matrix, dtype=np.float64)
        if pwm_arr.shape != (n, n):
            raise ValueError(
                f"pair_weights_matrix must have shape {(n, n)}, got {pwm_arr.shape}"
            )
        if pwm_arr.size > 0 and not np.all(np.isfinite(pwm_arr)):
            raise ValueError("pair_weights_matrix contains non-finite values (NaN or Inf)")
        if pwm_arr.size > 0 and np.any(pwm_arr < 0.0):
            raise ValueError("pair_weights_matrix must be non-negative")

    mask_arr: np.ndarray | None = None
    if custom_pair_mask is not None:
        mask_arr = np.asarray(custom_pair_mask, dtype=bool)
        if mask_arr.shape != (n, n):
            raise ValueError(
                f"custom_pair_mask must have shape {(n, n)}, got {mask_arr.shape}"
            )

    if use_delta_ndcg and n > 0 and float(np.max(y_arr)) > 1000.0:
        raise ValueError(
            f"Exponential gain 2^y - 1 would overflow float64 for max(y)={np.max(y_arr)}"
        )

    zeros = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return zeros, zeros.copy()

    delta_ndcg: np.ndarray | None = None
    if use_delta_ndcg:
        gains = np.expm1(y_arr * _LOG2)
        idcg = _compute_idcg(gains, truncation_k=k_val)
        if idcg <= 0.0:
            return zeros, zeros.copy()
        discounts = _ranks_and_discounts(s_arr, truncation_k=k_val)
        gain_diff = gains[:, None] - gains[None, :]
        disc_diff = discounts[:, None] - discounts[None, :]
        delta_ndcg = np.abs(gain_diff * disc_diff) / idcg

    if mask_arr is not None:
        mask = mask_arr.copy()
        np.fill_diagonal(mask, False)
    else:
        mask = y_arr[:, None] > y_arr[None, :]

    pair_w: np.ndarray | None
    if pwm_arr is not None:
        pair_w = pwm_arr
        mask = mask & (pair_w != 0.0)
    elif ips_arr is not None:
        pair_w = np.broadcast_to(ips_arr[:, None], (n, n))
        mask = mask & (pair_w != 0.0)
    else:
        pair_w = None

    if not np.any(mask):
        return zeros, zeros.copy()

    if delta_ndcg is not None:
        w_pair = delta_ndcg if pair_w is None else (pair_w * delta_ndcg)
    else:
        w_pair = np.ones((n, n), dtype=np.float64) if pair_w is None else pair_w

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        s_diff = s_arr[:, None] - s_arr[None, :]
        neg_scaled = -sigma_val * s_diff
        rho = expit(neg_scaled)
        one_minus_rho = expit(-neg_scaled)

        active_w = np.where(mask, w_pair, 0.0)
        lambda_mat = np.where(mask, -sigma_val * rho * active_w, 0.0)

        sigma_sq = sigma_val * sigma_val
        if np.isfinite(sigma_sq):
            hess_mat = np.where(mask, sigma_sq * rho * one_minus_rho * active_w, 0.0)
        else:
            hess_prod = rho * one_minus_rho
            raw_h = (sigma_val * rho) * (sigma_val * one_minus_rho) * active_w
            hess_mat = np.where(mask & (hess_prod > 0.0), raw_h, 0.0)

        if not np.all(np.isfinite(lambda_mat)):
            lambda_mat = np.nan_to_num(
                lambda_mat, nan=0.0, posinf=_SAFE_FINITE_CAP, neginf=-_SAFE_FINITE_CAP
            )
        lambda_mat = np.clip(lambda_mat, -_SAFE_FINITE_CAP, _SAFE_FINITE_CAP)
        if not np.all(np.isfinite(hess_mat)):
            hess_mat = np.nan_to_num(
                hess_mat, nan=0.0, posinf=_SAFE_FINITE_CAP, neginf=0.0
            )
        hess_mat = np.clip(hess_mat, 0.0, _SAFE_FINITE_CAP)

        grad = np.sum(lambda_mat, axis=1) - np.sum(lambda_mat, axis=0)
        hess = np.sum(hess_mat, axis=1) + np.sum(hess_mat, axis=0)

    if not np.all(np.isfinite(grad)):
        grad = np.nan_to_num(grad, nan=0.0, posinf=_SAFE_FINITE_CAP, neginf=-_SAFE_FINITE_CAP)
    grad = np.clip(grad, -_SAFE_FINITE_CAP, _SAFE_FINITE_CAP)
    if not np.all(np.isfinite(hess)):
        hess = np.nan_to_num(hess, nan=0.0, posinf=_SAFE_FINITE_CAP, neginf=0.0)
    hess = np.clip(hess, 0.0, _SAFE_FINITE_CAP)

    return grad.astype(np.float64, copy=False), hess.astype(np.float64, copy=False)


class FromScratchLambdaMART:
    """From-scratch LambdaMART using vectorized pairwise lambdas and Newton leaf updates.

    Fits ``sklearn.tree.DecisionTreeRegressor`` base learners to pseudo-residuals
    ``-g`` and replaces each leaf prediction with the exact second-order Newton step
    ``-sum(g[leaf]) / (sum(h[leaf]) + reg_lambda)``, clipped to
    ``[-max_leaf_step, max_leaf_step]``.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int | None = 4,
        min_samples_leaf: int = 10,
        sigma: float = 1.0,
        reg_lambda: float = 1.0,
        max_leaf_step: float | None = 10.0,
        truncation_k: int | None = None,
        use_delta_ndcg: bool = True,
        max_features: int | float | str | None = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = int(_validate_positive_int_or_none(n_estimators, "n_estimators"))  # type: ignore[arg-type]
        if n_estimators is None:
            raise ValueError("n_estimators must be a positive integer")
        self.learning_rate = _validate_positive_float(learning_rate, "learning_rate")
        self.max_depth = _validate_positive_int_or_none(max_depth, "max_depth")
        min_leaf = _validate_positive_int_or_none(min_samples_leaf, "min_samples_leaf")
        if min_leaf is None:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.min_samples_leaf = min_leaf
        self.sigma = _validate_positive_float(sigma, "sigma")
        self.reg_lambda = _validate_nonneg_float(reg_lambda, "reg_lambda")
        self.max_leaf_step = (
            None if max_leaf_step is None else _validate_positive_float(max_leaf_step, "max_leaf_step")
        )
        self.truncation_k = _validate_positive_int_or_none(truncation_k, "truncation_k")
        self.use_delta_ndcg = bool(use_delta_ndcg)
        self.max_features = max_features
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
        self.seed = int(seed)

        self.trees_: list[DecisionTreeRegressor] = []
        self.history_: list[dict[str, Any]] = []
        self.train_time_s_: float = 0.0
        self.total_fit_time_s_: float = 0.0
        self.grad_diagnostics_: dict[str, Any] = {}
        self.n_features_in_: int | None = None
        self.is_fitted_: bool = False

    def _precompute_session_groups(
        self,
        groups: list[np.ndarray],
        click_arr: np.ndarray,
        n_sessions_val: int,
        ips_arr: np.ndarray | None,
    ) -> list[dict[str, Any]]:
        """Precompute static session-level click pair masks and base weights per query."""
        session_data: list[dict[str, Any]] = []
        m_float = float(n_sessions_val)
        for idx in groups:
            c_q = click_arr[idx]
            p_q = c_q / m_float
            mask_q = (c_q[:, None] > 0.0) & (c_q[None, :] < m_float)
            np.fill_diagonal(mask_q, False)
            ips_q = np.ones(idx.size, dtype=np.float64) if ips_arr is None else ips_arr[idx]
            base_w_q = (p_q * ips_q)[:, None] * (1.0 - p_q)[None, :]
            y_bin_q = (c_q > 0.0).astype(np.float64)
            idcg_q = _compute_idcg(y_bin_q, truncation_k=self.truncation_k)
            session_data.append(
                {
                    "idx": idx,
                    "mask": mask_q,
                    "base_w": base_w_q,
                    "y_bin": y_bin_q,
                    "idcg": idcg_q,
                }
            )
        return session_data

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        qids: np.ndarray,
        ips_weights: np.ndarray | None = None,
        click_counts: np.ndarray | None = None,
        n_sessions: int | None = None,
        eval_set: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> FromScratchLambdaMART:
        """Fit the LambdaMART ensemble without ever crossing query boundaries.

        Supports unsorted, non-contiguous ``qids`` and preserves exact input row
        alignment for gradient aggregation, tree updates, and ``predict``.
        """
        t_total_start = time.perf_counter()
        X_arr = _validate_features(X)
        y_arr = _validate_1d_finite(y, "y", nonneg=True)
        q_arr = np.asarray(qids)
        if q_arr.ndim != 1:
            raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
        n_samples, n_features = X_arr.shape
        if not (y_arr.size == n_samples and q_arr.size == n_samples):
            raise ValueError(
                f"Length mismatch: X={n_samples}, y={y_arr.size}, qids={q_arr.size}"
            )

        ips_arr: np.ndarray | None = None
        if ips_weights is not None:
            ips_arr = _validate_1d_finite(ips_weights, "ips_weights", nonneg=True)
            if ips_arr.size != n_samples:
                raise ValueError(
                    f"Length mismatch: ips_weights={ips_arr.size} != n_samples={n_samples}"
                )

        if (click_counts is None) != (n_sessions is None):
            raise ValueError("click_counts and n_sessions must either both be provided or both be None")

        click_arr: np.ndarray | None = None
        n_sessions_val: int | None = None
        if click_counts is not None and n_sessions is not None:
            n_sessions_val = _validate_positive_int_or_none(n_sessions, "n_sessions")
            assert n_sessions_val is not None
            click_arr = _validate_1d_finite(click_counts, "click_counts", nonneg=True)
            if click_arr.size != n_samples:
                raise ValueError(
                    f"Length mismatch: click_counts={click_arr.size} != n_samples={n_samples}"
                )
            if np.any(click_arr > float(n_sessions_val)):
                raise ValueError(
                    f"click_counts exceeds n_sessions={n_sessions_val} "
                    f"(max={float(np.max(click_arr))})"
                )

        X_val: np.ndarray | None = None
        y_val: np.ndarray | None = None
        q_val: np.ndarray | None = None
        val_scores: np.ndarray | None = None
        if eval_set is not None:
            if len(eval_set) != 3:
                raise ValueError("eval_set must be a 3-tuple (X_val, y_val, qids_val)")
            X_val = _validate_features(eval_set[0], expected_n_features=n_features)
            y_val = _validate_1d_finite(eval_set[1], "y_val", nonneg=True)
            q_val = np.asarray(eval_set[2])
            if q_val.ndim != 1 or not (y_val.size == X_val.shape[0] == q_val.size):
                raise ValueError(
                    f"eval_set shape mismatch: X_val={X_val.shape[0]}, y_val={y_val.size}, qids_val={q_val.shape}"
                )
            val_scores = np.zeros(X_val.shape[0], dtype=np.float64)

        groups = _group_ranges(q_arr)
        session_data = (
            self._precompute_session_groups(groups, click_arr, n_sessions_val, ips_arr)
            if click_arr is not None and n_sessions_val is not None
            else None
        )

        self.trees_ = []
        self.history_ = []
        self.n_features_in_ = n_features
        train_scores = np.zeros(n_samples, dtype=np.float64)
        total_fit_elapsed = 0.0
        n_skipped = 0

        for t in range(self.n_estimators):
            t_iter_start = time.perf_counter()
            grads = np.zeros(n_samples, dtype=np.float64)
            hess = np.zeros(n_samples, dtype=np.float64)

            if session_data is not None:
                for sd in session_data:
                    idx = sd["idx"]
                    mask_q = sd["mask"]
                    idcg_q = sd["idcg"]
                    if idcg_q <= 0.0 or not np.any(mask_q):
                        continue
                    s_q = train_scores[idx]
                    if self.use_delta_ndcg:
                        discounts = _ranks_and_discounts(s_q, truncation_k=self.truncation_k)
                        delta_pair = np.abs(discounts[:, None] - discounts[None, :]) / idcg_q
                        w_mat = sd["base_w"] * delta_pair
                    else:
                        w_mat = sd["base_w"]
                    g_q, h_q = compute_query_lambdas(
                        sd["y_bin"],
                        s_q,
                        sigma=self.sigma,
                        pair_weights_matrix=w_mat,
                        truncation_k=self.truncation_k,
                        custom_pair_mask=mask_q,
                        use_delta_ndcg=False,
                    )
                    grads[idx] = g_q
                    hess[idx] = h_q
            else:
                for idx in groups:
                    ips_q = None if ips_arr is None else ips_arr[idx]
                    g_q, h_q = compute_query_lambdas(
                        y_arr[idx],
                        train_scores[idx],
                        sigma=self.sigma,
                        ips_weights=ips_q,
                        truncation_k=self.truncation_k,
                        use_delta_ndcg=self.use_delta_ndcg,
                    )
                    grads[idx] = g_q
                    hess[idx] = h_q

            abs_grads = np.abs(grads)
            max_abs_grad = float(np.max(abs_grads))
            mean_abs_grad = float(np.mean(abs_grads))
            if max_abs_grad > 0.0 and np.isfinite(max_abs_grad):
                g_scaled = grads / max_abs_grad
                grad_std = float(max_abs_grad * np.std(g_scaled))
            else:
                grad_std = 0.0 if max_abs_grad == 0.0 else float("inf")
            abs_hess = np.abs(hess)
            max_abs_hess = float(np.max(abs_hess))
            mean_abs_hess = float(np.mean(abs_hess))
            n_active = int(np.sum(abs_grads > 0.0))

            if max_abs_grad == 0.0 or not np.isfinite(max_abs_grad):
                iter_elapsed = time.perf_counter() - t_iter_start
                total_fit_elapsed += iter_elapsed
                t_eval_start = time.perf_counter()
                train_ndcg = mean_ndcg_at_k(y_arr, train_scores, q_arr, k=10)
                rec: dict[str, Any] = {
                    "iteration": int(t),
                    "train_ndcg@10": float(train_ndcg),
                    "iter_time_s": float(iter_elapsed),
                    "max_abs_grad": 0.0 if max_abs_grad == 0.0 else float("inf"),
                    "mean_abs_grad": 0.0 if max_abs_grad == 0.0 else float(mean_abs_grad),
                    "grad_std": 0.0 if max_abs_grad == 0.0 else float(grad_std),
                    "max_abs_hess": 0.0 if max_abs_grad == 0.0 else float(max_abs_hess),
                    "mean_abs_hess": 0.0 if max_abs_grad == 0.0 else float(mean_abs_hess),
                    "n_active_grad_docs": int(n_active),
                    "skipped": True,
                }
                if X_val is not None and y_val is not None and q_val is not None and val_scores is not None:
                    rec["val_ndcg@10"] = float(mean_ndcg_at_k(y_val, val_scores, q_val, k=10))
                rec["eval_time_s"] = float(time.perf_counter() - t_eval_start)
                self.history_.append(rec)
                n_skipped += 1
                # With unchanged scores, subsequent iterations would see identical zero gradients.
                break

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.seed + t,
            )
            tree.fit(X_arr, -grads)

            leaf_ids = tree.apply(X_arr)
            n_nodes = tree.tree_.node_count
            sum_g = np.bincount(leaf_ids, weights=grads, minlength=n_nodes)
            sum_h = np.bincount(leaf_ids, weights=hess, minlength=n_nodes)
            unique_leaves = np.unique(leaf_ids)
            denom = sum_h[unique_leaves] + self.reg_lambda
            safe_denom = np.where(denom > 0.0, denom, 1.0)
            leaf_steps = np.where(denom > 0.0, -sum_g[unique_leaves] / safe_denom, 0.0)
            if self.max_leaf_step is not None:
                leaf_steps = np.clip(leaf_steps, -self.max_leaf_step, self.max_leaf_step)
            tree.tree_.value[unique_leaves, 0, 0] = leaf_steps

            self.trees_.append(tree)
            train_scores += self.learning_rate * tree.tree_.value[leaf_ids, 0, 0]
            iter_elapsed = time.perf_counter() - t_iter_start
            total_fit_elapsed += iter_elapsed

            t_eval_start = time.perf_counter()
            train_ndcg = mean_ndcg_at_k(y_arr, train_scores, q_arr, k=10)
            rec = {
                "iteration": int(t),
                "train_ndcg@10": float(train_ndcg),
                "iter_time_s": float(iter_elapsed),
                "max_abs_grad": float(max_abs_grad),
                "mean_abs_grad": float(mean_abs_grad),
                "grad_std": float(grad_std),
                "max_abs_hess": float(max_abs_hess),
                "mean_abs_hess": float(mean_abs_hess),
                "n_active_grad_docs": int(n_active),
                "skipped": False,
            }
            if X_val is not None and y_val is not None and q_val is not None and val_scores is not None:
                val_scores += self.learning_rate * tree.predict(X_val)
                rec["val_ndcg@10"] = float(mean_ndcg_at_k(y_val, val_scores, q_val, k=10))
            rec["eval_time_s"] = float(time.perf_counter() - t_eval_start)
            self.history_.append(rec)

        self.train_time_s_ = float(total_fit_elapsed)
        self.total_fit_time_s_ = float(time.perf_counter() - t_total_start)
        per_max_g = [float(h["max_abs_grad"]) for h in self.history_]
        per_std_g = [float(h["grad_std"]) for h in self.history_]
        per_max_h = [float(h["max_abs_hess"]) for h in self.history_]
        self.grad_diagnostics_ = {
            "n_iterations_run": int(len(self.history_)),
            "n_trees_fit": int(len(self.trees_)),
            "n_iterations_skipped": int(n_skipped),
            "max_abs_grad_overall": float(max(per_max_g)) if per_max_g else 0.0,
            "mean_abs_grad_overall": (
                float(np.mean([h["mean_abs_grad"] for h in self.history_])) if self.history_ else 0.0
            ),
            "max_grad_std_overall": float(max(per_std_g)) if per_std_g else 0.0,
            "max_abs_hess_overall": float(max(per_max_h)) if per_max_h else 0.0,
            "grad_max_iter0": float(per_max_g[0]) if per_max_g else 0.0,
            "grad_max_last": float(per_max_g[-1]) if per_max_g else 0.0,
            "per_iteration_max_abs_grad": per_max_g,
            "per_iteration_grad_std": per_std_g,
            "per_iteration_max_abs_hess": per_max_h,
        }
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict float64 ranking scores aligned to the input row order of ``X``."""
        if not self.is_fitted_:
            raise RuntimeError("FromScratchLambdaMART is not fitted yet. Call fit() first.")
        X_arr = _validate_features(X, expected_n_features=self.n_features_in_, allow_empty=True)
        scores = np.zeros(X_arr.shape[0], dtype=np.float64)
        if X_arr.shape[0] == 0 or not self.trees_:
            return scores
        for tree in self.trees_:
            scores += self.learning_rate * tree.predict(X_arr)
        return scores


class PointwiseMSERanker:
    """Pointwise MSE gradient boosting ranker matched to LambdaMART's tree budget.

    Uses ``sklearn.tree.DecisionTreeRegressor`` directly (rather than
    ``GradientBoostingRegressor``) so ``NaN`` features are handled natively and
    the base learner matches ``FromScratchLambdaMART`` apples-to-apples.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int | None = 4,
        min_samples_leaf: int = 10,
        max_features: int | float | str | None = None,
        seed: int = 42,
    ) -> None:
        n_est = _validate_positive_int_or_none(n_estimators, "n_estimators")
        if n_est is None:
            raise ValueError("n_estimators must be a positive integer")
        self.n_estimators = n_est
        self.learning_rate = _validate_positive_float(learning_rate, "learning_rate")
        self.max_depth = _validate_positive_int_or_none(max_depth, "max_depth")
        min_leaf = _validate_positive_int_or_none(min_samples_leaf, "min_samples_leaf")
        if min_leaf is None:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.min_samples_leaf = min_leaf
        self.max_features = max_features
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
        self.seed = int(seed)

        self.trees_: list[DecisionTreeRegressor] = []
        self.base_score_: float = 0.0
        self.train_time_s_: float = 0.0
        self.n_features_in_: int | None = None
        self.is_fitted_: bool = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        qids: np.ndarray | None = None,
    ) -> PointwiseMSERanker:
        """Fit pointwise squared-error boosting ignoring query grouping."""
        X_arr = _validate_features(X)
        y_arr = _validate_1d_finite(y, "y", nonneg=False)
        if y_arr.size != X_arr.shape[0]:
            raise ValueError(f"Length mismatch: X={X_arr.shape[0]}, y={y_arr.size}")
        if qids is not None:
            q_arr = np.asarray(qids)
            if q_arr.ndim != 1 or q_arr.size != X_arr.shape[0]:
                raise ValueError(f"qids must be 1D of length {X_arr.shape[0]}, got shape {q_arr.shape}")

        t0 = time.perf_counter()
        self.trees_ = []
        self.base_score_ = float(np.mean(y_arr))
        pred = np.full(X_arr.shape[0], self.base_score_, dtype=np.float64)
        for t in range(self.n_estimators):
            residuals = y_arr - pred
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=self.seed + t,
            )
            tree.fit(X_arr, residuals)
            self.trees_.append(tree)
            pred += self.learning_rate * tree.predict(X_arr)
        self.train_time_s_ = float(time.perf_counter() - t0)
        self.n_features_in_ = int(X_arr.shape[1])
        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict float64 relevance estimates aligned to input row order."""
        if not self.is_fitted_:
            raise RuntimeError("PointwiseMSERanker is not fitted yet. Call fit() first.")
        X_arr = _validate_features(X, expected_n_features=self.n_features_in_, allow_empty=True)
        scores = np.full(X_arr.shape[0], self.base_score_, dtype=np.float64)
        if X_arr.shape[0] == 0 or not self.trees_:
            return scores
        for tree in self.trees_:
            scores += self.learning_rate * tree.predict(X_arr)
        return scores


def _sort_by_qid_with_groups(
    X: np.ndarray, y: np.ndarray, qids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return stably sorted (X, y, qids, group_sizes, inverse_perm) for LightGBM."""
    order = np.argsort(qids, kind="mergesort")
    sorted_q = qids[order]
    boundaries = np.flatnonzero(sorted_q[1:] != sorted_q[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [sorted_q.size]))
    group_sizes = (ends - starts).astype(np.int64)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size)
    return X[order], y[order], sorted_q, group_sizes, inv_order


def _unpack_mslr_split(split_obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (X, y, qids) arrays from a tuple or mapping returned by load_mslr_split."""
    if isinstance(split_obj, dict):
        X = np.asarray(split_obj["X"], dtype=np.float64)
        y = np.asarray(split_obj["y"], dtype=np.float64)
        qids = np.asarray(split_obj["qids"])
        return X, y, qids
    if isinstance(split_obj, (tuple, list)) and len(split_obj) == 3:
        return (
            np.asarray(split_obj[0], dtype=np.float64),
            np.asarray(split_obj[1], dtype=np.float64),
            np.asarray(split_obj[2]),
        )
    raise TypeError(
        f"Unsupported load_mslr_split return type: {type(split_obj).__name__}. "
        "Expected (X, y, qids) tuple or dict with keys {'X', 'y', 'qids'}."
    )


def run_phase2_benchmark(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Benchmark Pointwise MSE, From-Scratch LambdaMART, and LightGBM lambdarank on MSLR-WEB10K."""
    import lightgbm as lgb

    from ltr.data_mslr import load_mslr_split

    cfg = load_config() if config is None else config
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    ds_cfg = cfg.get("datasets", {})
    lm_cfg = cfg.get("lambdamart", {})
    prof_cfg = cfg.get("profiling", {})

    train_queries = int(ds_cfg.get("mslr_dev_queries", 500))
    val_queries = int(ds_cfg.get("mslr_val_queries", 500))
    test_queries = int(ds_cfg.get("mslr_test_queries", 1000))
    max_ram_gb = float(prof_cfg.get("max_ram_gb", 6.0))

    n_estimators = int(lm_cfg.get("n_estimators", 50))
    learning_rate = float(lm_cfg.get("learning_rate", 0.1))
    max_depth = int(lm_cfg.get("max_depth", 4))
    min_samples_leaf = int(lm_cfg.get("min_samples_leaf", 10))
    sigma = float(lm_cfg.get("sigma", 1.0))
    reg_lambda = float(lm_cfg.get("reg_lambda", 1.0))
    max_leaf_step = float(lm_cfg.get("max_leaf_step", 10.0))
    truncation_k = lm_cfg.get("truncation_k", None)
    if truncation_k is not None:
        truncation_k = int(truncation_k)

    with PeakMemoryTracker(max_ram_gb=max_ram_gb, enforce_cap=False) as mem:
        X_train, y_train, q_train = _unpack_mslr_split(
            load_mslr_split("train", max_queries=train_queries)
        )
        X_val, y_val, q_val = _unpack_mslr_split(
            load_mslr_split("val", max_queries=val_queries)
        )
        X_test, y_test, q_test = _unpack_mslr_split(
            load_mslr_split("test", max_queries=test_queries)
        )
        assert_zero_query_leakage(q_train, q_val, q_test)

        # 1. Pointwise MSE baseline
        pointwise = PointwiseMSERanker(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            seed=seed,
        )
        pointwise.fit(X_train, y_train, q_train)
        pw_val_pred = pointwise.predict(X_val)
        pw_test_pred = pointwise.predict(X_test)
        pw_val_metrics = evaluate_ranking_predictions(y_val, pw_val_pred, q_val, ks=(5, 10))
        pw_test_metrics = evaluate_ranking_predictions(y_test, pw_test_pred, q_test, ks=(5, 10))

        # 2. From-scratch vectorized LambdaMART
        scratch = FromScratchLambdaMART(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            sigma=sigma,
            reg_lambda=reg_lambda,
            max_leaf_step=max_leaf_step,
            truncation_k=truncation_k,
            seed=seed,
        )
        scratch.fit(X_train, y_train, q_train, eval_set=(X_val, y_val, q_val))
        sc_val_pred = scratch.predict(X_val)
        sc_test_pred = scratch.predict(X_test)
        sc_val_metrics = evaluate_ranking_predictions(y_val, sc_val_pred, q_val, ks=(5, 10))
        sc_test_metrics = evaluate_ranking_predictions(y_test, sc_test_pred, q_test, ks=(5, 10))

        # 3. Reference LightGBM lambdarank (allowed only in Phase 2 benchmark and Phase 5)
        X_tr_s, y_tr_s, _, g_tr, _ = _sort_by_qid_with_groups(X_train, y_train, q_train)
        X_va_s, y_va_s, _, g_va, inv_va = _sort_by_qid_with_groups(X_val, y_val, q_val)
        X_te_s, y_te_s, _, _, inv_te = _sort_by_qid_with_groups(X_test, y_test, q_test)
        lgb_params: dict[str, Any] = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [5, 10],
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "num_leaves": min(2 ** max_depth, 31),
            "min_child_samples": min_samples_leaf,
            "reg_lambda": reg_lambda,
            "random_state": seed,
            "n_jobs": 1,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        lgb_model = lgb.LGBMRanker(**lgb_params)
        t_lgb_start = time.perf_counter()
        lgb_model.fit(
            X_tr_s,
            y_tr_s,
            group=g_tr,
            eval_X=X_va_s,
            eval_y=y_va_s,
            eval_group=[g_va],
        )
        lgb_train_time_s = float(time.perf_counter() - t_lgb_start)
        lgb_val_pred = np.asarray(lgb_model.predict(X_va_s), dtype=np.float64)[inv_va]
        lgb_test_pred = np.asarray(lgb_model.predict(X_te_s), dtype=np.float64)[inv_te]
        lgb_val_metrics = evaluate_ranking_predictions(y_val, lgb_val_pred, q_val, ks=(5, 10))
        lgb_test_metrics = evaluate_ranking_predictions(y_test, lgb_test_pred, q_test, ks=(5, 10))

    speed_ratio = (
        float(scratch.train_time_s_ / lgb_train_time_s) if lgb_train_time_s > 0.0 else 0.0
    )
    payload: dict[str, Any] = {
        "dataset": "MSLR-WEB10K Fold 1",
        "splits": {
            "train_queries": int(np.unique(q_train).size),
            "train_docs": int(y_train.size),
            "val_queries": int(np.unique(q_val).size),
            "val_docs": int(y_val.size),
            "test_queries": int(np.unique(q_test).size),
            "test_docs": int(y_test.size),
            "n_features": int(X_train.shape[1]),
        },
        "hyperparameters": {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "sigma": sigma,
            "reg_lambda": reg_lambda,
            "max_leaf_step": max_leaf_step,
            "truncation_k": truncation_k,
            "lgbm_num_leaves": lgb_params["num_leaves"],
            "lgbm_n_jobs": lgb_params["n_jobs"],
        },
        "models": {
            "pointwise_mse": {
                "train_time_s": round(pointwise.train_time_s_, 4),
                "val": pw_val_metrics,
                "test": pw_test_metrics,
            },
            "from_scratch_lambdamart": {
                "train_time_s": round(scratch.train_time_s_, 4),
                "total_fit_time_with_eval_s": round(scratch.total_fit_time_s_, 4),
                "val": sc_val_metrics,
                "test": sc_test_metrics,
                "grad_diagnostics": scratch.grad_diagnostics_,
                "history": scratch.history_,
            },
            "lightgbm_lambdarank": {
                "train_time_s": round(lgb_train_time_s, 4),
                "val": lgb_val_metrics,
                "test": lgb_test_metrics,
            },
        },
        "comparison": {
            "speed_ratio_scratch_over_lgbm": round(speed_ratio, 2),
            "test_ndcg10_scratch_minus_pointwise": round(
                float(sc_test_metrics["ndcg@10"]) - float(pw_test_metrics["ndcg@10"]), 6
            ),
            "test_ndcg10_lgbm_minus_scratch": round(
                float(lgb_test_metrics["ndcg@10"]) - float(sc_test_metrics["ndcg@10"]), 6
            ),
            "why_lightgbm_is_faster": (
                "LightGBM bins continuous features into 255 discrete histograms once upfront and "
                "computes exact lambdas, Hessians, and leaf-wise splits inside compiled C++ loops "
                "over contiguous memory using histogram subtraction (sibling = parent - child). "
                "By contrast, the from-scratch Python LambdaMART recomputes dense O(n^2) NumPy "
                "pairwise matrices per query each iteration and calls scikit-learn's exact greedy "
                "float64 sort-based DecisionTreeRegressor split search from scratch every tree, "
                "incurring Python dispatch and repeated feature-sorting overhead."
            ),
        },
        "memory_tracker": {
            "start_ram_gb": round(mem.start_ram_gb, 4),
            "peak_ram_gb": round(mem.peak_ram_gb, 4),
            "end_ram_gb": round(mem.end_ram_gb, 4),
            "delta_ram_gb": round(mem.delta_ram_gb, 4),
        },
    }
    report_path = save_phase_report(
        phase=2,
        payload=payload,
        seed=seed,
        peak_ram_gb=mem.peak_ram_gb,
        max_ram_gb=max_ram_gb,
    )
    payload["report_path"] = str(report_path)
    return payload
