"""Unbiased Learning-to-Rank via Inverse Propensity Scoring (IPS) and clipping sweeps.

Uses only our from-scratch LambdaMART (`ltr.lambdamart.FromScratchLambdaMART`) and
the weak scikit-learn logging policy from `ltr.click_sim`; never imports LightGBM.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Sequence

import numpy as np

from ltr.click_sim import (
    simulate_pbm_clicks,
    split_disjoint_train_queries,
    train_weak_logging_ranker,
)
from ltr.metrics import evaluate_ranking_predictions
from ltr.utils import PeakMemoryTracker, load_config, save_phase_report, set_global_seed

logger = logging.getLogger(__name__)


def _validate_non_bool_finite_scalar(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real scalar, got {type(value).__name__}")
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def compute_ips_weights(
    propensities: np.ndarray | Sequence[float],
    clip_tau: float | None = None,
) -> np.ndarray:
    """Compute Inverse Propensity Scoring weights ``1 / max(p_i, clip_tau)``.

    Raises ValueError for non-finite or non-positive propensities, or invalid ``clip_tau``
    outside ``(0, 1]``.
    """
    tau: float | None = None
    if clip_tau is not None:
        tau = _validate_non_bool_finite_scalar(clip_tau, "clip_tau")
        if not (0.0 < tau <= 1.0):
            raise ValueError(f"clip_tau must satisfy 0 < clip_tau <= 1, got {tau}")

    p = np.asarray(propensities, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"propensities must be 1D, got shape {p.shape}")
    if p.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("propensities contains non-finite values (NaN or Inf)")
    if np.any(p <= 0.0):
        raise ValueError(f"propensities must all be strictly > 0, got min={float(np.min(p))}")
    if np.any(p > 1.0):
        raise ValueError(f"propensities must be probabilities in (0, 1], got max={float(np.max(p))}")

    denom = p if tau is None else np.maximum(p, tau)
    with np.errstate(over="ignore"):
        weights = 1.0 / denom
    if not np.all(np.isfinite(weights)):
        raise ValueError(
            f"IPS weight overflow for min denominator {float(np.min(denom)):.3e}; pass clip_tau > 0"
        )
    return weights


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    cum_w = np.cumsum(weights[order])
    total = float(cum_w[-1])
    target = q * total
    idx = int(np.searchsorted(cum_w, target, side="left"))
    idx = min(idx, sorted_v.size - 1)
    return float(sorted_v[idx])


def compute_weight_diagnostics(
    ips_weights: np.ndarray | Sequence[float],
    click_counts: np.ndarray | Sequence[int | float],
) -> dict[str, float | int]:
    """Compute Effective Sample Size (ESS) and dispersion stats over realized clicks."""
    w = np.asarray(ips_weights, dtype=np.float64)
    c = np.asarray(click_counts, dtype=np.float64)
    if w.ndim != 1 or c.ndim != 1:
        raise ValueError(
            f"ips_weights and click_counts must be 1D, got shapes {w.shape} and {c.shape}"
        )
    if w.size != c.size:
        raise ValueError(
            f"Length mismatch: len(ips_weights)={w.size} != len(click_counts)={c.size}"
        )
    if w.size > 0 and not np.all(np.isfinite(w)):
        raise ValueError("ips_weights contains non-finite values (NaN or Inf)")
    if c.size > 0 and not np.all(np.isfinite(c)):
        raise ValueError("click_counts contains non-finite values (NaN or Inf)")
    if w.size > 0 and np.any(w < 0.0):
        raise ValueError(f"ips_weights must be >= 0, got min={float(np.min(w))}")
    if c.size > 0 and np.any(c < 0.0):
        raise ValueError(f"click_counts must be >= 0, got min={float(np.min(c))}")

    total_clicks_f = float(np.sum(c)) if c.size > 0 else 0.0
    if w.size == 0 or total_clicks_f <= 0.0:
        return {
            "total_clicks": 0,
            "n_clicked_docs": 0,
            "ess": 0.0,
            "ess_ratio": 0.0,
            "max_weight": 0.0,
            "min_weight": 0.0,
            "p95_weight": 0.0,
            "p99_weight": 0.0,
            "mean_weight": 0.0,
            "weight_std": 0.0,
        }

    mask = c > 0.0
    w_clk = w[mask]
    c_clk = c[mask]

    # Scale-invariant ESS and std via max-weight normalization (prevents overflow/underflow)
    max_w = float(np.max(w_clk))
    if max_w > 0.0:
        w_norm = w_clk / max_w
        sum_wn = float(np.sum(c_clk * w_norm))
        sum_wn2 = float(np.sum(c_clk * (w_norm * w_norm)))
        ess = float((sum_wn * sum_wn) / sum_wn2) if sum_wn2 > 0.0 else 0.0
        ess_ratio = float(ess / total_clicks_f)
        mean_wn = float(sum_wn / total_clicks_f)
        mean_w = float(max_w * mean_wn)
        var_wn = float(np.sum(c_clk * ((w_norm - mean_wn) ** 2)) / total_clicks_f)
        weight_std = float(max_w * np.sqrt(max(0.0, var_wn)))
    else:
        ess = 0.0
        ess_ratio = 0.0
        mean_w = 0.0
        weight_std = 0.0

    total_clicks_out: int | float = (
        int(round(total_clicks_f)) if float(total_clicks_f).is_integer() else total_clicks_f
    )
    return {
        "total_clicks": total_clicks_out,
        "n_clicked_docs": int(w_clk.size),
        "ess": ess,
        "ess_ratio": ess_ratio,
        "max_weight": max_w,
        "min_weight": float(np.min(w_clk)),
        "p95_weight": _weighted_quantile(w_clk, c_clk, 0.95),
        "p99_weight": _weighted_quantile(w_clk, c_clk, 0.99),
        "mean_weight": mean_w,
        "weight_std": weight_std,
    }


def _extract_grad_diagnostics(model: Any) -> dict[str, Any]:
    raw = getattr(model, "grad_diagnostics_", None)
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        return {"n_rounds": len(raw), "rounds": raw}
    return {"raw": str(raw)}


def _fit_and_eval_ranker(
    model_kwargs: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    qids_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    qids_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    qids_test: np.ndarray,
    ips_weights: np.ndarray | None = None,
    click_counts: np.ndarray | None = None,
    n_sessions: int | None = None,
) -> dict[str, Any]:
    from ltr.lambdamart import FromScratchLambdaMART

    model = FromScratchLambdaMART(**model_kwargs)
    t0 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        qids_train,
        ips_weights=ips_weights,
        click_counts=click_counts,
        n_sessions=n_sessions,
    )
    fit_time_s = float(time.perf_counter() - t0)

    val_preds = model.predict(X_val)
    test_preds = model.predict(X_test)
    val_metrics = evaluate_ranking_predictions(y_val, val_preds, qids_val, ks=(5, 10))
    test_metrics = evaluate_ranking_predictions(y_test, test_preds, qids_test, ks=(5, 10))
    return {
        "fit_time_s": fit_time_s,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "grad_diagnostics": _extract_grad_diagnostics(model),
    }


def run_phase4_unbiased_benchmark(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Benchmark Oracle, Naive Click, Unclipped IPS, and Clipped IPS LambdaMART across etas."""
    from ltr.data_mslr import assert_zero_query_leakage, load_mslr_split

    cfg = dict(load_config() if config is None else config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    datasets_cfg = cfg.get("datasets", {})
    mslr_dir = datasets_cfg.get("mslr_dir", "data/raw/mslr")
    processed_dir = datasets_cfg.get("processed_dir", "data/processed")

    lm_cfg = cfg.get("lambdamart", {})
    model_kwargs: dict[str, Any] = {
        "n_estimators": int(lm_cfg.get("n_estimators", 50)),
        "learning_rate": float(lm_cfg.get("learning_rate", 0.1)),
        "max_depth": int(lm_cfg.get("max_depth", 4)),
        "min_samples_leaf": int(lm_cfg.get("min_samples_leaf", 10)),
        "sigma": float(lm_cfg.get("sigma", 1.0)),
        "reg_lambda": float(lm_cfg.get("reg_lambda", 1.0)),
        "max_leaf_step": float(lm_cfg.get("max_leaf_step", 10.0)),
        "truncation_k": lm_cfg.get("truncation_k", None),
        "max_features": click_cfg_mf if (click_cfg_mf := cfg.get("click_simulation", {}).get("max_features", "sqrt")) != "all" else None,
        "seed": seed,
    }

    click_cfg = cfg.get("click_simulation", {})
    eta_grid = [float(e) for e in click_cfg.get("eta_grid", [0.5, 1.0, 1.5])]
    clip_grid = [float(t) for t in click_cfg.get("clip_grid", [0.01, 0.05, 0.10, 0.20, 0.50])]
    click_noise_neg = float(click_cfg.get("click_noise_neg", 0.05))
    n_sessions = int(click_cfg.get("n_sessions", 25))
    n_logging = int(click_cfg.get("n_logging_queries", 150))
    n_click_train = int(click_cfg.get("n_click_train_queries", 500))
    n_val = int(click_cfg.get("n_val_queries", 500))
    n_test = int(click_cfg.get("n_test_queries", 1000))
    max_ram_gb = float(cfg.get("profiling", {}).get("max_ram_gb", 6.0))

    t0_total = time.perf_counter()
    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        X_train_raw, y_train_raw, qids_train_raw = load_mslr_split(
            split="train",
            mslr_dir=mslr_dir,
            processed_dir=processed_dir,
            max_queries=n_logging + n_click_train,
            seed=seed,
        )
        splits = split_disjoint_train_queries(
            X_train_raw,
            y_train_raw,
            qids_train_raw,
            n_logging=n_logging,
            n_click_train=n_click_train,
            seed=seed,
        )
        X_log, y_log, qids_log = splits["X_log"], splits["y_log"], splits["qids_log"]
        X_click, y_click, qids_click = splits["X_click"], splits["y_click"], splits["qids_click"]

        X_val, y_val, qids_val = load_mslr_split(
            split="validation",
            mslr_dir=mslr_dir,
            processed_dir=processed_dir,
            max_queries=n_val,
            seed=seed,
        )
        X_test, y_test, qids_test = load_mslr_split(
            split="test",
            mslr_dir=mslr_dir,
            processed_dir=processed_dir,
            max_queries=n_test,
            seed=seed,
        )

        # Hard query-group hygiene check before training any model.
        assert_zero_query_leakage(qids_log, qids_click, qids_val, qids_test)

        # Weak production logging policy (trained solely on disjoint logging_qids).
        logging_model = train_weak_logging_ranker(X_log, y_log, seed=seed)
        log_scores_train = logging_model.predict(X_click)
        log_policy_val = evaluate_ranking_predictions(
            y_val, logging_model.predict(X_val), qids_val, ks=(5, 10)
        )
        log_policy_test = evaluate_ranking_predictions(
            y_test, logging_model.predict(X_test), qids_test, ks=(5, 10)
        )

        # Oracle ceiling: from-scratch LambdaMART trained on true graded labels.
        oracle_result = _fit_and_eval_ranker(
            model_kwargs=model_kwargs,
            X_train=X_click,
            y_train=y_click,
            qids_train=qids_click,
            X_val=X_val,
            y_val=y_val,
            qids_val=qids_val,
            X_test=X_test,
            y_test=y_test,
            qids_test=qids_test,
        )
        oracle_test_ndcg10 = float(oracle_result["test_metrics"]["ndcg@10"])
        logger.info(
            "Phase 4 Oracle Ceiling: val_ndcg@10=%.4f test_ndcg@10=%.4f (%.2fs)",
            oracle_result["val_metrics"]["ndcg@10"],
            oracle_test_ndcg10,
            oracle_result["fit_time_s"],
        )

        eta_benchmarks: dict[str, dict[str, Any]] = {}
        for eta in eta_grid:
            sim = simulate_pbm_clicks(
                y_true=y_click,
                logging_scores=log_scores_train,
                qids=qids_click,
                eta=eta,
                click_noise_neg=click_noise_neg,
                n_sessions=n_sessions,
                seed=seed,
            )
            click_counts = sim["click_counts"]
            y_click_obs = sim["binary_clicks"].astype(np.float64)
            propensities = sim["true_propensities"]

            # 1) Naive click-trained ranker (no propensity weighting).
            naive_result = _fit_and_eval_ranker(
                model_kwargs=model_kwargs,
                X_train=X_click,
                y_train=y_click_obs,
                qids_train=qids_click,
                X_val=X_val,
                y_val=y_val,
                qids_val=qids_val,
                X_test=X_test,
                y_test=y_test,
                qids_test=qids_test,
                ips_weights=None,
                click_counts=click_counts,
                n_sessions=n_sessions,
            )

            # 2) Unclipped IPS ranker (exposes high-variance tail click blow-up).
            unclipped_w = compute_ips_weights(propensities, clip_tau=None)
            unclipped_diag = compute_weight_diagnostics(unclipped_w, click_counts)
            unclipped_result = _fit_and_eval_ranker(
                model_kwargs=model_kwargs,
                X_train=X_click,
                y_train=y_click_obs,
                qids_train=qids_click,
                X_val=X_val,
                y_val=y_val,
                qids_val=qids_val,
                X_test=X_test,
                y_test=y_test,
                qids_test=qids_test,
                ips_weights=unclipped_w,
                click_counts=click_counts,
                n_sessions=n_sessions,
            )
            unclipped_result["weight_diagnostics"] = unclipped_diag

            # 3) Propensity clipping sweep selected strictly on val_qids oracle NDCG@10.
            # Run independent fits concurrently via ThreadPoolExecutor (NumPy & Cython trees release GIL).
            from concurrent.futures import ThreadPoolExecutor

            def _eval_tau(tau_val: float) -> dict[str, Any]:
                clipped_w = compute_ips_weights(propensities, clip_tau=tau_val)
                w_diag = compute_weight_diagnostics(clipped_w, click_counts)
                res = _fit_and_eval_ranker(
                    model_kwargs=model_kwargs,
                    X_train=X_click,
                    y_train=y_click_obs,
                    qids_train=qids_click,
                    X_val=X_val,
                    y_val=y_val,
                    qids_val=qids_val,
                    X_test=X_test,
                    y_test=y_test,
                    qids_test=qids_test,
                    ips_weights=clipped_w,
                    click_counts=click_counts,
                    n_sessions=n_sessions,
                )
                return {
                    "tau": float(tau_val),
                    "max_theoretical_weight": float(1.0 / tau_val),
                    "weight_diagnostics": w_diag,
                    **res,
                }

            with ThreadPoolExecutor(max_workers=min(3, max(1, len(clip_grid)))) as ex:
                clip_curve = list(ex.map(_eval_tau, clip_grid))

            best_clipped = max(
                clip_curve,
                key=lambda r: (float(r["val_metrics"]["ndcg@10"]), float(r["tau"])),
            )
            naive_test_ndcg10 = float(naive_result["test_metrics"]["ndcg@10"])
            unclipped_test_ndcg10 = float(unclipped_result["test_metrics"]["ndcg@10"])
            best_test_ndcg10 = float(best_clipped["test_metrics"]["ndcg@10"])

            eta_key = f"{eta:.1f}"
            eta_benchmarks[eta_key] = {
                "eta": float(eta),
                "click_stats": sim["stats"],
                "naive_click": naive_result,
                "unclipped_ips": unclipped_result,
                "clipping_curve": clip_curve,
                "best_clipped_ips": {
                    "best_tau": float(best_clipped["tau"]),
                    "val_metrics": best_clipped["val_metrics"],
                    "test_metrics": best_clipped["test_metrics"],
                    "weight_diagnostics": best_clipped["weight_diagnostics"],
                    "fit_time_s": best_clipped["fit_time_s"],
                },
                "summary_deltas_test_ndcg10": {
                    "oracle_ceiling": oracle_test_ndcg10,
                    "naive_click": naive_test_ndcg10,
                    "unclipped_ips": unclipped_test_ndcg10,
                    "best_clipped_ips": best_test_ndcg10,
                    "clipped_minus_naive": float(best_test_ndcg10 - naive_test_ndcg10),
                    "clipped_minus_unclipped": float(best_test_ndcg10 - unclipped_test_ndcg10),
                    "unclipped_minus_naive": float(unclipped_test_ndcg10 - naive_test_ndcg10),
                    "oracle_minus_clipped": float(oracle_test_ndcg10 - best_test_ndcg10),
                },
            }
            logger.info(
                "Phase 4 eta=%.1f: naive=%.4f unclipped=%.4f (ESS=%.1f, max_w=%.1f) "
                "best_clipped(tau=%.2f)=%.4f (lift vs naive=%+.4f)",
                eta,
                naive_test_ndcg10,
                unclipped_test_ndcg10,
                unclipped_diag["ess"],
                unclipped_diag["max_weight"],
                best_clipped["tau"],
                best_test_ndcg10,
                best_test_ndcg10 - naive_test_ndcg10,
            )

    elapsed_s = float(time.perf_counter() - t0_total)
    payload: dict[str, Any] = {
        "dataset": "MSLR-WEB10K (Fold 1)",
        "model_family": "FromScratchLambdaMART (no LightGBM)",
        "model_hyperparameters": model_kwargs,
        "split_sizes": {
            "logging_queries": int(np.unique(qids_log).size),
            "click_train_queries": int(np.unique(qids_click).size),
            "val_queries": int(np.unique(qids_val).size),
            "test_queries": int(np.unique(qids_test).size),
        },
        "simulation_params": {
            "eta_grid": eta_grid,
            "clip_grid": clip_grid,
            "click_noise_neg": click_noise_neg,
            "n_sessions": n_sessions,
        },
        "logging_policy": {
            "model": "DecisionTreeRegressor(max_depth=2)",
            "val_metrics": log_policy_val,
            "test_metrics": log_policy_test,
        },
        "oracle_ceiling": oracle_result,
        "eta_benchmarks": eta_benchmarks,
        "runtime_seconds": elapsed_s,
    }
    report_path = save_phase_report(
        phase=4,
        payload=payload,
        seed=seed,
        peak_ram_gb=tracker.peak_ram_gb,
        max_ram_gb=max_ram_gb,
    )
    payload["report_path"] = str(report_path)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_phase4_unbiased_benchmark()
