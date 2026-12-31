"""Position-Based Model (PBM) click simulator for biased implicit feedback experiments.

Implements exact vectorized binomial click sampling over a deliberately weak
production logging policy, with zero dependency on LightGBM.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.tree import DecisionTreeRegressor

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


def examination_propensity(
    ranks_1based: np.ndarray | Sequence[int | float],
    eta: float,
) -> np.ndarray:
    """Compute PBM examination propensity P(E_k = 1) = (1 / k)^eta for 1-based ranks.

    Raises ValueError if ``eta < 0``, ``eta`` is non-finite, or any rank is ``< 1`` or non-finite.
    """
    eta_val = _validate_non_bool_finite_scalar(eta, "eta")
    if eta_val < 0.0:
        raise ValueError(f"eta must be >= 0, got {eta_val}")

    ranks = np.asarray(ranks_1based, dtype=np.float64)
    if ranks.ndim != 1:
        raise ValueError(f"ranks_1based must be 1D, got shape {ranks.shape}")
    if ranks.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(ranks)):
        raise ValueError("ranks_1based contains non-finite values (NaN or Inf)")
    if np.any(ranks < 1.0):
        raise ValueError(f"ranks_1based must all be >= 1, got min={float(np.min(ranks))}")

    if eta_val == 0.0:
        return np.ones(ranks.size, dtype=np.float64)
    return np.power(1.0 / ranks, eta_val, dtype=np.float64)


def relevance_probability(
    labels: np.ndarray | Sequence[float],
    click_noise_neg: float = 0.05,
    max_label: float = 4.0,
) -> np.ndarray:
    """Map graded relevance labels to P(R_i = 1 | y_i) with click noise on negatives.

    Uses ``eps + (1 - eps) * (2^y - 1) / (2^max_label - 1)`` clipped to ``[0, 1]``.
    """
    eps = _validate_non_bool_finite_scalar(click_noise_neg, "click_noise_neg")
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"click_noise_neg must satisfy 0 <= click_noise_neg < 1, got {eps}")

    max_y = _validate_non_bool_finite_scalar(max_label, "max_label")
    if max_y <= 0.0:
        raise ValueError(f"max_label must be > 0, got {max_y}")

    y = np.asarray(labels, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {y.shape}")
    if y.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(y)):
        raise ValueError("labels contains non-finite values (NaN or Inf)")
    if np.any(y < 0.0):
        raise ValueError(f"labels must be non-negative, got min={float(np.min(y))}")

    # Clamp y above max_label before exponentiation to avoid float64 overflow while
    # preserving exact equality after clipping the probability to [0, 1].
    if max_y > 1000.0:
        raise ValueError(f"max_label={max_y} would overflow 2^max_label - 1 in float64")
    y_safe = np.minimum(y, max_y)
    ln2 = np.log(2.0)
    gains = np.expm1(y_safe * ln2)
    max_gain = float(np.expm1(max_y * ln2))
    probs = eps + (1.0 - eps) * (gains / max_gain)
    return np.clip(probs, 0.0, 1.0)


def compute_logged_ranks(
    logging_scores: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
) -> np.ndarray:
    """Compute 1-indexed descending ranks per query group aligned to original row order.

    Uses ``mergesort`` for deterministic tie-breaking preserving input order within a query.
    """
    scores = np.asarray(logging_scores, dtype=np.float64)
    q_arr = np.asarray(qids)
    if scores.ndim != 1 or q_arr.ndim != 1:
        raise ValueError(
            f"logging_scores and qids must be 1D, got shapes {scores.shape} and {q_arr.shape}"
        )
    if scores.size != q_arr.size:
        raise ValueError(
            f"Length mismatch: len(logging_scores)={scores.size} != len(qids)={q_arr.size}"
        )
    if scores.size == 0:
        return np.empty(0, dtype=np.int32)
    if not np.all(np.isfinite(scores)):
        raise ValueError("logging_scores contains non-finite values (NaN or Inf)")
    if np.issubdtype(q_arr.dtype, np.floating) and not np.all(np.isfinite(q_arr)):
        raise ValueError("qids contains non-finite values (NaN or Inf)")
    if q_arr.dtype == object:
        for item in q_arr.tolist():
            if item is None or (isinstance(item, (float, np.floating)) and not np.isfinite(float(item))):
                raise ValueError(f"qids contains invalid/non-finite entry: {item!r}")

    order = np.argsort(q_arr, kind="mergesort")
    sorted_q = q_arr[order]
    boundaries = np.flatnonzero(sorted_q[1:] != sorted_q[:-1]) + 1
    groups = np.split(order, boundaries)

    ranks = np.empty(scores.size, dtype=np.int32)
    for grp_idx in groups:
        rank_order = np.argsort(-scores[grp_idx], kind="mergesort")
        ranks[grp_idx[rank_order]] = np.arange(1, grp_idx.size + 1, dtype=np.int32)
    return ranks


def train_weak_logging_ranker(
    X_log: np.ndarray,
    y_log: np.ndarray,
    seed: int = 42,
) -> DecisionTreeRegressor:
    """Train a deliberately weak production logging policy (depth-2 regression tree).

    Using a shallow scikit-learn tree gives moderate relevance correlation while leaving
    substantial headroom for unbiased Learning-to-Rank to recover.
    """
    X = np.asarray(X_log, dtype=np.float64)
    y = np.asarray(y_log, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X_log must be 2D, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y_log must be 1D, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Row mismatch: X_log has {X.shape[0]} rows, y_log has {y.shape[0]}")
    if X.shape[0] == 0:
        raise ValueError("Cannot train weak logging ranker on empty data")
    if not np.all(np.isfinite(X)):
        raise ValueError("X_log contains non-finite values (NaN or Inf)")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_log contains non-finite values (NaN or Inf)")

    model = DecisionTreeRegressor(max_depth=2, random_state=int(seed))
    model.fit(X, y)
    return model


def _weighted_median_rank(ranks: np.ndarray, counts: np.ndarray) -> float:
    total = int(np.sum(counts))
    if total <= 0:
        return 0.0
    order = np.argsort(ranks, kind="mergesort")
    sorted_r = ranks[order].astype(np.float64)
    cum_c = np.cumsum(counts[order])
    if total % 2 == 1:
        idx = int(np.searchsorted(cum_c, (total + 1) // 2, side="left"))
        return float(sorted_r[idx])
    idx_lo = int(np.searchsorted(cum_c, total // 2, side="left"))
    idx_hi = int(np.searchsorted(cum_c, total // 2 + 1, side="left"))
    return float(0.5 * (sorted_r[idx_lo] + sorted_r[idx_hi]))


def _compute_click_stats(
    y_true: np.ndarray,
    qids: np.ndarray,
    logged_ranks: np.ndarray,
    click_counts: np.ndarray,
    n_sessions: int,
) -> dict[str, Any]:
    n_docs = int(y_true.size)
    n_queries = int(np.unique(qids).size) if n_docs > 0 else 0
    total_impressions = int(n_docs * n_sessions)
    total_clicks = int(np.sum(click_counts))
    n_docs_with_click = int(np.sum(click_counts > 0))
    ctr = float(total_clicks / total_impressions) if total_impressions > 0 else 0.0

    # Percentage metrics (pct_*) are expressed on [0.0, 100.0].
    if total_clicks > 0:
        c_f = click_counts.astype(np.float64)
        r_f = logged_ranks.astype(np.float64)
        mean_click_rank = float(np.sum(c_f * r_f) / total_clicks)
        median_click_rank = _weighted_median_rank(logged_ranks, click_counts)
        pct_top1 = float(100.0 * np.sum(c_f[logged_ranks == 1]) / total_clicks)
        pct_top5 = float(100.0 * np.sum(c_f[logged_ranks <= 5]) / total_clicks)
        pct_top10 = float(100.0 * np.sum(c_f[logged_ranks <= 10]) / total_clicks)
        pct_rank20plus = float(100.0 * np.sum(c_f[logged_ranks >= 20]) / total_clicks)
    else:
        mean_click_rank = 0.0
        median_click_rank = 0.0
        pct_top1 = 0.0
        pct_top5 = 0.0
        pct_top10 = 0.0
        pct_rank20plus = 0.0

    hist_counts = np.zeros(30, dtype=np.int64)
    in_range = (logged_ranks >= 1) & (logged_ranks <= 30)
    if np.any(in_range):
        np.add.at(hist_counts, logged_ranks[in_range] - 1, click_counts[in_range])
    rank_histogram = {str(r): int(hist_counts[r - 1]) for r in range(1, 31)}

    pos_mask = y_true > 0.0
    neg_mask = y_true == 0.0
    pos_docs = int(np.sum(pos_mask))
    neg_docs = int(np.sum(neg_mask))
    pos_clicks = int(np.sum(click_counts[pos_mask])) if pos_docs > 0 else 0
    neg_clicks = int(np.sum(click_counts[neg_mask])) if neg_docs > 0 else 0
    pos_rate = float(pos_clicks / (pos_docs * n_sessions)) if pos_docs > 0 else 0.0
    neg_rate = float(neg_clicks / (neg_docs * n_sessions)) if neg_docs > 0 else 0.0
    rate_ratio = float(pos_rate / neg_rate) if neg_rate > 0.0 else None

    return {
        "n_queries": n_queries,
        "n_docs": n_docs,
        "n_docs_with_click": n_docs_with_click,
        "total_clicks": total_clicks,
        "total_impressions": total_impressions,
        "ctr": ctr,
        "mean_click_rank": mean_click_rank,
        "median_click_rank": median_click_rank,
        "pct_clicks_top1": pct_top1,
        "pct_clicks_top5": pct_top5,
        "pct_clicks_top10": pct_top10,
        "pct_clicks_rank20plus": pct_rank20plus,
        "rank_histogram_1_to_30": rank_histogram,
        "pos_click_rate_vs_neg_click_rate": {
            "pos_click_rate": pos_rate,
            "neg_click_rate": neg_rate,
            "ratio": rate_ratio,
            "pos_clicks": pos_clicks,
            "neg_clicks": neg_clicks,
            "pos_docs": pos_docs,
            "neg_docs": neg_docs,
        },
    }


def simulate_pbm_clicks(
    y_true: np.ndarray | Sequence[float],
    logging_scores: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
    eta: float,
    click_noise_neg: float = 0.05,
    n_sessions: int = 25,
    seed: int = 42,
    max_label: float = 4.0,
) -> dict[str, Any]:
    """Simulate multi-session user clicks under the Position-Based Model (PBM).

    For each document ``i`` across ``n_sessions`` independent sessions:
    ``C_{i,s} = E_{k_i,s} * R_{i,s}``, where ``E ~ Bernoulli((1 / k_i)^eta)`` and
    ``R ~ Bernoulli(P(R_i = 1 | y_i))``.

    Sampling ``E_i ~ Binomial(S, p_i)`` followed by ``C_i | E_i ~ Binomial(E_i, r_i)``
    yields the exact marginal ``C_i ~ Binomial(S, p_i * r_i)`` without looping sessions.
    """
    if isinstance(n_sessions, bool) or not isinstance(n_sessions, (int, np.integer)):
        raise ValueError(f"n_sessions must be an integer, got {type(n_sessions).__name__}")
    n_sessions_int = int(n_sessions)
    if n_sessions_int < 1:
        raise ValueError(f"n_sessions must be >= 1, got {n_sessions_int}")

    yt = np.asarray(y_true, dtype=np.float64)
    scores = np.asarray(logging_scores, dtype=np.float64)
    q_arr = np.asarray(qids)
    if not (yt.ndim == scores.ndim == q_arr.ndim == 1):
        raise ValueError(
            f"y_true, logging_scores, and qids must be 1D, got "
            f"{yt.shape}, {scores.shape}, {q_arr.shape}"
        )
    if not (yt.size == scores.size == q_arr.size):
        raise ValueError(
            f"Length mismatch: y_true={yt.size}, logging_scores={scores.size}, qids={q_arr.size}"
        )

    eta_val = _validate_non_bool_finite_scalar(eta, "eta")
    noise_val = _validate_non_bool_finite_scalar(click_noise_neg, "click_noise_neg")
    logged_ranks = compute_logged_ranks(scores, q_arr)
    true_propensities = examination_propensity(logged_ranks, eta=eta_val)
    rel_probs = relevance_probability(yt, click_noise_neg=noise_val, max_label=max_label)

    if yt.size == 0:
        click_counts = np.empty(0, dtype=np.int64)
        binary_clicks = np.empty(0, dtype=np.int8)
    else:
        rng = np.random.default_rng(int(seed))
        e_counts = rng.binomial(n_sessions_int, true_propensities)
        raw_clicks = rng.binomial(e_counts, rel_probs)
        click_counts = raw_clicks.astype(np.int64 if n_sessions_int > np.iinfo(np.int32).max else np.int32)
        binary_clicks = (click_counts > 0).astype(np.int8)

    stats = _compute_click_stats(
        y_true=yt,
        qids=q_arr,
        logged_ranks=logged_ranks,
        click_counts=click_counts,
        n_sessions=n_sessions_int,
    )

    return {
        "click_counts": click_counts,
        "binary_clicks": binary_clicks,
        "logged_ranks": logged_ranks,
        "true_propensities": true_propensities,
        "n_sessions": n_sessions_int,
        "eta": eta_val,
        "click_noise_neg": noise_val,
        "stats": stats,
    }


def split_disjoint_train_queries(
    X: np.ndarray,
    y: np.ndarray,
    qids: np.ndarray,
    n_logging: int = 150,
    n_click_train: int = 500,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Partition train rows into strictly disjoint logging and click-simulation query sets."""
    if n_logging < 1 or n_click_train < 1:
        raise ValueError(
            f"n_logging and n_click_train must be >= 1, got {n_logging} and {n_click_train}"
        )
    q_arr = np.asarray(qids)
    unique_qids = np.unique(q_arr)
    needed = n_logging + n_click_train
    if unique_qids.size < needed:
        raise ValueError(
            f"Need at least {needed} unique queries ({n_logging} logging + {n_click_train} "
            f"click_train), got {unique_qids.size}"
        )

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(unique_qids)
    log_qids_set = perm[:n_logging]
    click_qids_set = perm[n_logging:needed]

    log_mask = np.isin(q_arr, log_qids_set)
    click_mask = np.isin(q_arr, click_qids_set)

    return {
        "X_log": X[log_mask],
        "y_log": y[log_mask],
        "qids_log": q_arr[log_mask],
        "X_click": X[click_mask],
        "y_click": y[click_mask],
        "qids_click": q_arr[click_mask],
    }


def run_phase3_simulation(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run Phase 3 PBM click simulation on disjoint MSLR-WEB10K Fold 1 train queries."""
    from ltr.data_mslr import assert_zero_query_leakage, load_mslr_split

    cfg = dict(load_config() if config is None else config)
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    datasets_cfg = cfg.get("datasets", {})
    mslr_dir = datasets_cfg.get("mslr_dir", "data/raw/mslr")
    processed_dir = datasets_cfg.get("processed_dir", "data/processed")

    click_cfg = cfg.get("click_simulation", {})
    eta_grid = [float(e) for e in click_cfg.get("eta_grid", [0.5, 1.0, 1.5])]
    click_noise_neg = float(click_cfg.get("click_noise_neg", 0.05))
    n_sessions = int(click_cfg.get("n_sessions", 25))
    n_logging = int(click_cfg.get("n_logging_queries", 150))
    n_click_train = int(click_cfg.get("n_click_train_queries", 500))
    max_ram_gb = float(cfg.get("profiling", {}).get("max_ram_gb", 6.0))

    t0 = time.perf_counter()
    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        X_all, y_all, qids_all = load_mslr_split(
            split="train",
            mslr_dir=mslr_dir,
            processed_dir=processed_dir,
            max_queries=n_logging + n_click_train,
            seed=seed,
        )
        splits = split_disjoint_train_queries(
            X_all,
            y_all,
            qids_all,
            n_logging=n_logging,
            n_click_train=n_click_train,
            seed=seed,
        )
        X_log, y_log, qids_log = splits["X_log"], splits["y_log"], splits["qids_log"]
        X_click, y_click, qids_click = splits["X_click"], splits["y_click"], splits["qids_click"]
        assert_zero_query_leakage(qids_log, qids_click)

        logging_model = train_weak_logging_ranker(X_log, y_log, seed=seed)
        logging_scores = logging_model.predict(X_click)
        logging_policy_metrics = evaluate_ranking_predictions(
            y_click, logging_scores, qids_click, ks=(5, 10)
        )

        eta_results: dict[str, dict[str, Any]] = {}
        for eta in eta_grid:
            sim = simulate_pbm_clicks(
                y_true=y_click,
                logging_scores=logging_scores,
                qids=qids_click,
                eta=eta,
                click_noise_neg=click_noise_neg,
                n_sessions=n_sessions,
                seed=seed,
            )
            stats = sim["stats"]
            eta_key = f"{eta:.1f}"
            eta_results[eta_key] = {
                "eta": float(eta),
                "n_sessions": int(n_sessions),
                "click_noise_neg": float(click_noise_neg),
                "stats": stats,
            }
            logger.info(
                "Phase 3 eta=%.1f: clicks=%d ctr=%.4f top1=%.1f%% top5=%.1f%% top10=%.1f%% rank20+=%.1f%%",
                eta,
                stats["total_clicks"],
                stats["ctr"],
                stats["pct_clicks_top1"],
                stats["pct_clicks_top5"],
                stats["pct_clicks_top10"],
                stats["pct_clicks_rank20plus"],
            )

    elapsed_s = float(time.perf_counter() - t0)
    payload: dict[str, Any] = {
        "dataset": "MSLR-WEB10K (Fold 1)",
        "split_sizes": {
            "logging_queries": int(np.unique(qids_log).size),
            "logging_docs": int(y_log.size),
            "click_sim_queries": int(np.unique(qids_click).size),
            "click_sim_docs": int(y_click.size),
        },
        "logging_policy": {
            "model": "DecisionTreeRegressor(max_depth=2)",
            "oracle_metrics_on_click_sim": logging_policy_metrics,
        },
        "simulation_params": {
            "eta_grid": eta_grid,
            "click_noise_neg": click_noise_neg,
            "n_sessions": n_sessions,
            "max_label": 4.0,
        },
        "eta_results": eta_results,
        "runtime_seconds": elapsed_s,
    }
    report_path = save_phase_report(
        phase=3,
        payload=payload,
        seed=seed,
        peak_ram_gb=tracker.peak_ram_gb,
        max_ram_gb=max_ram_gb,
    )
    payload["report_path"] = str(report_path)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_phase3_simulation()
