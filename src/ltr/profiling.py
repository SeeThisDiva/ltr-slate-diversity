"""Latency and memory profiling helpers for Stage-2 slate re-rankers."""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np

from ltr.utils import PeakMemoryTracker


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    return out


def profile_reranker_latency(
    rerank_fn: Callable[[Any], Any],
    query_batches: Sequence[Any],
    warmup_queries: int = 50,
    eval_queries: int = 1000,
) -> dict[str, Any]:
    """Profile cold vs. warm per-query latency and peak RSS memory for a re-ranker.

    Measures ``cold_ms`` on the very first call before running ``warmup_queries``
    unmeasured iterations, then records per-query latencies over ``eval_queries``
    calls (cycling cleanly if ``len(query_batches) < eval_queries``).
    """
    if not callable(rerank_fn):
        raise ValueError("rerank_fn must be callable")
    if not hasattr(query_batches, "__len__") or not hasattr(query_batches, "__getitem__"):
        raise ValueError("query_batches must be a sequence supporting len() and indexing")
    n_batches = len(query_batches)
    if n_batches == 0:
        raise ValueError("query_batches must be non-empty")

    n_warmup = _validate_non_negative_int(warmup_queries, "warmup_queries")
    n_eval = _validate_non_negative_int(eval_queries, "eval_queries")
    if n_eval == 0:
        raise ValueError("eval_queries must be >= 1")

    cycled = bool(n_batches < n_eval)
    latencies_ms = np.empty(n_eval, dtype=np.float64)

    with PeakMemoryTracker() as tracker:
        cold_start = time.perf_counter_ns()
        rerank_fn(query_batches[0])
        cold_ms = (time.perf_counter_ns() - cold_start) / 1_000_000.0

        for i in range(n_warmup):
            rerank_fn(query_batches[(i + 1) % n_batches])

        for i in range(n_eval):
            batch = query_batches[i % n_batches]
            t0 = time.perf_counter_ns()
            rerank_fn(batch)
            latencies_ms[i] = (time.perf_counter_ns() - t0) / 1_000_000.0

    total_ms = float(np.sum(latencies_ms))
    qps = float(n_eval / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0

    return {
        "cold_ms": float(cold_ms),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "mean_ms": float(np.mean(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
        "qps": qps,
        "n_warmup": int(n_warmup),
        "n_eval": int(n_eval),
        "peak_ram_gb": float(tracker.peak_ram_gb),
        "cycled": cycled,
    }
