"""Adversarial stress, degeneracy, invariant, and memory-leak tests for Stage-2 re-rankers."""

from __future__ import annotations

import decimal
import gc
import math
import os
import threading
import time
from typing import Any

import numpy as np
import psutil
import pytest

from ltr.profiling import profile_reranker_latency
from ltr.reranker import (
    MISSING_BRAND_TOKEN,
    StatefulExposureReranker,
    StatefulHybridReranker,
    compute_similarity_matrix,
    exposure_fairness_rerank,
    hybrid_mmr_exposure_rerank,
    mmr_rerank,
    normalize_brand,
    normalize_relevance_scores,
)

_DISCOUNT_SUM_10 = float(np.sum(1.0 / np.log2(np.arange(1, 11, dtype=np.float64) + 1.0)))


def _assert_valid_slate(idx: np.ndarray, n: int, expected_k: int) -> None:
    assert isinstance(idx, np.ndarray)
    assert idx.dtype == np.int64
    assert idx.shape == (expected_k,)
    if expected_k > 0:
        assert int(idx.min()) >= 0
        assert int(idx.max()) < n
        assert len(set(idx.tolist())) == expected_k, f"Duplicate indices in slate: {idx.tolist()}"


def _reference_mmr(scores: np.ndarray, sim: np.ndarray, slate_k: int, lam: float) -> np.ndarray:
    """Independent step-by-step MMR reference for invariant cross-checking."""
    n = scores.size
    k_eff = min(slate_k, n)
    if k_eff == 0:
        return np.empty(0, dtype=np.int64)
    if lam == 1.0:
        return np.argsort(-scores, kind="mergesort")[:k_eff].astype(np.int64)
    s_min, s_max = float(scores.min()), float(scores.max())
    span = s_max - s_min
    rel = np.ones(n, dtype=np.float64) if span <= 1e-12 else np.clip((scores - s_min) / span, 0.0, 1.0)
    chosen: list[int] = []
    remaining = set(range(n))
    for _ in range(k_eff):
        best_i = -1
        best_key: tuple[float, float, int] | None = None
        for i in remaining:
            max_s = max((float(sim[i, j]) for j in chosen), default=0.0)
            obj = lam * float(rel[i]) - (1.0 - lam) * max_s
            key = (obj, float(rel[i]), -i)
            if best_key is None or key > best_key:
                best_key = key
                best_i = i
        chosen.append(best_i)
        remaining.remove(best_i)
    return np.asarray(chosen, dtype=np.int64)


# Scale and latency tests


def test_scale_kc500_k50_all_rerankers() -> None:
    rng = np.random.default_rng(101)
    n, k, dim = 500, 50, 32
    scores = rng.normal(size=n)
    embs = rng.normal(size=(n, dim))
    sim = compute_similarity_matrix(embs)
    brands = [f"Brand_{i % 60}" for i in range(n)]

    out_mmr_emb = mmr_rerank(scores, embeddings=embs, slate_k=k, lam=0.7)
    out_mmr_sim = mmr_rerank(scores, sim_matrix=sim, slate_k=k, lam=0.7)
    out_exp = exposure_fairness_rerank(scores, brands=brands, slate_k=k, lam=0.7)
    out_hyb_50 = hybrid_mmr_exposure_rerank(
        scores, embeddings=embs, brands=brands, slate_k=k, lam=0.7, alpha=0.5
    )
    out_hyb_30 = hybrid_mmr_exposure_rerank(
        scores, sim_matrix=sim, brands=brands, slate_k=k, lam=0.7, alpha=0.3
    )

    for out in (out_mmr_emb, out_mmr_sim, out_exp, out_hyb_50, out_hyb_30):
        _assert_valid_slate(out, n, k)
    assert np.array_equal(out_mmr_emb, out_mmr_sim)


def test_scale_kc500_k300_exceeds_cached_discounts() -> None:
    """Exercise the uncached discount path (slate_k > _MAX_CACHED_DISCOUNTS = 256)."""
    rng = np.random.default_rng(102)
    n, k, dim = 500, 300, 16
    scores = rng.normal(size=n)
    embs = rng.normal(size=(n, dim))
    brands = [f"B{i % 40}" for i in range(n)]

    out_exp = exposure_fairness_rerank(scores, brands=brands, slate_k=k, lam=0.6)
    out_hyb = hybrid_mmr_exposure_rerank(
        scores, embeddings=embs, brands=brands, slate_k=k, lam=0.6, alpha=0.5
    )
    _assert_valid_slate(out_exp, n, k)
    _assert_valid_slate(out_hyb, n, k)


def test_scale_kc1000_k20_mmr_speed_and_validity() -> None:
    rng = np.random.default_rng(103)
    n, k, dim = 1000, 20, 64
    scores = rng.normal(size=n)
    embs = rng.normal(size=(n, dim))
    sim = compute_similarity_matrix(embs)

    t0 = time.perf_counter()
    out_emb = mmr_rerank(scores, embeddings=embs, slate_k=k, lam=0.7)
    elapsed_emb = time.perf_counter() - t0

    t1 = time.perf_counter()
    out_sim = mmr_rerank(scores, sim_matrix=sim, slate_k=k, lam=0.7)
    elapsed_sim = time.perf_counter() - t1

    _assert_valid_slate(out_emb, n, k)
    _assert_valid_slate(out_sim, n, k)
    assert np.array_equal(out_emb, out_sim)
    assert elapsed_emb < 5.0, f"K_c=1000 MMR with embeddings took {elapsed_emb:.3f}s"
    assert elapsed_sim < 5.0, f"K_c=1000 MMR with sim_matrix took {elapsed_sim:.3f}s"


def test_latency_profile_kc50_k10_1000_queries() -> None:
    rng = np.random.default_rng(104)
    n, k, dim = 50, 10, 32
    batches = []
    for _ in range(100):
        sc = rng.normal(size=n)
        em = rng.normal(size=(n, dim))
        sm = compute_similarity_matrix(em)
        br = [f"Brand{j % 15}" for j in range(n)]
        batches.append((sc, em, sm, br))

    profiles = {
        "mmr_sim": profile_reranker_latency(
            lambda b: mmr_rerank(b[0], sim_matrix=b[2], slate_k=k, lam=0.75),
            query_batches=batches,
            warmup_queries=50,
            eval_queries=1000,
        ),
        "mmr_emb": profile_reranker_latency(
            lambda b: mmr_rerank(b[0], embeddings=b[1], slate_k=k, lam=0.75),
            query_batches=batches,
            warmup_queries=50,
            eval_queries=1000,
        ),
        "exposure": profile_reranker_latency(
            lambda b: exposure_fairness_rerank(b[0], brands=b[3], slate_k=k, lam=0.75),
            query_batches=batches,
            warmup_queries=50,
            eval_queries=1000,
        ),
        "hybrid": profile_reranker_latency(
            lambda b: hybrid_mmr_exposure_rerank(
                b[0], sim_matrix=b[2], brands=b[3], slate_k=k, lam=0.75, alpha=0.5
            ),
            query_batches=batches,
            warmup_queries=50,
            eval_queries=1000,
        ),
    }

    for name, prof in profiles.items():
        for key in ("cold_ms", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "qps"):
            assert math.isfinite(prof[key]), f"{name}.{key} not finite: {prof[key]}"
            assert prof[key] >= 0.0, f"{name}.{key} negative: {prof[key]}"
        assert prof["cold_ms"] > 0.0 or prof["max_ms"] >= 0.0
        assert prof["min_ms"] <= prof["p50_ms"] <= prof["p95_ms"] <= prof["p99_ms"] <= prof["max_ms"], (
            f"{name} percentile ordering violated: {prof}"
        )
        assert prof["peak_ram_gb"] > 0.0
        assert prof["cycled"] is True
        assert prof["n_warmup"] == 50
        assert prof["n_eval"] == 1000
        if prof["mean_ms"] > 0.0:
            assert prof["qps"] > 0.0


# Degenerate and hostile inputs


@pytest.mark.parametrize("lam", [0.0, 0.5, 1.0])
def test_degenerate_pool_and_slate_sizes(lam: float) -> None:
    cases = [
        (0, 10),
        (0, 0),
        (1, 10),
        (1, 0),
        (3, 10),
        (3, 0),
        (3, 3),
    ]
    rng = np.random.default_rng(201)
    for n, k in cases:
        scores = rng.normal(size=n)
        embs = rng.normal(size=(n, 4))
        brands = [f"B{i}" for i in range(n)]
        expected_k = min(n, k)

        _assert_valid_slate(mmr_rerank(scores, embeddings=embs, slate_k=k, lam=lam), n, expected_k)
        _assert_valid_slate(exposure_fairness_rerank(scores, brands=brands, slate_k=k, lam=lam), n, expected_k)
        _assert_valid_slate(
            hybrid_mmr_exposure_rerank(scores, embeddings=embs, brands=brands, slate_k=k, lam=lam, alpha=0.5),
            n,
            expected_k,
        )


@pytest.mark.parametrize("fill_val", [7.5, 0.0, -0.0, -1e9])
def test_identical_scores_all_rerankers(fill_val: float) -> None:
    n = 50
    scores = np.full(n, fill_val, dtype=np.float64)
    rng = np.random.default_rng(202)
    embs = rng.normal(size=(n, 8))
    brands = [f"B{i % 5}" for i in range(n)]

    normed = normalize_relevance_scores(scores)
    assert normed.shape == (n,)
    assert np.all(normed == 1.0)

    for lam in (0.0, 0.5, 1.0):
        _assert_valid_slate(mmr_rerank(scores, embeddings=embs, slate_k=10, lam=lam), n, 10)
        _assert_valid_slate(exposure_fairness_rerank(scores, brands=brands, slate_k=10, lam=lam), n, 10)
        _assert_valid_slate(
            hybrid_mmr_exposure_rerank(scores, embeddings=embs, brands=brands, slate_k=10, lam=lam, alpha=0.5),
            n,
            10,
        )


def test_moderate_extreme_and_negative_scores() -> None:
    s_wide = np.array([-1e12, 0.0, 1e12], dtype=np.float64)
    norm_wide = normalize_relevance_scores(s_wide)
    assert np.all(np.isfinite(norm_wide))
    assert np.allclose(norm_wide, [0.0, 0.5, 1.0])

    s_neg = np.array([-100.0, -50.0, -1.0], dtype=np.float64)
    norm_neg = normalize_relevance_scores(s_neg)
    assert np.allclose(norm_neg, [0.0, 50.0 / 99.0, 1.0])

    s_hi = np.array([1e307, 5e307, 1e308], dtype=np.float64)
    norm_hi = normalize_relevance_scores(s_hi)
    assert np.all(np.isfinite(norm_hi))
    assert norm_hi[0] == 0.0 and norm_hi[2] == 1.0

    s_lo = np.array([-1e308, -5e307, -1e307], dtype=np.float64)
    norm_lo = normalize_relevance_scores(s_lo)
    assert np.all(np.isfinite(norm_lo))
    assert norm_lo[0] == 0.0 and norm_lo[2] == 1.0


def test_extreme_float64_scores_overflow_in_normalize() -> None:
    """[-1e308, 0.0, 1e308] overflows s_max - s_min to inf, producing NaN."""
    s_ext = np.array([-1e308, 0.0, 1e308], dtype=np.float64)
    norm = normalize_relevance_scores(s_ext)
    assert np.all(np.isfinite(norm)), f"normalize_relevance_scores returned non-finite: {norm}"
    assert np.all((norm >= 0.0) & (norm <= 1.0))
    assert norm[0] == 0.0 and norm[2] == 1.0
    assert norm[0] < norm[1] < norm[2], f"Order lost in normalize_relevance_scores: {norm}"


def test_extreme_float64_scores_corrupt_reranker_ranking() -> None:
    """With [-1e308, 0.0, 1e308], overflowed NaN/0.0 in rel_norm corrupts ranking across all 3 re-rankers."""
    scores = np.array([-1e308, 0.0, 1e308], dtype=np.float64)
    embs = np.eye(3, dtype=np.float64)
    brands = ["A", "B", "C"]

    out_mmr = mmr_rerank(scores, embeddings=embs, slate_k=3, lam=0.5)
    out_exp = exposure_fairness_rerank(scores, brands=brands, slate_k=3, lam=0.5)
    out_hyb = hybrid_mmr_exposure_rerank(scores, embeddings=embs, brands=brands, slate_k=3, lam=0.5, alpha=0.5)
    # Even at lam=0.0, 0.0 * NaN = NaN corrupts objective!
    out_mmr_l0 = mmr_rerank(scores, embeddings=embs, slate_k=3, lam=0.0)

    failures = []
    for label, got in [
        ("mmr(lam=0.5)", out_mmr),
        ("exposure(lam=0.5)", out_exp),
        ("hybrid(lam=0.5)", out_hyb),
        ("mmr(lam=0.0)", out_mmr_l0),
    ]:
        if not np.array_equal(got, np.array([2, 1, 0])):
            failures.append(f"{label}={got.tolist()}")
    assert not failures, f"Wrong order on [-1e308, 0.0, 1e308] (expected [2, 1, 0]): {failures}"


def test_subnormal_and_sub_eps_scores_preserve_order() -> None:
    """Scores with span <= 1e-12 (including subnormals like 1e-320) collapse to all 1.0."""
    s_subnormal = np.array([1e-320, 2e-320, 1e-319], dtype=np.float64)
    norm_sub = normalize_relevance_scores(s_subnormal)
    assert np.all(np.isfinite(norm_sub))
    assert norm_sub[0] < norm_sub[1] < norm_sub[2], (
        f"Subnormal scores collapsed to constant: {norm_sub}"
    )


def test_zero_norm_and_mixed_embeddings() -> None:
    embs = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    sim = compute_similarity_matrix(embs)
    assert np.all(np.isfinite(sim))
    assert np.allclose(sim, sim.T)
    assert np.all(sim[0, :] == 0.0) and np.all(sim[:, 0] == 0.0)
    assert np.all(sim[2, :] == 0.0) and np.all(sim[:, 2] == 0.0)
    assert np.isclose(sim[1, 1], 1.0)
    assert np.isclose(sim[3, 3], 1.0)
    assert np.isclose(sim[1, 3], 0.0)

    all_zero = np.zeros((10, 8), dtype=np.float64)
    assert np.all(compute_similarity_matrix(all_zero) == 0.0)
    _assert_valid_slate(mmr_rerank(np.arange(10, dtype=np.float64), embeddings=all_zero, slate_k=5, lam=0.5), 10, 5)

    # Zero-column embeddings
    zero_col = np.zeros((5, 0), dtype=np.float64)
    assert np.all(compute_similarity_matrix(zero_col) == 0.0)
    assert np.all(compute_similarity_matrix(zero_col, clip_min=0.5, clip_max=1.0) == 0.5)


@pytest.mark.parametrize("scale", [1e155, 1e200])
def test_huge_embeddings_norm_overflow(scale: float) -> None:
    """Embeddings at >= ~1.35e154 overflow x*x in np.linalg.norm to inf, zeroing cosine similarity."""
    emb_huge = np.array([[scale, 0.0], [scale, 0.0], [0.0, scale]], dtype=np.float64)
    sim = compute_similarity_matrix(emb_huge)
    assert np.all(np.isfinite(sim))
    assert np.isclose(sim[0, 0], 1.0), f"Diagonal cosine sim collapsed on {scale} embeddings: {sim}"
    assert np.isclose(sim[0, 1], 1.0), f"Identical pair cosine sim collapsed on {scale} embeddings: {sim}"
    assert np.isclose(sim[0, 2], 0.0)


def test_mixed_huge_and_subnormal_embeddings() -> None:
    """Parallel vectors at 1e200 and 1e-200 should have cosine similarity 1.0."""
    emb = np.array([[1e200, 0.0], [1e-200, 0.0]], dtype=np.float64)
    sim = compute_similarity_matrix(emb)
    assert np.all(np.isfinite(sim))
    assert np.isclose(sim[0, 1], 1.0), f"Parallel mixed-scale vectors gave sim={sim[0, 1]}"


def test_subnormal_embeddings_norm_underflow() -> None:
    """Embeddings at 1e-200 underflow np.linalg.norm to 0.0, zeroing cosine similarity."""
    emb_tiny = np.array([[1e-200, 0.0], [1e-200, 0.0], [0.0, 1e-200]], dtype=np.float64)
    sim = compute_similarity_matrix(emb_tiny)
    assert np.all(np.isfinite(sim))
    assert np.isclose(sim[0, 0], 1.0), f"Diagonal cosine sim collapsed on 1e-200 embeddings: {sim}"
    assert np.isclose(sim[0, 1], 1.0), f"Identical pair cosine sim collapsed on 1e-200 embeddings: {sim}"
    assert np.isclose(sim[0, 2], 0.0)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nan_and_inf_rejected_in_scores_embeddings_sim(bad_val: float) -> None:
    s_bad = np.array([1.0, bad_val, 3.0], dtype=np.float64)
    e_ok = np.eye(3, dtype=np.float64)
    sim_ok = np.eye(3, dtype=np.float64)
    b_ok = ["A", "B", "C"]

    with pytest.raises(ValueError):
        normalize_relevance_scores(s_bad)
    for lam in (0.0, 0.5, 1.0):
        with pytest.raises(ValueError):
            mmr_rerank(s_bad, embeddings=e_ok, lam=lam)
        with pytest.raises(ValueError):
            exposure_fairness_rerank(s_bad, brands=b_ok, lam=lam)
        with pytest.raises(ValueError):
            hybrid_mmr_exposure_rerank(s_bad, embeddings=e_ok, brands=b_ok, lam=lam)

    s_ok = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    e_bad = np.eye(3, dtype=np.float64)
    e_bad[1, 1] = bad_val
    sim_bad = np.eye(3, dtype=np.float64)
    sim_bad[0, 1] = bad_val

    with pytest.raises(ValueError):
        compute_similarity_matrix(e_bad)
    with pytest.raises(ValueError):
        mmr_rerank(s_ok, embeddings=e_bad, lam=0.5)
    with pytest.raises(ValueError):
        mmr_rerank(s_ok, sim_matrix=sim_bad, lam=0.5)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s_ok, embeddings=e_bad, brands=b_ok, lam=0.5, alpha=0.5)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s_ok, sim_matrix=sim_bad, brands=b_ok, lam=0.5, alpha=0.5)
    # Verify valid sim_matrix still succeeds cleanly
    _assert_valid_slate(mmr_rerank(s_ok, sim_matrix=sim_ok, lam=0.5), 3, 3)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_nonfinite_embeddings_bypassed_at_slate_k_zero_and_alpha_zero(bad_val: float) -> None:
    """Shape of embeddings is validated, but finiteness is NOT checked at slate_k=0 or alpha=0.0."""
    s_ok = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    e_bad = np.eye(3, dtype=np.float64)
    e_bad[1, 1] = bad_val
    b_ok = ["A", "B", "C"]

    failures = []
    for label, fn in [
        ("mmr(slate_k=0)", lambda: mmr_rerank(s_ok, embeddings=e_bad, slate_k=0, lam=0.5)),
        (
            "hybrid(slate_k=0)",
            lambda: hybrid_mmr_exposure_rerank(s_ok, embeddings=e_bad, brands=b_ok, slate_k=0, lam=0.5, alpha=0.5),
        ),
        (
            "hybrid(alpha=0.0)",
            lambda: hybrid_mmr_exposure_rerank(s_ok, embeddings=e_bad, brands=b_ok, lam=0.5, alpha=0.0),
        ),
    ]:
        try:
            fn()
            failures.append(label)
        except ValueError:
            pass
    assert not failures, f"Non-finite embeddings ({bad_val}) silently accepted by: {failures}"


def test_hostile_sim_matrix_shapes_raise() -> None:
    s = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    for bad_sim in [
        np.ones((3, 2)),
        np.ones((2, 3)),
        np.ones((2, 2)),
        np.ones((4, 4)),
        np.ones((3,)),
        np.ones((3, 3, 1)),
    ]:
        with pytest.raises(ValueError):
            mmr_rerank(s, sim_matrix=bad_sim, lam=0.5)
        with pytest.raises(ValueError):
            hybrid_mmr_exposure_rerank(s, sim_matrix=bad_sim, brands=["A", "B", "C"], lam=0.5, alpha=0.5)


def test_hostile_sim_matrix_asymmetry_validation() -> None:
    """_validate_sim_matrix does not check symmetry."""
    s = np.array([10.0, 5.0, 1.0], dtype=np.float64)
    asym = np.array(
        [
            [1.0, 0.9, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    with pytest.raises(ValueError):
        mmr_rerank(s, sim_matrix=asym, slate_k=3, lam=0.5)


@pytest.mark.parametrize("bad_entry", [1.5, -2.0, 1e308, -1e308])
def test_hostile_sim_matrix_out_of_range_validation(bad_entry: float) -> None:
    """_validate_sim_matrix does not check values are within [-1, 1]."""
    s = np.array([10.0, 5.0, 1.0], dtype=np.float64)
    sim = np.eye(3, dtype=np.float64)
    sim[0, 1] = bad_entry
    sim[1, 0] = bad_entry
    with pytest.raises(ValueError):
        mmr_rerank(s, sim_matrix=sim, slate_k=3, lam=0.5)


def test_hostile_brands_normalization_unicode_and_collisions() -> None:
    missing_variants: list[Any] = [None, "", "   \t\n", "\r\u00a0", float("nan"), np.nan, np.float32("nan")]
    for v in missing_variants:
        assert normalize_brand(v) == MISSING_BRAND_TOKEN, f"Variant {v!r} not mapped to missing sentinel"

    # Non-missing hostile types & Unicode/RTL/emoji/null byte
    brands: list[Any] = [
        None,
        "",
        "   \t\n",
        float("nan"),
        np.nan,
        123,
        True,
        False,
        "العربية",
        "日本語",
        "🔥🚀",
        "brand\x00null",
        " Nike ",
        "Nike",
        "\tNike\n",
    ]
    scores = np.linspace(10.0, 1.0, len(brands))
    reranker = StatefulExposureReranker()
    out = reranker.rerank_query(scores, brands=brands, slate_k=len(brands), lam=0.5)
    _assert_valid_slate(out, len(brands), len(brands))
    snap = reranker.get_exposure_snapshot()

    # All whitespace/missing variants collapsed into a single MISSING_BRAND_TOKEN bucket
    assert MISSING_BRAND_TOKEN in snap
    # Whitespace-padded Nike variants collapsed into single "Nike" bucket
    assert "Nike" in snap
    assert " Nike " not in snap and "\tNike\n" not in snap
    assert "العربية" in snap and "日本語" in snap and "🔥🚀" in snap and "brand\x00null" in snap
    assert "123" in snap and "True" in snap and "False" in snap

    # Verify all-missing brands collapse to one single exposure bucket
    r_all_missing = StatefulExposureReranker()
    r_all_missing.rerank_query(np.arange(len(missing_variants), dtype=np.float64), missing_variants, slate_k=5, lam=0.3)
    assert list(r_all_missing.get_exposure_snapshot().keys()) == [MISSING_BRAND_TOKEN]


def test_decimal_nan_brand_not_normalized() -> None:
    """normalize_brand only checks float/np.floating NaN, so Decimal('NaN') becomes literal 'NaN'."""
    assert normalize_brand(decimal.Decimal("NaN")) == MISSING_BRAND_TOKEN


def test_brands_bare_string_rejected() -> None:
    """Passing a bare string 'ABC' for len(scores)=3 silently iterates characters ['A','B','C']."""
    scores = np.array([1.0, 2.0, 3.0])
    with pytest.raises((ValueError, TypeError)):
        exposure_fairness_rerank(scores, brands="ABC", slate_k=2, lam=0.5)


@pytest.mark.parametrize(
    "bad_prior",
    [
        {"A": -0.01},
        {"UNKNOWN": -1.0},
        {"A": float("nan")},
        {"UNKNOWN": float("nan")},
        {"A": float("inf")},
        {"A": float("-inf")},
        {"A": True},
        {"A": False},
        {"A": "5.0"},
    ],
    ids=[
        "neg_present",
        "neg_unknown",
        "nan_present",
        "nan_unknown",
        "pos_inf",
        "neg_inf",
        "bool_true",
        "bool_false",
        "numeric_str",
    ],
)
def test_hostile_prior_brand_exposure_validation(bad_prior: dict[Any, Any]) -> None:
    scores = np.array([1.0, 2.0, 3.0])
    brands = ["A", "B", "C"]
    with pytest.raises(ValueError):
        exposure_fairness_rerank(scores, brands=brands, slate_k=3, lam=0.5, prior_brand_exposure=bad_prior)


def test_prior_brand_exposure_aliased_sum_overflow_corrupts_objective() -> None:
    """Duplicate normalized keys ('Nike' + ' Nike ', or None + '') summing to +inf produce NaN penalty."""
    scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    brands = ["Nike", "Adidas", "Puma"]
    aliased_overflow_prior = {"Nike": 1e308, " Nike ": 1e308, "Adidas": 0.0, "Puma": 0.0}

    # Either reject overflow with ValueError OR keep valid non-NaN ranking where Nike is strictly last.
    try:
        out = exposure_fairness_rerank(
            scores, brands=brands, slate_k=3, lam=0.0, prior_brand_exposure=aliased_overflow_prior
        )
    except ValueError:
        return
    assert int(out[-1]) == 0, (
        f"Most-exposed brand Nike (index 0, exp=2e308 -> inf -> NaN) was NOT placed last: {out}"
    )


def test_prior_brand_exposure_aliased_missing_sum_overflow_corrupts_objective() -> None:
    """None and '' both map to MISSING_BRAND_TOKEN and overflow exposures[bid] to +inf -> NaN."""
    scores = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    brands: list[Any] = [None, "Adidas", "Puma"]
    overflow_prior: dict[Any, float] = {None: 1e308, "": 1e308, "Adidas": 0.0, "Puma": 0.0}
    try:
        out = exposure_fairness_rerank(
            scores, brands=brands, slate_k=3, lam=0.0, prior_brand_exposure=overflow_prior
        )
    except ValueError:
        return
    assert int(out[-1]) == 0, (
        f"Most-exposed missing brand (index 0, exp=2e308 -> inf -> NaN) was NOT placed last: {out}"
    )


def test_stateful_batch_length_mismatches() -> None:
    exp_r = StatefulExposureReranker()
    with pytest.raises(ValueError):
        exp_r.rerank_batch([[1.0, 2.0]], [])

    hyb_r = StatefulHybridReranker()
    with pytest.raises(ValueError):
        hyb_r.rerank_batch([[1.0, 2.0]], queries_embeddings=[])
    with pytest.raises(ValueError):
        hyb_r.rerank_batch([[1.0, 2.0]], queries_brands=[])
    with pytest.raises(ValueError):
        hyb_r.rerank_batch([[1.0, 2.0]], queries_sim_matrices=[])


def test_complex_and_string_scores_rejected() -> None:
    with pytest.raises((ValueError, TypeError)):
        normalize_relevance_scores(["a", "b"])  # type: ignore[arg-type]
    # Complex array silently discards imaginary part via ComplexWarning instead of raising!
    with pytest.raises((ValueError, TypeError)):
        normalize_relevance_scores(np.array([1.0 + 2.0j, 3.0 + 0.0j]))  # type: ignore[arg-type]


def test_prior_brand_exposure_extreme_ratio_underflow() -> None:
    """With exp_weight=1e-12 and span=1e308, exp_weight / span underflows to 0.0 (Wait: subnormal ~1e-320 works, check 1e-16)."""
    scores = np.array([1.0, 1.0], dtype=np.float64)
    brands = ["Heavy", "Light"]
    prior = {"Heavy": 1e308, "Light": 0.0}
    out = exposure_fairness_rerank(scores, brands=brands, slate_k=2, lam=1.0 - 1e-15, prior_brand_exposure=prior)
    assert np.array_equal(out, np.array([1, 0])), f"Heavy brand (1e308) beat Light brand (0.0): {out}"


def test_prior_brand_exposure_aliased_missing_keys_sum() -> None:
    scores = np.array([5.0, 5.0, 5.0], dtype=np.float64)
    brands = [None, "Adidas", "Puma"]
    prior = {"": 1.0, "   ": 2.0, "Adidas": 2.5, "Puma": 0.5}
    # Combined missing exposure is 3.0 > Adidas 2.5 > Puma 0.5
    out = exposure_fairness_rerank(scores, brands=brands, slate_k=3, lam=0.0, prior_brand_exposure=prior)
    assert np.array_equal(out, np.array([2, 1, 0]))


@pytest.mark.parametrize(
    "bad_k",
    [True, False, np.bool_(True), -1, -100, 1.5, "5", None],
)
def test_invalid_slate_k_types_and_values(bad_k: Any) -> None:
    s = np.array([1.0, 2.0])
    e = np.eye(2)
    b = ["A", "B"]
    with pytest.raises(ValueError):
        mmr_rerank(s, embeddings=e, slate_k=bad_k)
    with pytest.raises(ValueError):
        exposure_fairness_rerank(s, brands=b, slate_k=bad_k)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=e, brands=b, slate_k=bad_k)


@pytest.mark.parametrize(
    "bad_val",
    [True, False, np.bool_(True), -1e-6, 1.0 + 1e-6, np.nan, np.inf, -np.inf, "0.5", None],
)
def test_invalid_lam_and_alpha_types_and_bounds(bad_val: Any) -> None:
    s = np.array([1.0, 2.0])
    e = np.eye(2)
    b = ["A", "B"]
    with pytest.raises(ValueError):
        mmr_rerank(s, embeddings=e, lam=bad_val)
    with pytest.raises(ValueError):
        exposure_fairness_rerank(s, brands=b, lam=bad_val)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=e, brands=b, lam=bad_val)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=e, brands=b, alpha=bad_val)


def test_missing_required_arguments_by_mode() -> None:
    s = np.array([3.0, 1.0, 2.0])
    e = np.eye(3)
    b = ["A", "B", "C"]

    # mmr_rerank without embeddings or sim_matrix
    for lam in (0.0, 0.5, 1.0 - 1e-6):
        with pytest.raises(ValueError):
            mmr_rerank(s, embeddings=None, sim_matrix=None, slate_k=2, lam=lam)
    assert np.array_equal(mmr_rerank(s, embeddings=None, sim_matrix=None, slate_k=2, lam=1.0), np.array([0, 2]))

    # hybrid missing brands when alpha < 1 and lam < 1
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=e, brands=None, slate_k=2, lam=0.5, alpha=0.5)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=e, brands=None, slate_k=2, lam=0.5, alpha=0.0)
    # hybrid missing embeddings/sim_matrix when alpha > 0 and lam < 1
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=None, brands=b, slate_k=2, lam=0.5, alpha=0.5)
    with pytest.raises(ValueError):
        hybrid_mmr_exposure_rerank(s, embeddings=None, brands=b, slate_k=2, lam=0.5, alpha=1.0)
    # Allowed bypasses
    _assert_valid_slate(hybrid_mmr_exposure_rerank(s, embeddings=e, brands=None, slate_k=2, lam=0.5, alpha=1.0), 3, 2)
    _assert_valid_slate(hybrid_mmr_exposure_rerank(s, embeddings=None, brands=b, slate_k=2, lam=0.5, alpha=0.0), 3, 2)
    _assert_valid_slate(hybrid_mmr_exposure_rerank(s, embeddings=None, brands=None, slate_k=2, lam=1.0, alpha=0.5), 3, 2)


def test_inputs_not_mutated_and_readonly_arrays_supported() -> None:
    rng = np.random.default_rng(209)
    scores = rng.normal(size=12)
    embs = rng.normal(size=(12, 6))
    sim = compute_similarity_matrix(embs)
    brands = [f"B{i % 4}" for i in range(12)]
    prior = {"B0": 2.0, "B1": 0.5}

    scores_copy = scores.copy()
    embs_copy = embs.copy()
    sim_copy = sim.copy()
    brands_copy = list(brands)
    prior_copy = dict(prior)

    scores.flags.writeable = False
    embs.flags.writeable = False
    sim.flags.writeable = False

    mmr_rerank(scores, sim_matrix=sim, slate_k=6, lam=0.6)
    mmr_rerank(scores, embeddings=embs, slate_k=6, lam=0.6)
    exposure_fairness_rerank(scores, brands=brands, slate_k=6, lam=0.6, prior_brand_exposure=prior)
    hybrid_mmr_exposure_rerank(
        scores, sim_matrix=sim, brands=brands, slate_k=6, lam=0.6, alpha=0.5, prior_brand_exposure=prior
    )

    assert np.array_equal(scores, scores_copy)
    assert np.array_equal(embs, embs_copy)
    assert np.array_equal(sim, sim_copy)
    assert brands == brands_copy
    assert prior == prior_copy


def test_bad_score_shapes_and_clip_ranges() -> None:
    with pytest.raises(ValueError):
        normalize_relevance_scores(np.array(5.0))
    with pytest.raises(ValueError):
        normalize_relevance_scores(np.zeros((4, 1)))
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.zeros((4,)))
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.eye(3), clip_min=0.8, clip_max=0.2)
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.eye(3), clip_min=np.nan, clip_max=1.0)
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.eye(3), clip_min=0.0, clip_max=np.inf)


# Exact mathematical invariants


def test_lambda_one_identity_with_hostile_embeddings_brands_and_priors() -> None:
    scores = np.array([2.0, 9.0, 9.0, 1.0, 5.0, 5.0, 7.0, 3.0], dtype=np.float64)
    expected = np.argsort(-scores, kind="mergesort")[:5].astype(np.int64)

    hostile_emb = np.full((8, 4), np.nan, dtype=np.float64)
    hostile_brands: list[Any] = [None, "", "  ", np.nan, "العربية", "brand\x00null", 123, True]
    hostile_prior: dict[Any, Any] = {"A": -999.0, None: float("nan"), "x": float("inf")}

    # Verify exact identity at lam=1.0 even with hostile finite/non-finite embeddings, brands, and priors
    assert np.array_equal(mmr_rerank(scores, embeddings=hostile_emb, slate_k=5, lam=1.0), expected)
    assert np.array_equal(
        exposure_fairness_rerank(scores, brands=hostile_brands, slate_k=5, lam=1.0, prior_brand_exposure=hostile_prior),
        expected,
    )
    assert np.array_equal(
        hybrid_mmr_exposure_rerank(
            scores,
            embeddings=hostile_emb,
            brands=hostile_brands,
            slate_k=5,
            lam=1.0,
            alpha=0.5,
            prior_brand_exposure=hostile_prior,
        ),
        expected,
    )


def test_lambda_one_inconsistency_sim_matrix_nan_vs_embeddings_nan() -> None:
    """At lam=1.0, NaN in embeddings is bypassed, whereas NaN in sim_matrix raises ValueError."""
    scores = np.array([2.0, 9.0, 1.0, 5.0], dtype=np.float64)
    expected = np.argsort(-scores, kind="mergesort")[:3].astype(np.int64)
    hostile_sim = np.full((4, 4), np.nan, dtype=np.float64)

    # Expect consistent bypass with lam=1.0 contract (like embeddings=NaN).
    assert np.array_equal(mmr_rerank(scores, sim_matrix=hostile_sim, slate_k=3, lam=1.0), expected)
    assert np.array_equal(
        hybrid_mmr_exposure_rerank(scores, sim_matrix=hostile_sim, slate_k=3, lam=1.0, alpha=0.5),
        expected,
    )


def test_lambda_zero_pure_diversity_and_pure_fairness() -> None:
    # Pure MMR: 4 items -> 0 and 1 identical, 2 orthogonal, 3 opposite (clipped to 0)
    scores = np.array([10.0, 9.0, 8.0, 7.0], dtype=np.float64)
    embs = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    out_mmr = mmr_rerank(scores, embeddings=embs, slate_k=4, lam=0.0)
    # Step 0: tie at 0 -> rel_norm picks 0. Step 1: 2 & 3 tie at 0 -> rel_norm picks 2. Step 2: 3. Step 3: 1.
    assert np.array_equal(out_mmr, np.array([0, 2, 3, 1]))

    # Pure Exposure-Fairness with skewed priors
    exp_scores = np.array([100.0, 99.0, 1.0, 0.5], dtype=np.float64)
    brands = ["Heavy", "Heavy", "Light", "Light"]
    prior = {"Heavy": 10.0, "Light": 0.0}
    out_exp = exposure_fairness_rerank(exp_scores, brands=brands, slate_k=4, lam=0.0, prior_brand_exposure=prior)
    # Light has strictly lower exposure until both Light items are picked.
    assert np.array_equal(out_exp, np.array([2, 3, 0, 1]))


@pytest.mark.parametrize("lam", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_hybrid_alpha_endpoints_match_across_random_pools(lam: float) -> None:
    for seed in range(20):
        rng = np.random.default_rng(300 + seed)
        n = int(rng.integers(5, 45))
        k = int(rng.integers(1, n + 5))
        dim = int(rng.integers(2, 24))
        scores = rng.normal(scale=5.0, size=n)
        embs = rng.normal(size=(n, dim))
        if seed % 4 == 0:
            embs[0] = 0.0  # mix in zero-norm row
        sim = compute_similarity_matrix(embs)
        brand_pool: list[Any] = [f"B{b}" for b in range(max(1, n // 4))] + [None, "  "]
        brands = [brand_pool[int(rng.integers(0, len(brand_pool)))] for _ in range(n)]
        prior = {f"B{b}": float(rng.uniform(0.0, 4.0)) for b in range(max(1, n // 4))}

        mmr_out = mmr_rerank(scores, sim_matrix=sim, slate_k=k, lam=lam)
        hyb_mmr = hybrid_mmr_exposure_rerank(scores, sim_matrix=sim, brands=None, slate_k=k, lam=lam, alpha=1.0)
        assert np.array_equal(hyb_mmr, mmr_out)

        exp_out = exposure_fairness_rerank(scores, brands=brands, slate_k=k, lam=lam, prior_brand_exposure=prior)
        hyb_exp = hybrid_mmr_exposure_rerank(
            scores,
            embeddings=None,
            brands=brands,
            slate_k=k,
            lam=lam,
            alpha=0.0,
            prior_brand_exposure=prior,
        )
        assert np.array_equal(hyb_exp, exp_out)


def test_mmr_deterministic_unique_and_matches_reference() -> None:
    for seed in range(15):
        rng = np.random.default_rng(400 + seed)
        n = 20
        k = 10
        scores = rng.integers(0, 4, size=n).astype(np.float64)  # frequent exact score ties
        embs = rng.normal(size=(n, 6))
        sim = compute_similarity_matrix(embs)
        for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
            expected = _reference_mmr(scores, sim, k, lam)
            got_1 = mmr_rerank(scores, sim_matrix=sim, slate_k=k, lam=lam)
            got_2 = mmr_rerank(scores, sim_matrix=sim, slate_k=k, lam=lam)
            _assert_valid_slate(got_1, n, k)
            assert np.array_equal(got_1, got_2)
            assert np.array_equal(got_1, expected)


def test_profile_reranker_latency_edge_cases() -> None:
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[])
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], eval_queries=0)
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], eval_queries=-1)
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], warmup_queries=-1)
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], warmup_queries=True)
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], eval_queries=True)
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], eval_queries=1.5)
    with pytest.raises(ValueError):
        profile_reranker_latency("not_callable", query_batches=[1])  # type: ignore[arg-type]

    # warmup=0, eval=1
    r1 = profile_reranker_latency(lambda x: x * 2, query_batches=[1], warmup_queries=0, eval_queries=1)
    assert r1["n_warmup"] == 0 and r1["n_eval"] == 1
    assert r1["cycled"] is False
    assert r1["p50_ms"] == r1["p95_ms"] == r1["p99_ms"] == r1["min_ms"] == r1["max_ms"] == r1["mean_ms"]

    # len(query_batches) > eval_queries -> cycled=False
    r2 = profile_reranker_latency(
        lambda x: x + 1, query_batches=list(range(20)), warmup_queries=0, eval_queries=5
    )
    assert r2["cycled"] is False
    assert r2["n_eval"] == 5

    # len(query_batches) == eval_queries -> cycled=False
    r3 = profile_reranker_latency(
        lambda x: x + 1, query_batches=list(range(5)), warmup_queries=2, eval_queries=5
    )
    assert r3["cycled"] is False

    # Exception inside rerank_fn cleans up polling thread
    threads_before = threading.active_count()

    def boom(_x: int) -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        profile_reranker_latency(boom, query_batches=[1], warmup_queries=0, eval_queries=1)
    assert threading.active_count() == threads_before


# Long-horizon memory-leak and determinism tests


def test_stateful_exposure_5000_queries_memory_and_determinism() -> None:
    n_queries = 5000
    n_cand = 50
    n_brands = 200
    slate_k = 10
    rng = np.random.default_rng(501)
    proc = psutil.Process(os.getpid())

    brand_vocab: list[Any] = [f"Brand_{b}" for b in range(n_brands - 1)] + [None]
    # Pre-generate compact query specs so generator memory isn't confused with reranker leak
    scores_list = [rng.normal(size=n_cand) for _ in range(n_queries)]
    brands_list = [
        [brand_vocab[int(x)] for x in rng.integers(0, n_brands, size=n_cand)]
        for _ in range(n_queries)
    ]

    reranker = StatefulExposureReranker()
    # Warm Python allocators slightly before baseline
    for i in range(20):
        reranker.rerank_query(scores_list[i], brands_list[i], slate_k=slate_k, lam=0.6)
    reranker.reset()
    gc.collect()
    rss_before_mb = proc.memory_info().rss / (1024 ** 2)

    slates_run1: list[np.ndarray] = []
    for i in range(n_queries):
        out = reranker.rerank_query(scores_list[i], brands_list[i], slate_k=slate_k, lam=0.6)
        _assert_valid_slate(out, n_cand, slate_k)
        slates_run1.append(out)

    gc.collect()
    rss_after_mb = proc.memory_info().rss / (1024 ** 2)
    rss_growth_mb = rss_after_mb - rss_before_mb
    assert rss_growth_mb < 50.0, f"StatefulExposureReranker RSS grew by {rss_growth_mb:.2f} MB over 5000 queries"

    snap = reranker.get_exposure_snapshot()
    assert len(snap) <= n_brands
    assert sum(snap.values()) == pytest.approx(n_queries * _DISCOUNT_SUM_10, rel=1e-9, abs=1e-6)

    # reset() clears state and reproduces exact bitwise-identical slates
    reranker.reset()
    assert reranker.get_exposure_snapshot() == {}
    for i in range(n_queries):
        out2 = reranker.rerank_query(scores_list[i], brands_list[i], slate_k=slate_k, lam=0.6)
        assert np.array_equal(out2, slates_run1[i]), f"Determinism mismatch after reset at query {i}"


def test_stateful_hybrid_1000_queries_memory_and_determinism() -> None:
    n_queries = 1000
    n_cand = 50
    dim = 16
    n_brands = 200
    slate_k = 10
    rng = np.random.default_rng(502)
    proc = psutil.Process(os.getpid())

    brand_vocab = [f"Brand_{b}" for b in range(n_brands)]
    scores_list = [rng.normal(size=n_cand) for _ in range(n_queries)]
    embs_list = [rng.normal(size=(n_cand, dim)).astype(np.float32) for _ in range(n_queries)]
    brands_list = [
        [brand_vocab[int(x)] for x in rng.integers(0, n_brands, size=n_cand)]
        for _ in range(n_queries)
    ]

    reranker = StatefulHybridReranker()
    for i in range(10):
        reranker.rerank_query(scores_list[i], embeddings=embs_list[i], brands=brands_list[i], slate_k=slate_k)
    reranker.reset()
    gc.collect()
    rss_before_mb = proc.memory_info().rss / (1024 ** 2)

    slates_run1: list[np.ndarray] = []
    for i in range(n_queries):
        out = reranker.rerank_query(
            scores_list[i],
            embeddings=embs_list[i],
            brands=brands_list[i],
            slate_k=slate_k,
            lam=0.6,
            alpha=0.5,
        )
        _assert_valid_slate(out, n_cand, slate_k)
        slates_run1.append(out)

    gc.collect()
    rss_after_mb = proc.memory_info().rss / (1024 ** 2)
    rss_growth_mb = rss_after_mb - rss_before_mb
    assert rss_growth_mb < 50.0, f"StatefulHybridReranker RSS grew by {rss_growth_mb:.2f} MB over 1000 queries"

    snap = reranker.get_exposure_snapshot()
    assert len(snap) <= n_brands
    assert sum(snap.values()) == pytest.approx(n_queries * _DISCOUNT_SUM_10, rel=1e-9, abs=1e-6)

    # update_state=False must not mutate state
    snap_before_peek = dict(snap)
    reranker.rerank_query(
        scores_list[0],
        embeddings=embs_list[0],
        brands=brands_list[0],
        slate_k=slate_k,
        lam=0.6,
        alpha=0.5,
        update_state=False,
    )
    assert reranker.get_exposure_snapshot() == snap_before_peek

    reranker.reset()
    assert reranker.get_exposure_snapshot() == {}
    for i in range(n_queries):
        out2 = reranker.rerank_query(
            scores_list[i],
            embeddings=embs_list[i],
            brands=brands_list[i],
            slate_k=slate_k,
            lam=0.6,
            alpha=0.5,
        )
        assert np.array_equal(out2, slates_run1[i]), f"Hybrid determinism mismatch after reset at query {i}"
