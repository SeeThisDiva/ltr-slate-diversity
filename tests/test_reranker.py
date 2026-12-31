"""Unit tests for Stage-2 slate re-rankers and latency profiling."""

from __future__ import annotations

import time

import numpy as np
import pytest

from ltr.metrics import brand_coverage, exposure_gini, intra_list_diversity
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


def _make_clustered_problem(seed: int = 7) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build a 30-item pool where top-10 by score are near-duplicates from one brand."""
    rng = np.random.default_rng(seed)
    dim = 16
    centers = rng.normal(size=(4, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    embs = []
    scores = []
    brands = []
    # Top 12 items: clustered tightly near center 0, all BrandA
    for i in range(12):
        vec = centers[0] + 0.02 * rng.normal(size=dim)
        embs.append(vec)
        scores.append(10.0 - 0.05 * i)
        brands.append("BrandA")
    # Remaining 18 items: spread across centers 1..3 and BrandB..BrandD
    for i in range(18):
        cluster_idx = 1 + (i % 3)
        vec = centers[cluster_idx] + 0.05 * rng.normal(size=dim)
        embs.append(vec)
        scores.append(9.2 - 0.05 * i)
        brands.append(["BrandB", "BrandC", "BrandD"][i % 3])

    return np.asarray(scores, dtype=np.float64), np.asarray(embs, dtype=np.float64), brands


def test_normalize_brand_and_scores() -> None:
    assert normalize_brand(None) == MISSING_BRAND_TOKEN
    assert normalize_brand("") == MISSING_BRAND_TOKEN
    assert normalize_brand("   \t\n ") == MISSING_BRAND_TOKEN
    assert normalize_brand(float("nan")) == MISSING_BRAND_TOKEN
    assert normalize_brand("  Acme  ") == "Acme"
    assert normalize_brand("nan") == "nan"

    assert normalize_relevance_scores([]).shape == (0,)
    assert np.allclose(normalize_relevance_scores([5.0, 5.0, 5.0]), [1.0, 1.0, 1.0])
    scaled = normalize_relevance_scores([2.0, 6.0, 10.0])
    assert np.allclose(scaled, [0.0, 0.5, 1.0])


def test_compute_similarity_matrix_handles_zero_norm_and_symmetry() -> None:
    emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sim = compute_similarity_matrix(emb, clip_min=0.0, clip_max=1.0)
    assert sim.shape == (4, 4)
    assert np.all(np.isfinite(sim))
    assert np.allclose(sim, sim.T)
    assert np.all(sim[1, :] == 0.0)
    assert np.all(sim[:, 1] == 0.0)
    assert sim[0, 3] == 0.0
    assert np.isclose(sim[0, 2], 1.0 / np.sqrt(2.0))

    empty_sim = compute_similarity_matrix(np.empty((0, 4)))
    assert empty_sim.shape == (0, 0)


def test_lambda_one_matches_stage1_top_k_exactly() -> None:
    scores = np.array([2.0, 5.0, 5.0, 1.0, 9.0, 4.0, 4.0, 8.0, 7.0, 6.0, 3.0, 0.0])
    rng = np.random.default_rng(123)
    embs = rng.normal(size=(scores.size, 8))
    brands = [f"B{i % 4}" for i in range(scores.size)]
    expected = np.argsort(-scores, kind="mergesort")[:10]

    # MMR bypasses similarity math at lam=1.0 (works even without embeddings/sim_matrix)
    mmr_idx = mmr_rerank(scores, embeddings=None, sim_matrix=None, slate_k=10, lam=1.0)
    exp_idx = exposure_fairness_rerank(scores, brands=brands, slate_k=10, lam=1.0)
    hyb_idx = hybrid_mmr_exposure_rerank(
        scores, embeddings=None, brands=None, slate_k=10, lam=1.0, alpha=0.5
    )

    assert mmr_idx.dtype == np.int64
    assert exp_idx.dtype == np.int64
    assert hyb_idx.dtype == np.int64
    assert np.array_equal(mmr_idx, expected)
    assert np.array_equal(exp_idx, expected)
    assert np.array_equal(hyb_idx, expected)
    assert np.array_equal(mmr_rerank(scores, embeddings=embs, slate_k=10, lam=1.0), expected)


@pytest.mark.parametrize("lam", [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
def test_hybrid_reduces_to_mmr_and_exposure_fairness(lam: float) -> None:
    scores, embs, brands = _make_clustered_problem(seed=99)
    sim = compute_similarity_matrix(embs)
    prior = {"BrandA": 2.5, "BrandC": 0.4}

    mmr_idx = mmr_rerank(scores, sim_matrix=sim, slate_k=10, lam=lam)
    hyb_mmr = hybrid_mmr_exposure_rerank(
        scores, sim_matrix=sim, brands=None, slate_k=10, lam=lam, alpha=1.0
    )
    assert np.array_equal(hyb_mmr, mmr_idx)

    exp_idx = exposure_fairness_rerank(
        scores, brands=brands, slate_k=10, lam=lam, prior_brand_exposure=prior
    )
    hyb_exp = hybrid_mmr_exposure_rerank(
        scores,
        embeddings=None,
        brands=brands,
        slate_k=10,
        lam=lam,
        alpha=0.0,
        prior_brand_exposure=prior,
    )
    assert np.array_equal(hyb_exp, exp_idx)


def test_mmr_strictly_increases_ild_on_clustered_candidates() -> None:
    scores, embs, _ = _make_clustered_problem(seed=11)
    top_idx = mmr_rerank(scores, embeddings=embs, slate_k=10, lam=1.0)
    div_idx = mmr_rerank(scores, embeddings=embs, slate_k=10, lam=0.5)

    assert len(set(div_idx.tolist())) == 10
    ild_top = intra_list_diversity(embs[top_idx])
    ild_div = intra_list_diversity(embs[div_idx])
    assert ild_div > ild_top + 0.25


def test_exposure_fairness_reduces_gini_and_increases_unique_brands() -> None:
    scores, _, brands = _make_clustered_problem(seed=17)
    all_brands = sorted(set(brands))

    top_idx = exposure_fairness_rerank(scores, brands=brands, slate_k=10, lam=1.0)
    fair_idx = exposure_fairness_rerank(scores, brands=brands, slate_k=10, lam=0.5)

    top_slate_brands = [[brands[i] for i in top_idx]]
    fair_slate_brands = [[brands[i] for i in fair_idx]]

    gini_top = exposure_gini(top_slate_brands, all_brands=all_brands)
    gini_fair = exposure_gini(fair_slate_brands, all_brands=all_brands)
    cov_top = brand_coverage(top_slate_brands, all_brands=all_brands)
    cov_fair = brand_coverage(fair_slate_brands, all_brands=all_brands)

    assert gini_fair < gini_top
    assert cov_fair["unique_brands_shown"] > cov_top["unique_brands_shown"]


def test_stateful_exposure_reranker_lifecycle() -> None:
    # Two brands with identical top scores across consecutive queries
    scores = np.array([5.0, 4.9, 4.8, 4.0, 3.9, 3.8], dtype=np.float64)
    brands = ["BrandA", "BrandA", "BrandA", "BrandB", "BrandB", "BrandB"]

    reranker = StatefulExposureReranker()
    slate_1 = reranker.rerank_query(scores, brands, slate_k=3, lam=0.5, update_state=True)
    snap_1 = reranker.get_exposure_snapshot()
    assert sum(snap_1.values()) == pytest.approx(sum(1.0 / np.log2(r + 1.0) for r in range(1, 4)))

    # update_state=False must leave state untouched
    slate_peek = reranker.rerank_query(scores, brands, slate_k=3, lam=0.5, update_state=False)
    assert reranker.get_exposure_snapshot() == snap_1

    slate_2 = reranker.rerank_query(scores, brands, slate_k=3, lam=0.5, update_state=True)
    assert np.array_equal(slate_peek, slate_2)
    snap_2 = reranker.get_exposure_snapshot()
    assert snap_2["BrandA"] >= snap_1["BrandA"]
    assert snap_2["BrandB"] > snap_1.get("BrandB", 0.0) or slate_1[0] != slate_2[0]

    # Batch execution matches sequential updates
    batch_reranker = StatefulExposureReranker()
    batch_slates = batch_reranker.rerank_batch([scores, scores], [brands, brands], slate_k=3, lam=0.5)
    assert np.array_equal(batch_slates[0], slate_1)
    assert np.array_equal(batch_slates[1], slate_2)
    assert batch_reranker.get_exposure_snapshot() == snap_2

    # reset() reproduces exact identical sequence
    reranker.reset()
    assert reranker.get_exposure_snapshot() == {}
    slate_1_after = reranker.rerank_query(scores, brands, slate_k=3, lam=0.5, update_state=True)
    slate_2_after = reranker.rerank_query(scores, brands, slate_k=3, lam=0.5, update_state=True)
    assert np.array_equal(slate_1_after, slate_1)
    assert np.array_equal(slate_2_after, slate_2)


def test_stateful_hybrid_reranker_matches_stateless_and_updates_state() -> None:
    scores, embs, brands = _make_clustered_problem(seed=5)
    reranker = StatefulHybridReranker()
    s1 = reranker.rerank_query(scores, embeddings=embs, brands=brands, slate_k=5, lam=0.6, alpha=0.5)
    expected_s1 = hybrid_mmr_exposure_rerank(
        scores, embeddings=embs, brands=brands, slate_k=5, lam=0.6, alpha=0.5
    )
    assert np.array_equal(s1, expected_s1)
    snap_1 = reranker.get_exposure_snapshot()
    assert len(snap_1) > 0

    s2_batch = reranker.rerank_batch(
        [scores], queries_embeddings=[embs], queries_brands=[brands], slate_k=5, lam=0.6, alpha=0.5
    )
    assert s2_batch[0].shape == (5,)
    reranker.reset()
    assert reranker.get_exposure_snapshot() == {}


def test_edge_cases_and_missing_brands() -> None:
    # K_c = 0
    empty_s = np.empty(0, dtype=np.float64)
    empty_e = np.empty((0, 4), dtype=np.float64)
    assert mmr_rerank(empty_s, embeddings=empty_e, slate_k=10, lam=0.5).size == 0
    assert exposure_fairness_rerank(empty_s, brands=[], slate_k=10, lam=0.5).size == 0
    assert hybrid_mmr_exposure_rerank(empty_s, embeddings=empty_e, brands=[], slate_k=10, lam=0.5).size == 0

    # K_c = 1
    s1 = np.array([3.5])
    e1 = np.array([[0.0, 0.0, 0.0]])
    assert np.array_equal(mmr_rerank(s1, embeddings=e1, slate_k=10, lam=0.5), np.array([0]))
    assert np.array_equal(exposure_fairness_rerank(s1, brands=[None], slate_k=10, lam=0.5), np.array([0]))
    assert np.array_equal(
        hybrid_mmr_exposure_rerank(s1, embeddings=e1, brands=["  "], slate_k=10, lam=0.5), np.array([0])
    )

    # K_c < slate_k and slate_k = 0
    s3 = np.array([1.0, 3.0, 2.0])
    e3 = np.eye(3)
    b3 = [None, "", "   "]
    assert mmr_rerank(s3, embeddings=e3, slate_k=0, lam=0.5).size == 0
    assert exposure_fairness_rerank(s3, brands=b3, slate_k=0, lam=0.5).size == 0
    assert hybrid_mmr_exposure_rerank(s3, embeddings=e3, brands=b3, slate_k=0, lam=0.5).size == 0
    res = exposure_fairness_rerank(s3, brands=b3, slate_k=10, lam=0.5)
    assert np.array_equal(res, np.array([1, 2, 0]))

    # Constant scores + zero-norm embeddings
    s_const = np.array([2.0, 2.0, 2.0, 2.0])
    e_zero = np.zeros((4, 5))
    out_mmr = mmr_rerank(s_const, embeddings=e_zero, slate_k=4, lam=0.5)
    assert sorted(out_mmr.tolist()) == [0, 1, 2, 3]

    # Missing brands normalized identically to MISSING_BRAND_TOKEN in prior exposure
    res_missing = exposure_fairness_rerank(
        np.array([1.0, 1.0]),
        brands=[None, "Acme"],
        slate_k=2,
        lam=0.0,
        prior_brand_exposure={MISSING_BRAND_TOKEN: 5.0},
    )
    assert np.array_equal(res_missing, np.array([1, 0]))


@pytest.mark.parametrize("bad_val", [-0.01, 1.01, float("nan"), float("inf"), True])
def test_invalid_lam_and_alpha_raise_value_error(bad_val: float) -> None:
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


def test_invalid_inputs_and_non_finite_raise_value_error() -> None:
    with pytest.raises(ValueError):
        mmr_rerank(np.array([1.0, np.nan]), embeddings=np.eye(2), lam=0.5)
    with pytest.raises(ValueError):
        exposure_fairness_rerank(np.array([1.0, np.inf]), brands=["A", "B"], lam=0.5)
    with pytest.raises(ValueError):
        compute_similarity_matrix(np.array([[1.0, np.nan]]))
    with pytest.raises(ValueError):
        mmr_rerank(np.array([1.0, 2.0]), embeddings=np.eye(2), slate_k=-1)
    with pytest.raises(ValueError):
        mmr_rerank(np.array([1.0, 2.0]), embeddings=np.eye(2), slate_k=True)
    with pytest.raises(ValueError):
        exposure_fairness_rerank(np.array([1.0, 2.0]), brands=["A"], lam=0.5)
    with pytest.raises(ValueError):
        mmr_rerank(np.array([1.0, 2.0]), embeddings=None, sim_matrix=None, lam=0.5)
    with pytest.raises(ValueError):
        mmr_rerank(np.array([1.0, 2.0]), sim_matrix=np.eye(3), lam=0.5)
    with pytest.raises(ValueError):
        exposure_fairness_rerank(
            np.array([1.0, 2.0]), brands=["A", "B"], lam=0.5, prior_brand_exposure={"A": -1.0}
        )


def test_profile_reranker_latency_cold_warm_separation_and_speed() -> None:
    # Cold vs warm separation check with explicit first-call delay
    calls = {"count": 0}

    def slow_cold_fn(_batch: int) -> None:
        if calls["count"] == 0:
            time.sleep(0.015)
        calls["count"] += 1

    cold_report = profile_reranker_latency(
        slow_cold_fn, query_batches=[0, 1, 2], warmup_queries=5, eval_queries=20
    )
    assert cold_report["cold_ms"] >= 10.0
    assert cold_report["p50_ms"] < 5.0
    assert cold_report["cycled"] is True
    assert cold_report["n_warmup"] == 5
    assert cold_report["n_eval"] == 20
    assert cold_report["peak_ram_gb"] > 0.0

    expected_keys = {
        "cold_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "mean_ms",
        "std_ms",
        "min_ms",
        "max_ms",
        "qps",
        "n_warmup",
        "n_eval",
        "peak_ram_gb",
        "cycled",
    }
    assert expected_keys.issubset(cold_report.keys())

    # Sub-2ms p99 check on 50-candidate pools for MMR, Exposure-Fairness, and Hybrid
    rng = np.random.default_rng(42)
    batches = []
    for _ in range(100):
        sc = rng.normal(size=50)
        em = rng.normal(size=(50, 32))
        sim = compute_similarity_matrix(em)
        br = [f"Brand{j % 12}" for j in range(50)]
        batches.append((sc, em, sim, br))

    mmr_prof = profile_reranker_latency(
        lambda b: mmr_rerank(b[0], sim_matrix=b[2], slate_k=10, lam=0.75),
        query_batches=batches,
        warmup_queries=50,
        eval_queries=1000,
    )
    exp_prof = profile_reranker_latency(
        lambda b: exposure_fairness_rerank(b[0], brands=b[3], slate_k=10, lam=0.75),
        query_batches=batches,
        warmup_queries=50,
        eval_queries=1000,
    )
    hyb_prof = profile_reranker_latency(
        lambda b: hybrid_mmr_exposure_rerank(b[0], sim_matrix=b[2], brands=b[3], slate_k=10, lam=0.75, alpha=0.5),
        query_batches=batches,
        warmup_queries=50,
        eval_queries=1000,
    )

    assert mmr_prof["p99_ms"] < 2.0
    assert exp_prof["p99_ms"] < 2.0
    assert hyb_prof["p99_ms"] < 2.0
    assert mmr_prof["cycled"] is True

    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[])
    with pytest.raises(ValueError):
        profile_reranker_latency(lambda x: x, query_batches=[1], eval_queries=0)
