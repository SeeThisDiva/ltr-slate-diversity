from __future__ import annotations

"""Phase 1: Ranking and slate-diversity metrics implemented from scratch in NumPy.

Every ranking metric strictly avoids cross-query leakage, validates inputs, and
handles edge cases (empty lists, single documents, IDCG == 0, and score ties).
"""

import numpy as np
from typing import Iterable, Mapping, Sequence


def _validate_eta(eta: float) -> float:
    if isinstance(eta, bool) or not isinstance(eta, (int, float, np.integer, np.floating)):
        raise ValueError(f"eta must be a finite non-negative real number, got {eta!r}")
    eta_val = float(eta)
    if not np.isfinite(eta_val) or eta_val < 0.0:
        raise ValueError(f"eta must be finite and non-negative, got {eta!r}")
    return eta_val


def _validate_rel_threshold(rel_threshold: float) -> float:
    if isinstance(rel_threshold, bool) or not isinstance(
        rel_threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"rel_threshold must be a finite positive real number, got {rel_threshold!r}")
    val = float(rel_threshold)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"rel_threshold must be finite and > 0, got {rel_threshold!r}")
    return val


def _validate_1d_finite(arr: np.ndarray, name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_:
        raise ValueError(f"{name} must contain real numeric values, not bool")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real numeric values, not complex")
    try:
        out = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric values") from exc
    if out.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {out.shape}")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return out


def _validate_k(k: int | None) -> int | None:
    if k is None:
        return None
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be an integer or None, got {type(k).__name__}")
    k_int = int(k)
    if k_int <= 0:
        raise ValueError(f"k must be a positive integer or None, got {k_int}")
    return k_int


def _compute_gains(y_true: np.ndarray, gain_type: str = "exponential") -> np.ndarray:
    if gain_type == "linear":
        return y_true.astype(np.float64, copy=False)
    if gain_type == "exponential":
        if y_true.size > 0 and np.max(y_true) > 1000.0:
            raise ValueError(
                f"Exponential gain 2^y - 1 would overflow float64 for max(y)={np.max(y_true)}"
            )
        return np.expm1(y_true * np.log(2.0))
    raise ValueError(f"Unsupported gain_type: {gain_type!r}. Use 'exponential' or 'linear'.")


def _group_ranges(qids: np.ndarray) -> list[np.ndarray]:
    q_arr = np.asarray(qids)
    if q_arr.ndim != 1:
        raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
    if q_arr.size == 0:
        return []
    if np.issubdtype(q_arr.dtype, np.floating) and not np.all(np.isfinite(q_arr)):
        raise ValueError("qids contains non-finite values (NaN or Inf)")
    if q_arr.dtype == object:
        for item in q_arr.tolist():
            if item is None or (isinstance(item, (float, np.floating)) and not np.isfinite(float(item))):
                raise ValueError(f"qids contains invalid/non-finite entry: {item!r}")
    order = np.argsort(q_arr, kind="mergesort")
    sorted_q = q_arr[order]
    boundaries = np.flatnonzero(sorted_q[1:] != sorted_q[:-1]) + 1
    return np.split(order, boundaries)


def _discounted_gains(
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int | None = 10,
    gain_type: str = "exponential",
    ignore_ties: bool = False,
) -> float:
    n = y_true.size
    if n == 0:
        return 0.0
    k_eff = n if k is None else min(k, n)
    gains = _compute_gains(y_true, gain_type=gain_type)
    # 1-indexed positions r = 1..n -> discount = 1 / log2(r + 1)
    positions = np.arange(1, n + 1, dtype=np.float64)
    discounts = 1.0 / np.log2(positions + 1.0)

    order = np.argsort(-y_score, kind="mergesort")
    if ignore_ties:
        return float(np.sum(gains[order[:k_eff]] * discounts[:k_eff]))

    # Exact McSherry & Najork (2008) tie-averaging matching sklearn.metrics.dcg_score
    sorted_scores = y_score[order]
    sorted_gains = gains[order]
    cum_discounts = np.empty(n + 1, dtype=np.float64)
    cum_discounts[0] = 0.0
    np.cumsum(discounts, out=cum_discounts[1:])

    change_idx = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    total = 0.0
    for start, end in zip(starts, ends):
        if start >= k_eff:
            break
        capped_end = min(int(end), k_eff)
        mean_gain = float(np.mean(sorted_gains[int(start):int(end)]))
        disc_mass = float(cum_discounts[capped_end] - cum_discounts[int(start)])
        total += mean_gain * disc_mass
    return float(total)


def dcg_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    k: int | None = 10,
    gain_type: str = "exponential",
    ignore_ties: bool = False,
) -> float:
    """Compute Discounted Cumulative Gain at cutoff k for a single query.

    Uses discount 1 / log2(rank + 1) with 1-indexed ranks and matches
    ``sklearn.metrics.dcg_score`` including McSherry & Najork tie-averaging.
    """
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    if yt.size != ys.size:
        raise ValueError(f"Length mismatch: len(y_true)={yt.size} != len(y_score)={ys.size}")
    if yt.size > 0 and np.any(yt < 0):
        raise ValueError("y_true must be non-negative for DCG/NDCG")
    k_val = _validate_k(k)
    return _discounted_gains(yt, ys, k=k_val, gain_type=gain_type, ignore_ties=ignore_ties)


def ndcg_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    k: int | None = 10,
    gain_type: str = "exponential",
    ignore_ties: bool = False,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at cutoff k for a single query.

    Zero-relevant queries (IDCG == 0) return 0.0 to match ``sklearn.metrics.ndcg_score``.
    For single-document queries, returns 1.0 if y_true[0] > 0 else 0.0.
    """
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    if yt.size != ys.size:
        raise ValueError(f"Length mismatch: len(y_true)={yt.size} != len(y_score)={ys.size}")
    if yt.size > 0 and np.any(yt < 0):
        raise ValueError("y_true must be non-negative for NDCG")
    k_val = _validate_k(k)
    # Always validate gain_type & exponential overflow guard (even for n == 0 or n == 1)
    gains = _compute_gains(yt, gain_type=gain_type)
    if yt.size == 0:
        return 0.0
    if yt.size == 1:
        return 1.0 if gains[0] > 0.0 else 0.0

    max_gain = float(np.max(gains))
    if max_gain <= 0.0:
        return 0.0
    # Scale gains to [0, 1] so huge finite linear labels (e.g. 1e308) never cause inf/inf NaN.
    scaled_gains = gains / max_gain
    idcg = _discounted_gains(scaled_gains, yt, k=k_val, gain_type="linear", ignore_ties=True)
    if idcg <= 0.0:
        return 0.0
    dcg = _discounted_gains(scaled_gains, ys, k=k_val, gain_type="linear", ignore_ties=ignore_ties)
    return float(np.clip(dcg / idcg, 0.0, 1.0))


def mean_ndcg_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
    k: int | None = 10,
    gain_type: str = "exponential",
    ignore_ties: bool = False,
) -> float:
    """Compute macro-averaged NDCG@k across query groups without cross-query leakage."""
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    q_arr = np.asarray(qids)
    k_val = _validate_k(k)
    _compute_gains(np.empty(0, dtype=np.float64), gain_type=gain_type)
    if q_arr.ndim != 1:
        raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
    if not (yt.size == ys.size == q_arr.size):
        raise ValueError(
            f"Length mismatch: y_true={yt.size}, y_score={ys.size}, qids={q_arr.size}"
        )
    if yt.size == 0:
        return 0.0
    groups = _group_ranges(q_arr)
    vals = [
        ndcg_at_k(yt[idx], ys[idx], k=k_val, gain_type=gain_type, ignore_ties=ignore_ties)
        for idx in groups
    ]
    return float(np.mean(vals))


def mrr_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    k: int | None = 10,
    rel_threshold: float = 1.0,
    ignore_ties: bool = False,
) -> float:
    """Compute Reciprocal Rank at cutoff k for a single query.

    When ``ignore_ties=False``, ties are averaged analytically across the tied
    positions so constant scores yield an exact order-independent expectation.
    """
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    if yt.size != ys.size:
        raise ValueError(f"Length mismatch: len(y_true)={yt.size} != len(y_score)={ys.size}")
    if yt.size > 0 and np.any(yt < 0):
        raise ValueError("y_true must be non-negative for MRR")
    k_val = _validate_k(k)
    thresh = _validate_rel_threshold(rel_threshold)
    if yt.size == 0:
        return 0.0
    k_eff = yt.size if k_val is None else min(k_val, yt.size)
    order = np.argsort(-ys, kind="mergesort")
    rel = (yt[order] >= thresh)

    if ignore_ties:
        hits = np.flatnonzero(rel[:k_eff])
        return 0.0 if hits.size == 0 else float(1.0 / (int(hits[0]) + 1))

    sorted_scores = ys[order]
    change_idx = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [yt.size]))
    for start, end in zip(starts, ends):
        if start >= k_eff:
            break
        s, e = int(start), int(end)
        group_rel = rel[s:e]
        m = int(np.sum(group_rel))
        if m == 0:
            continue
        group_size = e - s
        capped_len = min(e, k_eff) - s
        # Expected 1/rank of the first relevant item inside a random permutation of the tie group.
        # P(first hit is at offset j in 0..capped_len-1) using falling factorials.
        prob_no_hit_before = 1.0
        exp_rr = 0.0
        for offset in range(capped_len):
            remaining = group_size - offset
            p_hit_here = prob_no_hit_before * (m / remaining)
            exp_rr += p_hit_here / float(s + offset + 1)
            prob_no_hit_before *= max(0.0, (remaining - m) / remaining)
            if prob_no_hit_before <= 0.0:
                break
        return float(exp_rr)
    return 0.0


def mean_mrr_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
    k: int | None = 10,
    rel_threshold: float = 1.0,
    ignore_ties: bool = False,
) -> float:
    """Compute macro-averaged MRR@k across query groups."""
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    q_arr = np.asarray(qids)
    k_val = _validate_k(k)
    thresh = _validate_rel_threshold(rel_threshold)
    if q_arr.ndim != 1:
        raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
    if not (yt.size == ys.size == q_arr.size):
        raise ValueError(
            f"Length mismatch: y_true={yt.size}, y_score={ys.size}, qids={q_arr.size}"
        )
    if yt.size == 0:
        return 0.0
    groups = _group_ranges(q_arr)
    return float(
        np.mean(
            [
                mrr_at_k(
                    yt[idx],
                    ys[idx],
                    k=k_val,
                    rel_threshold=thresh,
                    ignore_ties=ignore_ties,
                )
                for idx in groups
            ]
        )
    )


def map_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    k: int | None = 10,
    rel_threshold: float = 1.0,
    ignore_ties: bool = False,
) -> float:
    """Compute Average Precision at cutoff k (AP@k) for a single query.

    Uses standard IR denominator min(#relevant, k). Returns 0.0 if no relevant items exist.
    When ``ignore_ties=False``, uses the exact tie-group expected AP contribution
    (McSherry & Najork / exact linearity of expectation over random tie permutations):
    for a tied block [s, e) with m relevant docs out of G, at each position r in [s, e)
    capped at k, E[rel_r * (prev_hits + rel_r) / r] = (m/G) * (1 + B + (r-1-s)*(m-1)/(G-1)) / r.
    """
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    if yt.size != ys.size:
        raise ValueError(f"Length mismatch: len(y_true)={yt.size} != len(y_score)={ys.size}")
    if yt.size > 0 and np.any(yt < 0):
        raise ValueError("y_true must be non-negative for MAP")
    k_val = _validate_k(k)
    thresh = _validate_rel_threshold(rel_threshold)
    if yt.size == 0:
        return 0.0
    total_rel = int(np.sum(yt >= thresh))
    if total_rel == 0:
        return 0.0
    k_eff = yt.size if k_val is None else min(k_val, yt.size)
    order = np.argsort(-ys, kind="mergesort")
    rel_sorted = (yt[order] >= thresh).astype(np.float64)

    if ignore_ties:
        rel_top = rel_sorted[:k_eff]
        if np.sum(rel_top) == 0.0:
            return 0.0
        cum_hits = np.cumsum(rel_top)
        ranks = np.arange(1, k_eff + 1, dtype=np.float64)
        precisions = cum_hits / ranks
        denom = float(min(total_rel, k_eff))
        return float(np.sum(precisions * rel_top) / denom)

    # Exact order-independent expected AP@k under uniform random tie-breaking
    sorted_scores = ys[order]
    change_idx = np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [yt.size]))
    hits_before = 0.0
    ap_num = 0.0
    for start, end in zip(starts, ends):
        if start >= k_eff:
            break
        s, e = int(start), int(end)
        g_size = e - s
        m = float(np.sum(rel_sorted[s:e]))
        if m > 0.0:
            capped_end = min(e, k_eff)
            p_rel = m / g_size
            p_other = (m - 1.0) / (g_size - 1.0) if g_size > 1 else 0.0
            for pos in range(s, capped_end):
                rank_1 = float(pos + 1)
                expected_hits_given_rel = 1.0 + hits_before + float(pos - s) * p_other
                ap_num += p_rel * (expected_hits_given_rel / rank_1)
        hits_before += m

    denom = float(min(total_rel, k_eff))
    return float(np.clip(ap_num / denom, 0.0, 1.0))


def mean_map_at_k(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
    k: int | None = 10,
    rel_threshold: float = 1.0,
    ignore_ties: bool = False,
) -> float:
    """Compute macro-averaged MAP@k across query groups."""
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    q_arr = np.asarray(qids)
    k_val = _validate_k(k)
    thresh = _validate_rel_threshold(rel_threshold)
    if q_arr.ndim != 1:
        raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
    if not (yt.size == ys.size == q_arr.size):
        raise ValueError(
            f"Length mismatch: y_true={yt.size}, y_score={ys.size}, qids={q_arr.size}"
        )
    if yt.size == 0:
        return 0.0
    groups = _group_ranges(q_arr)
    return float(
        np.mean(
            [
                map_at_k(
                    yt[idx],
                    ys[idx],
                    k=k_val,
                    rel_threshold=thresh,
                    ignore_ties=ignore_ties,
                )
                for idx in groups
            ]
        )
    )


def intra_list_diversity(
    embeddings_or_sim: np.ndarray,
    is_similarity_matrix: bool = False,
) -> float:
    """Compute Intra-List Diversity: mean pairwise cosine distance (1 - sim) over i < j.

    Handles zero-norm rows safely without NaN, clamps similarities to [-1, 1],
    and returns 0.0 for slates with <= 1 item.
    """
    arr = np.asarray(embeddings_or_sim, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError("embeddings_or_sim contains non-finite values (NaN or Inf)")
    n = arr.shape[0]
    if n <= 1:
        return 0.0

    if is_similarity_matrix:
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"Similarity matrix must be square, got {arr.shape}")
        if not np.allclose(arr, arr.T, atol=1e-6, rtol=1e-5):
            raise ValueError("Similarity matrix must be symmetric")
        if np.any(arr > 1.0 + 1e-5) or np.any(arr < -1.0 - 1e-5):
            raise ValueError(
                f"Similarity matrix entries must lie within [-1, 1] (got [{arr.min():.4g}, {arr.max():.4g}])"
            )
        sim = np.clip(arr, -1.0, 1.0)
    else:
        if arr.shape[1] == 0:
            return 1.0
        row_max = np.max(np.abs(arr), axis=1, keepdims=True)
        safe_max = np.where(row_max > 0.0, row_max, 1.0)
        scaled = np.where(row_max > 0.0, arr / safe_max, 0.0)
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        normed = np.where(norms > 0.0, scaled / safe_norms, 0.0)
        sim = np.clip(normed @ normed.T, -1.0, 1.0)

    tri_i, tri_j = np.triu_indices(n, k=1)
    pair_sims = sim[tri_i, tri_j]
    return float(np.mean(1.0 - pair_sims))


_MISSING_KEY: Any = object()


def _brand_identity_key(brand: Any) -> Any:
    """Map None/blank brands to a private sentinel that never collides with literal strings."""
    if brand is None:
        return _MISSING_KEY
    text = str(brand).strip()
    return _MISSING_KEY if text == "" else text


def exposure_gini(
    slates_brands: Sequence[Sequence[str]],
    all_brands: Iterable[str] | None = None,
    attention_fn: str = "log",
    eta: float = 1.0,
) -> float:
    """Compute seller/brand Exposure Gini across one or more ranked slates.

    Assigns position attention v(r) = 1 / log2(r + 1) (when attention_fn='log')
    or v(r) = 1 / r^eta (when attention_fn='power') for 1-indexed rank r.
    Returns 0.0 for <= 1 unique brand or zero total exposure.
    """
    if attention_fn not in ("log", "power"):
        raise ValueError(f"Unsupported attention_fn: {attention_fn!r}")
    eta_val = _validate_eta(eta)
    exposures: dict[Any, float] = {}
    if all_brands is not None:
        for b in all_brands:
            exposures[_brand_identity_key(b)] = 0.0

    for slate in slates_brands:
        for rank_idx, brand in enumerate(slate, start=1):
            key = _brand_identity_key(brand)
            if attention_fn == "log":
                attn = 1.0 / np.log2(rank_idx + 1.0)
            else:
                attn = float(rank_idx ** (-eta_val))
            exposures[key] = exposures.get(key, 0.0) + float(attn)

    if len(exposures) <= 1:
        return 0.0
    vals = np.sort(np.asarray(list(exposures.values()), dtype=np.float64))
    total = float(np.sum(vals))
    if total <= 0.0:
        return 0.0
    m = vals.size
    ranks = np.arange(1, m + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * ranks - m - 1.0) * vals) / (m * total))
    return float(np.clip(gini, 0.0, 1.0))


def brand_exposure_shares(
    slates_brands: Sequence[Sequence[str]],
    attention_fn: str = "log",
    eta: float = 1.0,
) -> dict[str, float]:
    """Return normalized exposure share per brand sorted descending."""
    if attention_fn not in ("log", "power"):
        raise ValueError(f"Unsupported attention_fn: {attention_fn!r}")
    eta_val = _validate_eta(eta)
    raw: dict[str, float] = {}
    for slate in slates_brands:
        for rank_idx, brand in enumerate(slate, start=1):
            key = "__MISSING_BRAND__" if brand is None or str(brand).strip() == "" else str(brand)
            if attention_fn == "log":
                attn = 1.0 / np.log2(rank_idx + 1.0)
            else:
                attn = float(rank_idx ** (-eta_val))
            raw[key] = raw.get(key, 0.0) + float(attn)
    total = sum(raw.values())
    if total <= 0.0:
        return {}
    return dict(sorted(((k, v / total) for k, v in raw.items()), key=lambda kv: (-kv[1], kv[0])))


def brand_coverage(
    slates_brands: Sequence[Sequence[str]],
    all_brands: Iterable[str] | None = None,
) -> dict[str, float | int]:
    """Compute unique brands shown, catalog coverage fraction, and mean unique brands per slate."""
    shown: set[Any] = set()
    per_slate_counts: list[int] = []
    for slate in slates_brands:
        s_brands = {_brand_identity_key(b) for b in slate}
        shown.update(s_brands)
        per_slate_counts.append(len(s_brands))

    if all_brands is not None:
        universe = {_brand_identity_key(b) for b in all_brands}
        cov = float(len(shown & universe) / len(universe)) if len(universe) > 0 else 0.0
        catalog_size = len(universe)
    else:
        cov = 1.0 if len(shown) > 0 else 0.0
        catalog_size = len(shown)

    return {
        "unique_brands_shown": int(len(shown)),
        "catalog_brands": int(catalog_size),
        "catalog_coverage": float(cov),
        "mean_unique_brands_per_slate": float(np.mean(per_slate_counts)) if per_slate_counts else 0.0,
    }


def evaluate_ranking_predictions(
    y_true: np.ndarray | Sequence[float],
    y_score: np.ndarray | Sequence[float],
    qids: np.ndarray | Sequence[int],
    ks: Sequence[int] = (5, 10),
    gain_type: str = "exponential",
    rel_threshold: float = 1.0,
) -> dict[str, float | int]:
    """Evaluate predictions across query groups on NDCG@k, MRR@10, MAP@10, and zero-rel stats."""
    yt = _validate_1d_finite(y_true, "y_true")
    ys = _validate_1d_finite(y_score, "y_score")
    q_arr = np.asarray(qids)
    if q_arr.ndim != 1:
        raise ValueError(f"qids must be 1D, got shape {q_arr.shape}")
    if not (yt.size == ys.size == q_arr.size):
        raise ValueError(
            f"Length mismatch: y_true={yt.size}, y_score={ys.size}, qids={q_arr.size}"
        )
    ks_valid = [_validate_k(k) for k in ks]
    if not ks_valid or any(k is None for k in ks_valid):
        raise ValueError("ks must be a non-empty sequence of positive integers")
    ks_int = [int(k) for k in ks_valid if k is not None]
    _compute_gains(np.empty(0, dtype=np.float64), gain_type=gain_type)
    thresh = _validate_rel_threshold(rel_threshold)
    groups = _group_ranges(q_arr)
    n_queries = len(groups)
    zero_rel = 0
    ndcg_lists: dict[int, list[float]] = {k_int: [] for k_int in ks_int}
    mrr_list: list[float] = []
    map_list: list[float] = []

    for idx in groups:
        yq = yt[idx]
        sq = ys[idx]
        if np.all(yq <= 0.0):
            zero_rel += 1
        for k_int in ks_int:
            ndcg_lists[k_int].append(ndcg_at_k(yq, sq, k=k_int, gain_type=gain_type))
        mrr_list.append(mrr_at_k(yq, sq, k=10, rel_threshold=thresh))
        map_list.append(map_at_k(yq, sq, k=10, rel_threshold=thresh))

    out: dict[str, float | int] = {
        "n_queries": int(n_queries),
        "n_docs": int(yt.size),
        "zero_relevant_queries": int(zero_rel),
    }
    for k_int in ks_int:
        out[f"ndcg@{k_int}"] = float(np.mean(ndcg_lists[k_int])) if n_queries else 0.0
    out["mrr@10"] = float(np.mean(mrr_list)) if n_queries else 0.0
    out["map@10"] = float(np.mean(map_list)) if n_queries else 0.0
    return out


def _flatten_qid_split(split: Mapping[str, np.ndarray] | np.ndarray | Sequence[Any]) -> set[Any]:
    if isinstance(split, Mapping):
        out: set[Any] = set()
        for val in split.values():
            out.update(_flatten_qid_split(val))
        return out
    arr = np.asarray(split)
    if arr.ndim != 1:
        raise ValueError(f"Each query-ID split must be 1D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("Query-ID split contains non-finite values (NaN or Inf)")
    out_set: set[Any] = set()
    for item in arr.tolist():
        if item is None or (isinstance(item, (float, np.floating)) and not np.isfinite(float(item))):
            raise ValueError(f"Query-ID split contains invalid/non-finite entry: {item!r}")
        out_set.add(item)
    return out_set


def assert_zero_query_leakage(
    *qid_splits: Mapping[str, np.ndarray] | np.ndarray | Sequence[Any],
) -> None:
    """Verify pairwise disjointness across query-ID arrays or mappings of arrays."""
    sets = [_flatten_qid_split(s) for s in qid_splits]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlap = sets[i] & sets[j]
            if overlap:
                sample = sorted(overlap, key=str)[:5]
                raise AssertionError(
                    f"Query-ID leakage detected between split {i} and split {j}: "
                    f"{len(overlap)} overlapping IDs (sample: {sample})"
                )
