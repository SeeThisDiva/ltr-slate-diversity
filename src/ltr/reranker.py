"""Vectorized Stage-2 slate re-rankers for relevance, diversity, and exposure fairness.

Provides:
- ``mmr_rerank``: Maximal Marginal Relevance (Carbonell & Goldstein, 1998)
- ``exposure_fairness_rerank``: Amortized cumulative-exposure fairness re-ranking
- ``hybrid_mmr_exposure_rerank``: Unified objective interpolating MMR and fairness
- ``StatefulExposureReranker`` / ``StatefulHybridReranker``: Cross-query exposure tracking
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

MISSING_BRAND_TOKEN = "__MISSING_BRAND__"
_EPS = 1e-12
_MAX_CACHED_DISCOUNTS = 256
_POSITION_DISCOUNTS = 1.0 / np.log2(np.arange(1, _MAX_CACHED_DISCOUNTS + 1, dtype=np.float64) + 1.0)


def normalize_brand(brand: Any, missing_brand_token: str = MISSING_BRAND_TOKEN) -> str:
    """Normalize a brand/seller identifier, mapping missing or blank values to a sentinel."""
    if type(brand) is str:
        text = brand.strip()
        return text if text else missing_brand_token
    if brand is None:
        return missing_brand_token
    if isinstance(brand, (float, np.floating)) and math.isnan(float(brand)):
        return missing_brand_token
    if type(brand).__name__ == "Decimal":
        try:
            if brand.is_nan():
                return missing_brand_token
        except Exception:
            pass
    text = str(brand).strip()
    return text if text else missing_brand_token


def _validate_1d_finite(arr: np.ndarray | Sequence[float], name: str) -> np.ndarray:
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


def _validate_unit_interval(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or out > 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}")
    return out


def _validate_slate_k(slate_k: int) -> int:
    if isinstance(slate_k, bool) or not isinstance(slate_k, (int, np.integer)):
        raise ValueError(f"slate_k must be a non-negative integer, got {slate_k!r}")
    k_val = int(slate_k)
    if k_val < 0:
        raise ValueError(f"slate_k must be non-negative, got {k_val}")
    return k_val


def _normalize_scores_validated(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    s_min = float(arr.min())
    s_max = float(arr.max())
    if s_max == s_min:
        return np.ones(arr.shape, dtype=np.float64)
    span = s_max - s_min
    if not math.isfinite(span):
        # Prescale by 0.5 so extreme spans like [-1e308, 1e308] never overflow to inf/NaN.
        half_min = 0.5 * s_min
        half_span = 0.5 * s_max - half_min
        out = (0.5 * arr - half_min) / half_span
    else:
        # Handle both ordinary spans and subnormal spans (preserve ordering down to float64 min).
        out = (arr - s_min) / span
    np.clip(out, 0.0, 1.0, out=out)
    return out


def normalize_relevance_scores(scores: np.ndarray | Sequence[float]) -> np.ndarray:
    """Min-max normalize 1D finite relevance scores to [0.0, 1.0].

    Empty inputs return an empty float64 array. Constant score vectors map to all 1.0.
    """
    return _normalize_scores_validated(_validate_1d_finite(scores, "scores"))


def compute_similarity_matrix(
    embeddings: np.ndarray,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> np.ndarray:
    """Compute symmetrized cosine similarity matrix from 2D item embeddings.

    Zero-norm rows remain zero vectors (no NaN/Inf). Outputs are symmetrized
    as ``0.5 * (S + S.T)`` and clipped to ``[clip_min, clip_max]``.
    """
    c_min = float(clip_min)
    c_max = float(clip_max)
    if not (math.isfinite(c_min) and math.isfinite(c_max)) or c_min > c_max:
        raise ValueError(f"Invalid clip range: [{clip_min!r}, {clip_max!r}]")

    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2:
        raise ValueError(f"embeddings must be a 2D array, got shape {emb.shape}")
    if emb.size > 0 and not np.all(np.isfinite(emb)):
        raise ValueError("embeddings contains non-finite values (NaN or Inf)")

    n = emb.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    if emb.shape[1] == 0:
        return np.clip(np.zeros((n, n), dtype=np.float64), c_min, c_max)

    # Row-wise max-abs prescaling avoids L2-norm overflow (>=1e154) and underflow (<=1e-162).
    row_max = np.max(np.abs(emb), axis=1, keepdims=True)
    nonzero_row = row_max > 0.0
    safe_max = np.where(nonzero_row, row_max, 1.0)
    scaled = np.where(nonzero_row, emb / safe_max, 0.0)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    nonzero = norms > 0.0
    safe_norms = np.where(nonzero, norms, 1.0)
    normed = np.where(nonzero, scaled / safe_norms, 0.0)
    sim = normed @ normed.T
    sim = 0.5 * (sim + sim.T)
    np.clip(sim, c_min, c_max, out=sim)
    return sim


def _validate_sim_matrix(sim_matrix: np.ndarray, n: int) -> np.ndarray:
    sim = np.asarray(sim_matrix, dtype=np.float64)
    if sim.ndim != 2 or sim.shape != (n, n):
        raise ValueError(f"sim_matrix must have shape ({n}, {n}), got {sim.shape}")
    if sim.size > 0 and not np.all(np.isfinite(sim)):
        raise ValueError("sim_matrix contains non-finite values (NaN or Inf)")
    if sim.size > 0:
        if not np.allclose(sim, sim.T, atol=1e-6, rtol=1e-5):
            raise ValueError("sim_matrix must be symmetric")
        if np.any(sim > 1.0 + 1e-5) or np.any(sim < -1.0 - 1e-5):
            raise ValueError(
                f"sim_matrix entries must lie in [-1, 1], got [{float(sim.min()):.4g}, {float(sim.max()):.4g}]"
            )
    return sim


def _validate_embeddings(embeddings: np.ndarray, n: int) -> np.ndarray:
    emb = np.asarray(embeddings, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != n:
        raise ValueError(
            f"embeddings must be 2D with {n} rows matching scores, got shape {emb.shape}"
        )
    if emb.size > 0 and not np.all(np.isfinite(emb)):
        raise ValueError("embeddings contains non-finite values (NaN or Inf)")
    return emb


def _validate_brands_sequence(brands: Sequence[Any], n: int) -> None:
    if isinstance(brands, (str, bytes)):
        raise ValueError("brands must be a sequence of brand identifiers, not a bare string or bytes")
    if len(brands) != n:
        raise ValueError(f"Length mismatch: len(scores)={n} != len(brands)={len(brands)}")


def _resolve_similarity_matrix(
    n: int,
    embeddings: np.ndarray | None,
    sim_matrix: np.ndarray | None,
) -> np.ndarray:
    if sim_matrix is not None:
        return _validate_sim_matrix(sim_matrix, n)
    if embeddings is None:
        raise ValueError("Either embeddings or sim_matrix must be provided when redundancy weight > 0")
    emb = _validate_embeddings(embeddings, n)
    return compute_similarity_matrix(emb, clip_min=0.0, clip_max=1.0)


def _encode_brands(
    brands: Sequence[Any],
    n: int,
    prior_brand_exposure: Mapping[Any, float] | None,
    missing_brand_token: str,
) -> tuple[np.ndarray, np.ndarray]:
    _validate_brands_sequence(brands, n)

    brand_to_id: dict[str, int] = {}
    raw_str_to_id: dict[str, int] = {}
    brand_ids = np.empty(n, dtype=np.int64)
    for i, raw_brand in enumerate(brands):
        if type(raw_brand) is str:
            bid = raw_str_to_id.get(raw_brand)
            if bid is not None:
                brand_ids[i] = bid
                continue
            stripped = raw_brand.strip()
            norm = stripped if stripped else missing_brand_token
            bid = brand_to_id.get(norm)
            if bid is None:
                bid = len(brand_to_id)
                brand_to_id[norm] = bid
            raw_str_to_id[raw_brand] = bid
            brand_ids[i] = bid
        else:
            norm = normalize_brand(raw_brand, missing_brand_token=missing_brand_token)
            bid = brand_to_id.get(norm)
            if bid is None:
                bid = len(brand_to_id)
                brand_to_id[norm] = bid
            brand_ids[i] = bid

    exposures = np.zeros(len(brand_to_id), dtype=np.float64)
    if prior_brand_exposure:
        for raw_key, raw_val in prior_brand_exposure.items():
            if isinstance(raw_val, bool) or not isinstance(
                raw_val, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"prior_brand_exposure[{raw_key!r}] must be a real number >= 0, got {raw_val!r}"
                )
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"prior_brand_exposure[{raw_key!r}] must be finite and >= 0, got {raw_val!r}"
                )
            norm_key = normalize_brand(raw_key, missing_brand_token=missing_brand_token)
            bid = brand_to_id.get(norm_key)
            if bid is not None:
                exposures[bid] += val
        if exposures.size > 0 and not np.all(np.isfinite(exposures)):
            raise ValueError(
                "Sum of aliased prior_brand_exposure entries overflowed float64"
            )

    return brand_ids, exposures


def _select_best_index(objective: np.ndarray, rel_norm: np.ndarray, available: np.ndarray | None = None) -> int:
    """Pick argmax of objective, breaking exact ties by descending rel_norm then ascending index."""
    best_idx = int(objective.argmax())
    best_val = objective[best_idx]
    if available is not None and not available[best_idx]:
        # All available entries tied at -inf: fall back safely to highest rel_norm among available.
        return int(np.where(available, rel_norm, -np.inf).argmax())
    objective[best_idx] = -np.inf
    next_idx = int(objective.argmax())
    if objective[next_idx] != best_val:
        return best_idx
    objective[best_idx] = best_val
    tied_mask = (objective == best_val) if available is None else ((objective == best_val) & available)
    return int(np.where(tied_mask, rel_norm, -np.inf).argmax())


def _top_k_indices(scores: np.ndarray, k_eff: int) -> np.ndarray:
    if k_eff == 0 or scores.size == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")[:k_eff]
    return order.astype(np.int64, copy=False)


def _position_discounts(k: int) -> np.ndarray:
    if k <= _MAX_CACHED_DISCOUNTS:
        return _POSITION_DISCOUNTS[:k]
    ranks = np.arange(1, k + 1, dtype=np.float64)
    return 1.0 / np.log2(ranks + 1.0)


def _update_exposure_dict(
    exposure_map: dict[str, float],
    brands: Sequence[Any],
    selected: np.ndarray,
    missing_brand_token: str,
) -> None:
    if selected.size == 0:
        return
    discounts = _position_discounts(selected.size)
    for pos, idx in enumerate(selected):
        key = normalize_brand(brands[int(idx)], missing_brand_token=missing_brand_token)
        exposure_map[key] = exposure_map.get(key, 0.0) + float(discounts[pos])


def _greedy_rerank(
    scores_arr: np.ndarray,
    k_eff: int,
    lam: float,
    alpha: float,
    sim_matrix: np.ndarray | None,
    brand_ids: np.ndarray | None,
    exposures: np.ndarray | None,
) -> np.ndarray:
    n = scores_arr.size
    if k_eff == 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    if lam == 1.0:
        return _top_k_indices(scores_arr, k_eff)

    rel_norm = _normalize_scores_validated(scores_arr)
    weighted_rel = lam * rel_norm
    selected = np.empty(k_eff, dtype=np.int64)
    available = np.ones(n, dtype=bool)
    max_sim = np.zeros(n, dtype=np.float64)
    sim_weight = (1.0 - lam) * alpha
    exp_weight = (1.0 - lam) * (1.0 - alpha)
    use_sim = sim_matrix is not None and alpha > 0.0
    use_exp = brand_ids is not None and exposures is not None and alpha < 1.0
    discounts = _position_discounts(k_eff) if use_exp else None
    has_selected = False

    objective = np.empty(n, dtype=np.float64)
    if use_exp:
        brand_rem_count = np.bincount(brand_ids, minlength=exposures.size)
        brand_pen = np.empty(exposures.size, dtype=np.float64)
        active_brands = brand_rem_count > 0
    else:
        brand_rem_count = None
        brand_pen = None
        active_brands = None

    for step in range(k_eff):
        objective[:] = weighted_rel

        if use_sim and has_selected:
            objective -= sim_weight * max_sim

        if use_exp:
            rem_brand_exp = exposures[active_brands]
            min_e = float(rem_brand_exp.min())
            max_e = float(rem_brand_exp.max())
            span = max_e - min_e
            if span > _EPS:
                np.subtract(exposures, min_e, out=brand_pen)
                brand_pen *= exp_weight / span
                objective -= brand_pen[brand_ids]

        objective[~available] = -np.inf

        best_idx = _select_best_index(objective, rel_norm, available)
        selected[step] = best_idx
        available[best_idx] = False

        if use_sim:
            if not has_selected:
                max_sim[:] = sim_matrix[:, best_idx]
                has_selected = True
            else:
                np.maximum(max_sim, sim_matrix[:, best_idx], out=max_sim)

        if use_exp:
            best_bid = int(brand_ids[best_idx])
            exposures[best_bid] += float(discounts[step])
            rem_c = int(brand_rem_count[best_bid]) - 1
            brand_rem_count[best_bid] = rem_c
            if rem_c == 0:
                active_brands[best_bid] = False

    return selected


def mmr_rerank(
    scores: np.ndarray | Sequence[float],
    embeddings: np.ndarray | None = None,
    sim_matrix: np.ndarray | None = None,
    slate_k: int = 10,
    lam: float = 0.75,
) -> np.ndarray:
    """Re-rank candidates using vectorized Maximal Marginal Relevance (MMR).

    Maximizes ``lam * rel_norm[d] - (1 - lam) * max_{s in S} sim(d, s)`` greedily.
    At ``lam == 1.0``, returns exact Stage-1 top-``k`` indices bypassing similarity math.
    """
    scores_arr = _validate_1d_finite(scores, "scores")
    lam_val = _validate_unit_interval(lam, "lam")
    k_val = _validate_slate_k(slate_k)
    n = scores_arr.size
    k_eff = min(k_val, n)

    if lam_val == 1.0:
        if sim_matrix is not None:
            sim_chk = np.asarray(sim_matrix)
            if sim_chk.ndim != 2 or sim_chk.shape != (n, n):
                raise ValueError(f"sim_matrix must have shape ({n}, {n}), got {sim_chk.shape}")
        elif embeddings is not None:
            emb_chk = np.asarray(embeddings)
            if emb_chk.ndim != 2 or emb_chk.shape[0] != n:
                raise ValueError(
                    f"embeddings must be 2D with {n} rows matching scores, got shape {emb_chk.shape}"
                )
        return _top_k_indices(scores_arr, k_eff)

    if k_eff == 0 or n == 0:
        if sim_matrix is not None:
            _validate_sim_matrix(sim_matrix, n)
        elif embeddings is not None:
            _validate_embeddings(embeddings, n)
        else:
            raise ValueError("Either embeddings or sim_matrix must be provided when lam < 1.0")
        return np.empty(0, dtype=np.int64)

    sim = _resolve_similarity_matrix(n, embeddings, sim_matrix)
    return _greedy_rerank(
        scores_arr=scores_arr,
        k_eff=k_eff,
        lam=lam_val,
        alpha=1.0,
        sim_matrix=sim,
        brand_ids=None,
        exposures=None,
    )


def exposure_fairness_rerank(
    scores: np.ndarray | Sequence[float],
    brands: Sequence[Any],
    slate_k: int = 10,
    lam: float = 0.75,
    prior_brand_exposure: Mapping[Any, float] | None = None,
    missing_brand_token: str = MISSING_BRAND_TOKEN,
) -> np.ndarray:
    """Re-rank candidates balancing relevance and amortized brand exposure fairness.

    Tracks cumulative brand attention ``E(b) = prior(b) + sum_{r in slate(b)} 1 / log2(r + 1)``
    and penalizes each remaining candidate by its min-max normalized exposure ratio.
    """
    scores_arr = _validate_1d_finite(scores, "scores")
    lam_val = _validate_unit_interval(lam, "lam")
    k_val = _validate_slate_k(slate_k)
    n = scores_arr.size
    _validate_brands_sequence(brands, n)
    k_eff = min(k_val, n)

    if lam_val == 1.0:
        return _top_k_indices(scores_arr, k_eff)
    if k_eff == 0 or n == 0:
        return np.empty(0, dtype=np.int64)

    brand_ids, exposures = _encode_brands(
        brands=brands,
        n=n,
        prior_brand_exposure=prior_brand_exposure,
        missing_brand_token=missing_brand_token,
    )
    return _greedy_rerank(
        scores_arr=scores_arr,
        k_eff=k_eff,
        lam=lam_val,
        alpha=0.0,
        sim_matrix=None,
        brand_ids=brand_ids,
        exposures=exposures,
    )


def hybrid_mmr_exposure_rerank(
    scores: np.ndarray | Sequence[float],
    embeddings: np.ndarray | None = None,
    brands: Sequence[Any] | None = None,
    slate_k: int = 10,
    lam: float = 0.75,
    alpha: float = 0.5,
    prior_brand_exposure: Mapping[Any, float] | None = None,
    sim_matrix: np.ndarray | None = None,
    missing_brand_token: str = MISSING_BRAND_TOKEN,
) -> np.ndarray:
    """Re-rank candidates combining MMR similarity diversity and brand exposure fairness.

    Objective:
    ``lam * rel_norm[d] - (1 - lam) * (alpha * max_sim[d] + (1 - alpha) * exp_penalty[d])``

    Setting ``alpha=1.0`` reduces exactly to ``mmr_rerank``; setting ``alpha=0.0`` reduces
    exactly to ``exposure_fairness_rerank``.
    """
    scores_arr = _validate_1d_finite(scores, "scores")
    lam_val = _validate_unit_interval(lam, "lam")
    alpha_val = _validate_unit_interval(alpha, "alpha")
    k_val = _validate_slate_k(slate_k)
    n = scores_arr.size
    k_eff = min(k_val, n)

    if brands is not None:
        _validate_brands_sequence(brands, n)
    if lam_val == 1.0:
        if sim_matrix is not None:
            sim_chk = np.asarray(sim_matrix)
            if sim_chk.ndim != 2 or sim_chk.shape != (n, n):
                raise ValueError(f"sim_matrix must have shape ({n}, {n}), got {sim_chk.shape}")
        elif embeddings is not None:
            emb_chk = np.asarray(embeddings)
            if emb_chk.ndim != 2 or emb_chk.shape[0] != n:
                raise ValueError(
                    f"embeddings must be 2D with {n} rows matching scores, got shape {emb_chk.shape}"
                )
        return _top_k_indices(scores_arr, k_eff)
    if sim_matrix is not None:
        _validate_sim_matrix(sim_matrix, n)
    elif embeddings is not None:
        _validate_embeddings(embeddings, n)

    need_sim = alpha_val > 0.0
    need_exp = alpha_val < 1.0
    if need_sim and sim_matrix is None and embeddings is None:
        raise ValueError("Either embeddings or sim_matrix must be provided when alpha > 0 and lam < 1")
    if need_exp and brands is None:
        raise ValueError("brands must be provided when alpha < 1 and lam < 1")

    if k_eff == 0 or n == 0:
        return np.empty(0, dtype=np.int64)

    resolved_sim = _resolve_similarity_matrix(n, embeddings, sim_matrix) if need_sim else None
    if need_exp:
        brand_ids, exposures = _encode_brands(
            brands=brands,
            n=n,
            prior_brand_exposure=prior_brand_exposure,
            missing_brand_token=missing_brand_token,
        )
    else:
        brand_ids, exposures = None, None

    return _greedy_rerank(
        scores_arr=scores_arr,
        k_eff=k_eff,
        lam=lam_val,
        alpha=alpha_val,
        sim_matrix=resolved_sim,
        brand_ids=brand_ids,
        exposures=exposures,
    )


def _slice_normalized_prior(
    brand_exposure: dict[str, float],
    brands: Sequence[Any] | None,
    missing_brand_token: str,
) -> dict[str, float] | None:
    """Extract only the candidate pool's brands from an already-normalized exposure map.

    Avoids O(|catalog_brands|) scans inside _encode_brands when the catalog has 10k+ brands.
    """
    if not brand_exposure or brands is None or isinstance(brands, (str, bytes)):
        return None
    local: dict[str, float] = {}
    for raw_b in brands:
        key = (
            raw_b.strip() or missing_brand_token
            if type(raw_b) is str
            else normalize_brand(raw_b, missing_brand_token=missing_brand_token)
        )
        val = brand_exposure.get(key)
        if val is not None:
            local[key] = val
    return local or None


class StatefulExposureReranker:
    """Amortized brand exposure fairness re-ranker maintaining state across queries."""

    def __init__(self, missing_brand_token: str = MISSING_BRAND_TOKEN) -> None:
        self.missing_brand_token = str(missing_brand_token)
        self.brand_exposure: dict[str, float] = {}

    def reset(self) -> None:
        """Clear accumulated brand exposure state."""
        self.brand_exposure.clear()

    def get_exposure_snapshot(self) -> dict[str, float]:
        """Return a shallow copy of current cumulative brand exposures."""
        return dict(self.brand_exposure)

    def rerank_query(
        self,
        scores: np.ndarray | Sequence[float],
        brands: Sequence[Any],
        slate_k: int = 10,
        lam: float = 0.75,
        update_state: bool = True,
    ) -> np.ndarray:
        """Re-rank one query slate using accumulated exposure and optionally update state."""
        local_prior = _slice_normalized_prior(self.brand_exposure, brands, self.missing_brand_token)
        selected = exposure_fairness_rerank(
            scores=scores,
            brands=brands,
            slate_k=slate_k,
            lam=lam,
            prior_brand_exposure=local_prior,
            missing_brand_token=self.missing_brand_token,
        )
        if update_state:
            _update_exposure_dict(self.brand_exposure, brands, selected, self.missing_brand_token)
        return selected

    def rerank_batch(
        self,
        queries_scores: Sequence[np.ndarray | Sequence[float]],
        queries_brands: Sequence[Sequence[Any]],
        slate_k: int = 10,
        lam: float = 0.75,
        update_state: bool = True,
    ) -> list[np.ndarray]:
        """Sequentially re-rank a batch of queries, updating state between queries when enabled."""
        if len(queries_scores) != len(queries_brands):
            raise ValueError(
                f"Length mismatch: len(queries_scores)={len(queries_scores)} "
                f"!= len(queries_brands)={len(queries_brands)}"
            )
        return [
            self.rerank_query(
                scores=q_scores,
                brands=q_brands,
                slate_k=slate_k,
                lam=lam,
                update_state=update_state,
            )
            for q_scores, q_brands in zip(queries_scores, queries_brands)
        ]


class StatefulHybridReranker:
    """Amortized hybrid MMR + brand exposure fairness re-ranker maintaining state across queries."""

    def __init__(self, missing_brand_token: str = MISSING_BRAND_TOKEN) -> None:
        self.missing_brand_token = str(missing_brand_token)
        self.brand_exposure: dict[str, float] = {}

    def reset(self) -> None:
        """Clear accumulated brand exposure state."""
        self.brand_exposure.clear()

    def get_exposure_snapshot(self) -> dict[str, float]:
        """Return a shallow copy of current cumulative brand exposures."""
        return dict(self.brand_exposure)

    def rerank_query(
        self,
        scores: np.ndarray | Sequence[float],
        embeddings: np.ndarray | None = None,
        brands: Sequence[Any] | None = None,
        slate_k: int = 10,
        lam: float = 0.75,
        alpha: float = 0.5,
        sim_matrix: np.ndarray | None = None,
        update_state: bool = True,
    ) -> np.ndarray:
        """Re-rank one query slate with the hybrid objective and optionally update exposure state."""
        local_prior = _slice_normalized_prior(self.brand_exposure, brands, self.missing_brand_token)
        selected = hybrid_mmr_exposure_rerank(
            scores=scores,
            embeddings=embeddings,
            brands=brands,
            slate_k=slate_k,
            lam=lam,
            alpha=alpha,
            prior_brand_exposure=local_prior,
            sim_matrix=sim_matrix,
            missing_brand_token=self.missing_brand_token,
        )
        if update_state and brands is not None:
            _update_exposure_dict(self.brand_exposure, brands, selected, self.missing_brand_token)
        return selected

    def rerank_batch(
        self,
        queries_scores: Sequence[np.ndarray | Sequence[float]],
        queries_embeddings: Sequence[np.ndarray | None] | None = None,
        queries_brands: Sequence[Sequence[Any] | None] | None = None,
        queries_sim_matrices: Sequence[np.ndarray | None] | None = None,
        slate_k: int = 10,
        lam: float = 0.75,
        alpha: float = 0.5,
        update_state: bool = True,
    ) -> list[np.ndarray]:
        """Sequentially re-rank a batch of queries using the hybrid objective."""
        n_q = len(queries_scores)
        if queries_embeddings is not None and len(queries_embeddings) != n_q:
            raise ValueError(
                f"Length mismatch: len(queries_scores)={n_q} != len(queries_embeddings)={len(queries_embeddings)}"
            )
        if queries_brands is not None and len(queries_brands) != n_q:
            raise ValueError(
                f"Length mismatch: len(queries_scores)={n_q} != len(queries_brands)={len(queries_brands)}"
            )
        if queries_sim_matrices is not None and len(queries_sim_matrices) != n_q:
            raise ValueError(
                f"Length mismatch: len(queries_scores)={n_q} != len(queries_sim_matrices)={len(queries_sim_matrices)}"
            )

        results: list[np.ndarray] = []
        for i in range(n_q):
            emb = None if queries_embeddings is None else queries_embeddings[i]
            brs = None if queries_brands is None else queries_brands[i]
            sim = None if queries_sim_matrices is None else queries_sim_matrices[i]
            results.append(
                self.rerank_query(
                    scores=queries_scores[i],
                    embeddings=emb,
                    brands=brs,
                    slate_k=slate_k,
                    lam=lam,
                    alpha=alpha,
                    sim_matrix=sim,
                    update_state=update_state,
                )
            )
        return results
