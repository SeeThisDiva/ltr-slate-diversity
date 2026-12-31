"""MSLR-WEB10K data loader, query-safe splitting, and integrity checks.

Supports both native SVMLight ``.txt`` splits (``train.txt``, ``vali.txt``,
``test.txt``) and Hugging Face nested Parquet splits (``train.parquet``,
``validation.parquet``, ``test.parquet`` from ``philipphager/MSLR-WEB10k``).
When both formats exist, native ``.txt`` is preferred.

Reading nested Parquet files uses a two-pass, batch-streamed PyArrow path that
pre-allocates contiguous ``float32`` feature storage directly and places rows
in sorted ``query_id`` order, avoiding a full-split ``float64`` copy in RAM.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ltr.utils import resolve_project_path, set_global_seed

MSLR_NUM_FEATURES = 136
_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "val": "val",
    "validation": "val",
    "vali": "val",
    "test": "test",
}
_SPLIT_FILENAMES: dict[str, tuple[str, str]] = {
    "train": ("train.txt", "train.parquet"),
    "val": ("vali.txt", "validation.parquet"),
    "test": ("test.txt", "test.parquet"),
}


def _normalize_split_name(split: str) -> str:
    key = split.strip().lower()
    if key not in _SPLIT_ALIASES:
        valid = ", ".join(sorted(_SPLIT_ALIASES))
        raise ValueError(f"Unknown MSLR split {split!r}. Expected one of: {valid}.")
    return _SPLIT_ALIASES[key]


def _validate_max_queries(max_queries: int | None) -> int | None:
    if max_queries is None:
        return None
    if isinstance(max_queries, bool) or not isinstance(max_queries, (int, np.integer)):
        raise ValueError(f"max_queries must be a positive integer or None, got {max_queries!r}.")
    value = int(max_queries)
    if value < 1:
        raise ValueError(f"max_queries must be >= 1, got {value}.")
    return value


def _select_query_ids(
    unique_qids: np.ndarray,
    max_queries: int | None,
    seed: int,
) -> np.ndarray:
    """Return sorted target query_ids, deterministically subsampling if requested."""
    sorted_qids = np.sort(np.asarray(unique_qids, dtype=np.int64))
    if max_queries is None or max_queries >= len(sorted_qids):
        return sorted_qids
    rng = np.random.default_rng(seed)
    chosen = rng.choice(sorted_qids, size=max_queries, replace=False)
    return np.sort(chosen.astype(np.int64, copy=False))


def _resolve_split_file(split_key: str, mslr_dir: str | Path) -> Path:
    base = resolve_project_path(mslr_dir)
    txt_name, pq_name = _SPLIT_FILENAMES[split_key]
    txt_path = base / txt_name
    if txt_path.is_file():
        return txt_path
    pq_path = base / pq_name
    if pq_path.is_file():
        return pq_path
    raise FileNotFoundError(
        f"MSLR split {split_key!r} not found in {base}. "
        f"Expected {txt_name!r} or {pq_name!r}."
    )


def _validate_qid_array(qids: np.ndarray, name: str = "qids") -> np.ndarray:
    arr = np.asarray(qids)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf).")
    if arr.dtype == object:
        for item in arr.tolist():
            if item is None or (isinstance(item, (float, np.floating)) and not np.isfinite(float(item))):
                raise ValueError(f"{name} contains invalid/non-finite entry: {item!r}")
    return arr


def assert_zero_query_leakage(*qid_splits: np.ndarray) -> None:
    """Raise AssertionError if any pair of query-ID arrays shares a query_id."""
    if len(qid_splits) < 2:
        return
    unique_sets: list[set[Any]] = []
    for idx, qids in enumerate(qid_splits):
        arr = _validate_qid_array(qids, name=f"split_{idx}")
        # Key by (type_bucket, value) so e.g. int 1 and str "1" or uint64/int64 never collide falsely
        unique_sets.append(set(arr.tolist()))
    for i in range(len(unique_sets)):
        for j in range(i + 1, len(unique_sets)):
            if not unique_sets[i] or not unique_sets[j]:
                continue
            overlap = unique_sets[i] & unique_sets[j]
            if overlap:
                sample = sorted(overlap, key=str)[:10]
                raise AssertionError(
                    f"Query leakage detected between split {i} and split {j}: "
                    f"{len(overlap)} overlapping query_id(s), sample={sample}"
                )


def compute_group_slices(
    qids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group rows contiguously by query_id using a stable mergesort.

    Args:
        qids: 1D array of query identifiers.

    Returns:
        Tuple ``(order_idx, unique_qids, group_sizes)`` where applying
        ``order_idx`` groups rows contiguously by sorted ``query_id`` while
        preserving relative row order within each query.
    """
    qids_arr = _validate_qid_array(qids, name="qids")
    if qids_arr.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=qids_arr.dtype),
            np.empty(0, dtype=np.int64),
        )
    order_idx = np.argsort(qids_arr, kind="mergesort").astype(np.int64, copy=False)
    sorted_qids = qids_arr[order_idx]
    unique_qids, group_sizes = np.unique(sorted_qids, return_counts=True)
    return (
        order_idx,
        unique_qids,
        group_sizes.astype(np.int64, copy=False),
    )


def split_by_query_id(
    qids: np.ndarray,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create disjoint boolean train/val/test masks grouped by query_id.

    Args:
        qids: 1D array of query identifiers.
        train_frac: Fraction of unique queries assigned to train.
        val_frac: Fraction of unique queries assigned to validation.
        seed: Random seed controlling query permutation.

    Returns:
        Tuple ``(train_mask, val_mask, test_mask)`` of boolean arrays matching
        ``len(qids)`` with zero ``query_id`` overlap across splits.
    """
    if (
        isinstance(train_frac, bool)
        or isinstance(val_frac, bool)
        or not isinstance(train_frac, (int, float, np.integer, np.floating))
        or not isinstance(val_frac, (int, float, np.integer, np.floating))
    ):
        raise ValueError("train_frac and val_frac must be real non-bool numbers.")
    tr_f = float(train_frac)
    va_f = float(val_frac)
    if not (np.isfinite(tr_f) and np.isfinite(va_f)):
        raise ValueError("train_frac and val_frac must be finite numbers.")
    if tr_f < 0.0 or va_f < 0.0:
        raise ValueError(
            f"Split fractions must be non-negative, got train_frac={tr_f}, val_frac={va_f}."
        )
    frac_sum = tr_f + va_f
    if frac_sum <= 0.0 or frac_sum > 1.0:
        raise ValueError(
            f"train_frac + val_frac must be in (0, 1], got {frac_sum} "
            f"(train_frac={tr_f}, val_frac={va_f})."
        )

    qids_arr = _validate_qid_array(qids, name="qids")
    n_rows = qids_arr.size
    if n_rows == 0:
        empty = np.zeros(0, dtype=bool)
        return empty, empty.copy(), empty.copy()

    unique_qids = np.unique(qids_arr)
    n_queries = unique_qids.size

    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_qids)

    n_train = int(round(n_queries * tr_f))
    n_train = min(max(n_train, 0), n_queries)
    if abs(frac_sum - 1.0) <= 1e-12:
        n_val = n_queries - n_train
    else:
        n_val = int(round(n_queries * va_f))
        n_val = min(max(n_val, 0), n_queries - n_train)

    train_qids = perm[:n_train]
    val_qids = perm[n_train : n_train + n_val]
    test_qids = perm[n_train + n_val :]

    train_mask = np.isin(qids_arr, train_qids)
    val_mask = np.isin(qids_arr, val_qids)
    test_mask = np.isin(qids_arr, test_qids)

    assert_zero_query_leakage(
        qids_arr[train_mask],
        qids_arr[val_mask],
        qids_arr[test_mask],
    )
    return train_mask, val_mask, test_mask


def _build_query_offsets(
    query_counts: dict[int, int],
    selected_qids: np.ndarray,
) -> tuple[dict[int, int], int]:
    """Compute contiguous destination start offsets for sorted selected query_ids."""
    cursors: dict[int, int] = {}
    offset = 0
    for qid in selected_qids.tolist():
        cursors[qid] = offset
        offset += query_counts[qid]
    return cursors, offset


def _extract_feature_matrix_float32(
    features_arr: pa.Array,
    expected_rows: int,
    n_features: int = MSLR_NUM_FEATURES,
) -> np.ndarray:
    """Flatten a batch of Arrow ``list<list<float>>`` rows into ``float32[N, F]``."""
    if isinstance(features_arr, pa.ChunkedArray):
        features_arr = features_arr.combine_chunks()
    if features_arr.null_count:
        raise ValueError("Encountered null query entries in Parquet 'features' column.")

    if pa.types.is_fixed_size_list(features_arr.type):
        inner = features_arr.flatten()
    elif pa.types.is_list(features_arr.type) or pa.types.is_large_list(features_arr.type):
        inner = features_arr.flatten()
    else:
        raise TypeError(f"Unsupported Parquet 'features' column type: {features_arr.type}")

    if len(inner) != expected_rows:
        raise ValueError(
            f"Feature doc count ({len(inner)}) does not match label doc count ({expected_rows})."
        )
    if inner.null_count:
        raise ValueError("Encountered null document entries in Parquet 'features' column.")

    if pa.types.is_fixed_size_list(inner.type):
        if inner.type.list_size != n_features:
            raise ValueError(
                f"Expected feature width {n_features}, got fixed_size_list({inner.type.list_size})."
            )
        flat_vals = inner.flatten()
    elif pa.types.is_list(inner.type) or pa.types.is_large_list(inner.type):
        lengths = pc.list_value_length(inner)
        if expected_rows > 0:
            min_len = pc.min(lengths).as_py()
            max_len = pc.max(lengths).as_py()
            if min_len != n_features or max_len != n_features:
                raise ValueError(
                    f"Expected all feature vectors to have width {n_features}, "
                    f"got min={min_len}, max={max_len}."
                )
        flat_vals = inner.flatten()
    else:
        raise TypeError(f"Unsupported inner Parquet 'features' element type: {inner.type}")

    if flat_vals.null_count:
        raise ValueError("Encountered null feature values in Parquet 'features' column.")
    if len(flat_vals) != expected_rows * n_features:
        raise ValueError(
            f"Flattened feature length {len(flat_vals)} != {expected_rows} * {n_features}."
        )

    flat_f32 = pc.cast(flat_vals, pa.float32()).to_numpy(zero_copy_only=False)
    return flat_f32.reshape(expected_rows, n_features)


def _load_mslr_parquet(
    parquet_path: Path,
    max_queries: int | None = None,
    seed: int = 42,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load nested HF MSLR-WEB10K Parquet into contiguous sorted NumPy arrays."""
    pf = pq.ParquetFile(parquet_path)
    schema_names = set(pf.schema_arrow.names)
    required = {"query", "labels", "features"}
    missing = required - schema_names
    if missing:
        raise ValueError(
            f"Parquet file {parquet_path} missing required columns: {sorted(missing)}."
        )
    has_n_col = "n" in schema_names

    # Pass 1: read only query IDs and per-query doc counts (minimal RAM).
    meta_cols = ["query", "n"] if has_n_col else ["query", "labels"]
    query_counts: dict[int, int] = defaultdict(int)
    for batch in pf.iter_batches(batch_size=max(batch_size, 512), columns=meta_cols):
        q_col = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if has_n_col:
            n_col = batch.column(1).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        else:
            n_col = pc.list_value_length(batch.column(1)).to_numpy(zero_copy_only=False)
        for qid, count in zip(q_col.tolist(), n_col.tolist()):
            if count < 0:
                raise ValueError(f"Negative document count {count} for query_id={qid}.")
            query_counts[qid] += count

    if not query_counts:
        return (
            np.empty((0, MSLR_NUM_FEATURES), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )

    all_qids = np.fromiter(query_counts.keys(), dtype=np.int64, count=len(query_counts))
    selected_qids = _select_query_ids(all_qids, max_queries=max_queries, seed=seed)
    cursors, total_docs = _build_query_offsets(query_counts, selected_qids)
    selected_set = set(selected_qids.tolist()) if len(selected_qids) < len(all_qids) else None

    X = np.empty((total_docs, MSLR_NUM_FEATURES), dtype=np.float32)
    y = np.empty(total_docs, dtype=np.float64)
    qids = np.empty(total_docs, dtype=np.int64)

    # Pass 2: stream small batches straight into final sorted positions.
    for batch in pf.iter_batches(batch_size=batch_size, columns=["query", "labels", "features"]):
        q_arr = batch.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if selected_set is not None:
            keep_positions = [i for i, q in enumerate(q_arr.tolist()) if q in selected_set]
            if not keep_positions:
                continue
            if len(keep_positions) < len(q_arr):
                take_idx = pa.array(keep_positions, type=pa.int64())
                batch = batch.take(take_idx)
                q_arr = q_arr[keep_positions]

        labels_col = batch.column(1)
        features_col = batch.column(2)
        if isinstance(labels_col, pa.ChunkedArray):
            labels_col = labels_col.combine_chunks()
        if labels_col.null_count:
            raise ValueError("Encountered null query entries in Parquet 'labels' column.")

        lengths = pc.list_value_length(labels_col).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        flat_labels_arr = labels_col.flatten()
        if flat_labels_arr.null_count:
            raise ValueError("Encountered null label values in Parquet 'labels' column.")
        batch_y = pc.cast(flat_labels_arr, pa.float64()).to_numpy(zero_copy_only=False)
        batch_docs = int(batch_y.shape[0])
        batch_X = _extract_feature_matrix_float32(features_col, expected_rows=batch_docs)

        src = 0
        for qid, count in zip(q_arr.tolist(), lengths.tolist()):
            if count == 0:
                continue
            dst = cursors[qid]
            end_dst = dst + count
            X[dst:end_dst] = batch_X[src : src + count]
            y[dst:end_dst] = batch_y[src : src + count]
            qids[dst:end_dst] = qid
            cursors[qid] = end_dst
            src += count

    return X, y, qids


def _parse_svmlight_line(line: str) -> tuple[float, int, list[tuple[int, float]]] | None:
    """Parse one non-comment MSLR SVMLight row into (label, qid, [(feat_idx, value), ...])."""
    cleaned = line.split("#", 1)[0].strip()
    if not cleaned:
        return None
    parts = cleaned.split()
    if len(parts) < 2:
        raise ValueError(f"Malformed SVMLight line: {line!r}")
    label = float(parts[0])
    qid_token = parts[1]
    if not qid_token.startswith("qid:"):
        raise ValueError(f"Expected 'qid:' token as field 2, got {qid_token!r}")
    qid = int(qid_token[4:])
    pairs: list[tuple[int, float]] = []
    for token in parts[2:]:
        idx_str, val_str = token.split(":", 1)
        feat_idx = int(idx_str) - 1
        if feat_idx < 0 or feat_idx >= MSLR_NUM_FEATURES:
            raise ValueError(
                f"SVMLight feature index {feat_idx + 1} out of range [1, {MSLR_NUM_FEATURES}]."
            )
        pairs.append((feat_idx, float(val_str)))
    return label, qid, pairs


def _load_mslr_svmlight(
    txt_path: Path,
    max_queries: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load native MSLR-WEB10K SVMLight ``.txt`` file into contiguous sorted arrays."""
    query_counts: dict[int, int] = defaultdict(int)
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            cleaned = line.split("#", 1)[0].strip()
            if not cleaned:
                continue
            parts = cleaned.split(maxsplit=2)
            if len(parts) < 2 or not parts[1].startswith("qid:"):
                raise ValueError(f"Malformed SVMLight header in {txt_path}: {line!r}")
            qid = int(parts[1][4:])
            query_counts[qid] += 1

    if not query_counts:
        return (
            np.empty((0, MSLR_NUM_FEATURES), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
        )

    all_qids = np.fromiter(query_counts.keys(), dtype=np.int64, count=len(query_counts))
    selected_qids = _select_query_ids(all_qids, max_queries=max_queries, seed=seed)
    cursors, total_docs = _build_query_offsets(query_counts, selected_qids)
    selected_set = set(selected_qids.tolist()) if len(selected_qids) < len(all_qids) else None

    X = np.zeros((total_docs, MSLR_NUM_FEATURES), dtype=np.float32)
    y = np.empty(total_docs, dtype=np.float64)
    qids = np.empty(total_docs, dtype=np.int64)

    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parsed = _parse_svmlight_line(line)
            if parsed is None:
                continue
            label, qid, pairs = parsed
            if selected_set is not None and qid not in selected_set:
                continue
            dst = cursors[qid]
            y[dst] = label
            qids[dst] = qid
            for feat_idx, value in pairs:
                X[dst, feat_idx] = value
            cursors[qid] = dst + 1

    return X, y, qids


def load_mslr_split(
    split: str,
    mslr_dir: str | Path = "data/raw/mslr",
    processed_dir: str | Path = "data/processed",
    max_queries: int | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one MSLR-WEB10K split as contiguous ``query_id``-sorted arrays.

    Prefers native SVMLight ``.txt`` if present in ``mslr_dir``, otherwise
    streams the Hugging Face nested ``.parquet`` file via PyArrow batches.
    ``processed_dir`` is accepted for API compatibility (direct streaming reads
    avoid duplicating ~400+ MiB of flattened cache files on disk).

    Args:
        split: One of ``"train"``, ``"val"``, ``"validation"``, ``"vali"``, ``"test"``.
        mslr_dir: Directory containing raw MSLR-WEB10K split files.
        processed_dir: Optional processed-cache directory (currently unused because
            direct PyArrow batch streaming is fast and memory-bounded).
        max_queries: If provided, deterministically sample this many unique
            ``query_id``s using ``np.random.default_rng(seed)``.
        seed: Random seed used when subsampling ``max_queries``.

    Returns:
        Tuple ``(X, y, qids)`` with shapes ``(N, 136)`` ``float32``, ``(N,)``
        ``float64``, and ``(N,)`` ``int64``, sorted contiguously by ``qids``.
    """
    _ = processed_dir  # Retained in public signature for cache/pipeline compatibility.
    split_key = _normalize_split_name(split)
    k_queries = _validate_max_queries(max_queries)
    data_path = _resolve_split_file(split_key, mslr_dir)

    if data_path.suffix.lower() == ".txt":
        return _load_mslr_svmlight(data_path, max_queries=k_queries, seed=seed)
    return _load_mslr_parquet(data_path, max_queries=k_queries, seed=seed)


def load_mslr_all_splits(
    mslr_dir: str | Path = "data/raw/mslr",
    processed_dir: str | Path = "data/processed",
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load train, validation, and test MSLR-WEB10K splits and verify zero leakage.

    Returns:
        Dict with keys ``"train"``, ``"val"``, and ``"test"``, each mapping to
        ``(X, y, qids)``.
    """
    set_global_seed(seed)
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split_key in ("train", "val", "test"):
        splits[split_key] = load_mslr_split(
            split_key,
            mslr_dir=mslr_dir,
            processed_dir=processed_dir,
            max_queries=None,
            seed=seed,
        )
    assert_zero_query_leakage(
        splits["train"][2],
        splits["val"][2],
        splits["test"][2],
    )
    return splits


def get_mslr_stats(
    X: np.ndarray,
    y: np.ndarray,
    qids: np.ndarray,
) -> dict[str, Any]:
    """Compute structural, relevance-label, and numeric-health stats for a split."""
    X_arr = np.asarray(X)
    y_arr = np.asarray(y, dtype=np.float64)
    q_arr = np.asarray(qids, dtype=np.int64)

    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}.")
    if y_arr.ndim != 1 or q_arr.ndim != 1:
        raise ValueError(f"y and qids must be 1D, got shapes {y_arr.shape} and {q_arr.shape}.")
    if not (X_arr.shape[0] == y_arr.shape[0] == q_arr.shape[0]):
        raise ValueError(
            f"Row count mismatch: X={X_arr.shape[0]}, y={y_arr.shape[0]}, qids={q_arr.shape[0]}."
        )

    n_docs, n_features = int(X_arr.shape[0]), int(X_arr.shape[1])
    nan_count = int(np.isnan(X_arr).sum() + np.isnan(y_arr).sum())
    inf_count = int(np.isinf(X_arr).sum() + np.isinf(y_arr).sum())

    if n_docs == 0:
        return {
            "n_docs": 0,
            "n_queries": 0,
            "n_features": n_features,
            "zero_relevant_queries": 0,
            "label_distribution": {},
            "docs_per_query_min": 0,
            "docs_per_query_median": 0.0,
            "docs_per_query_max": 0,
            "nan_count": nan_count,
            "inf_count": inf_count,
        }

    order_idx, unique_qids, group_sizes = compute_group_slices(q_arr)
    y_sorted = y_arr[order_idx]
    starts = np.empty(group_sizes.size, dtype=np.int64)
    starts[0] = 0
    if group_sizes.size > 1:
        starts[1:] = np.cumsum(group_sizes[:-1])
    max_label_per_query = np.maximum.reduceat(y_sorted, starts)
    zero_relevant_queries = int(np.sum(max_label_per_query <= 0.0))

    label_vals, label_counts = np.unique(y_arr, return_counts=True)
    label_distribution: dict[str, int] = {}
    for val, cnt in zip(label_vals.tolist(), label_counts.tolist()):
        key = str(int(val)) if float(val).is_integer() else str(val)
        label_distribution[key] = int(cnt)

    return {
        "n_docs": n_docs,
        "n_queries": int(unique_qids.size),
        "n_features": n_features,
        "zero_relevant_queries": zero_relevant_queries,
        "label_distribution": label_distribution,
        "docs_per_query_min": int(np.min(group_sizes)),
        "docs_per_query_median": float(np.median(group_sizes)),
        "docs_per_query_max": int(np.max(group_sizes)),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }
