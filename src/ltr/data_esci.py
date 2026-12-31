"""Amazon ESCI dataset downloader, schema auditor, and memory-safe sampler.

Downloads the official Amazon Shopping Queries Dataset (ESCI) Parquet files
using chunked streaming with atomic ``.part`` renames, retry logic, and exact
``Content-Length`` verification, then constructs a query-disjoint US sample
using Polars lazy scanning under a strict 6.0 GiB RSS memory budget.
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests

from ltr.utils import PeakMemoryTracker, resolve_project_path

logger = logging.getLogger(__name__)

ESCI_BASE_URL = (
    "https://media.githubusercontent.com/media/amazon-science/esci-data/main/"
    "shopping_queries_dataset/"
)
ESCI_EXAMPLES_FILENAME = "shopping_queries_dataset_examples.parquet"
ESCI_PRODUCTS_FILENAME = "shopping_queries_dataset_products.parquet"

ESCI_LABEL_MAP: dict[str, int] = {"E": 3, "S": 2, "C": 1, "I": 0}
VALID_ESCI_LABELS: list[str] = list(ESCI_LABEL_MAP.keys())
MISSING_BRAND_TOKEN = "__MISSING_BRAND__"

EXAMPLES_COLUMNS: tuple[str, ...] = (
    "example_id",
    "query",
    "query_id",
    "product_id",
    "product_locale",
    "esci_label",
    "small_version",
    "large_version",
    "split",
)

PRODUCT_COLUMNS: tuple[str, ...] = (
    "product_id",
    "product_locale",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "product_color",
)

TEXT_COLUMNS: tuple[str, ...] = (
    "query",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_color",
)

CHUNK_SIZE_BYTES = 4 * 1024 * 1024  # 4 MiB
MAX_RAM_CAP_GB = 6.0


def _parse_content_length(headers: Any) -> int | None:
    """Parse Content-Length header strictly as a non-negative integer."""
    raw = headers.get("Content-Length")
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _fetch_remote_content_length(
    session: requests.Session,
    url: str,
    timeout: int = 60,
    max_retries: int = 3,
    backoff_s: float = 2.0,
) -> int | None:
    """Fetch remote Content-Length via HTTP HEAD with bounded retries."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.head(url, allow_redirects=True, timeout=timeout)
            resp.raise_for_status()
            return _parse_content_length(resp.headers)
        except requests.RequestException as exc:
            last_err = exc
            if attempt < max_retries:
                sleep_s = backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "HEAD failed for %s (attempt %d/%d): %s; retrying in %.1fs",
                    url,
                    attempt,
                    max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)
    logger.warning("Could not determine remote Content-Length via HEAD for %s: %s", url, last_err)
    return None


def _stream_download_file(
    session: requests.Session,
    url: str,
    dest_path: Path,
    timeout: int = 60,
    chunk_size: int = CHUNK_SIZE_BYTES,
    max_retries: int = 4,
    backoff_s: float = 2.0,
) -> Path:
    """Stream-download ``url`` to ``dest_path`` with atomic ``.part`` rename and size check."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")

    remote_size = _fetch_remote_content_length(
        session=session,
        url=url,
        timeout=timeout,
        max_retries=3,
        backoff_s=backoff_s,
    )

    if dest_path.exists() and remote_size is not None and dest_path.stat().st_size == remote_size:
        logger.info(
            "Skipping %s (already present with exact size %d bytes)",
            dest_path.name,
            remote_size,
        )
        return dest_path

    if dest_path.exists() and remote_size is None:
        raise RuntimeError(
            f"Local file {dest_path} exists ({dest_path.stat().st_size} bytes) "
            f"but remote Content-Length could not be verified for {url}."
        )

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        if part_path.exists():
            part_path.unlink()
        bytes_written = 0
        t0 = time.perf_counter()
        try:
            with session.get(url, stream=True, timeout=timeout, allow_redirects=True) as resp:
                resp.raise_for_status()
                expected_size = _parse_content_length(resp.headers)
                if expected_size is None:
                    expected_size = remote_size
                if expected_size is None:
                    raise RuntimeError(f"Missing Content-Length header for {url}")
                if remote_size is not None and expected_size != remote_size:
                    raise RuntimeError(
                        f"Content-Length mismatch for {url}: HEAD={remote_size}, GET={expected_size}"
                    )

                next_log_bytes = 128 * 1024 * 1024  # Log every 128 MiB
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        bytes_written += len(chunk)
                        if bytes_written >= next_log_bytes:
                            elapsed = max(time.perf_counter() - t0, 1e-6)
                            mb_s = (bytes_written / (1024 ** 2)) / elapsed
                            pct = 100.0 * bytes_written / max(expected_size, 1)
                            logger.info(
                                "Downloading %s: %.1f%% (%.1f / %.1f MiB, %.1f MiB/s)",
                                dest_path.name,
                                pct,
                                bytes_written / (1024 ** 2),
                                expected_size / (1024 ** 2),
                                mb_s,
                            )
                            next_log_bytes += 128 * 1024 * 1024

            if bytes_written != expected_size:
                raise IOError(
                    f"Incomplete download for {dest_path.name}: "
                    f"wrote {bytes_written} bytes, expected {expected_size} bytes"
                )

            part_path.replace(dest_path)
            elapsed = max(time.perf_counter() - t0, 1e-6)
            logger.info(
                "Downloaded %s (%d bytes) in %.1fs (%.1f MiB/s)",
                dest_path.name,
                bytes_written,
                elapsed,
                (bytes_written / (1024 ** 2)) / elapsed,
            )
            return dest_path

        except (requests.RequestException, OSError, RuntimeError) as exc:
            last_err = exc
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
            if attempt < max_retries:
                sleep_s = backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "Download failed for %s (attempt %d/%d, got %d bytes): %s; retrying in %.1fs",
                    dest_path.name,
                    attempt,
                    max_retries,
                    bytes_written,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)

    raise RuntimeError(
        f"Failed to download {url} to {dest_path} after {max_retries} attempts: {last_err}"
    )


def download_esci_raw(esci_dir: str | Path = "data/raw/esci") -> tuple[Path, Path]:
    """Download both official Amazon ESCI Parquet files into ``esci_dir``.

    Skips files already present with an exact matching remote ``Content-Length``.

    Returns:
        Tuple ``(examples_path, products_path)``.
    """
    target_dir = resolve_project_path(esci_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    examples_path = target_dir / ESCI_EXAMPLES_FILENAME
    products_path = target_dir / ESCI_PRODUCTS_FILENAME

    with requests.Session() as session:
        session.headers.update({"User-Agent": "ltr-slate-diversity-esci-loader/1.0"})
        _stream_download_file(
            session=session,
            url=ESCI_BASE_URL + ESCI_EXAMPLES_FILENAME,
            dest_path=examples_path,
        )
        _stream_download_file(
            session=session,
            url=ESCI_BASE_URL + ESCI_PRODUCTS_FILENAME,
            dest_path=products_path,
        )

    return examples_path, products_path


def normalize_brand_expr(col: str = "product_brand") -> pl.Expr:
    """Trim whitespace and replace null/empty/whitespace-only brands with MISSING_BRAND_TOKEN.

    Preserves non-empty literal brand strings verbatim after trimming.
    """
    trimmed = pl.col(col).cast(pl.String).str.strip_chars()
    return (
        pl.when(trimmed.is_null() | (trimmed == ""))
        .then(pl.lit(MISSING_BRAND_TOKEN))
        .otherwise(trimmed)
        .alias(col)
    )


def _select_from_split(
    split_df: pl.DataFrame,
    target_count: int,
    min_candidates: int,
    rng: np.random.Generator,
) -> tuple[list[Any], list[Any]]:
    """Select up to ``target_count`` query IDs deterministically from a single official split.

    Prioritizes queries with ``n_candidates >= min_candidates`` via seeded random
    shuffle on sorted query IDs; fills any shortfall from remaining queries sorted
    descending by ``n_candidates`` (tie-broken by ``query_id`` ascending).

    Returns:
        Tuple ``(selected_query_ids, leftover_query_ids)``.
    """
    if target_count <= 0 or split_df.height == 0:
        return [], split_df.sort("query_id")["query_id"].to_list()

    eligible = split_df.filter(pl.col("n_candidates") >= min_candidates).sort("query_id")
    ineligible = split_df.filter(pl.col("n_candidates") < min_candidates).sort(
        ["n_candidates", "query_id"], descending=[True, False]
    )

    eligible_ids = eligible["query_id"].to_list()
    if eligible_ids:
        perm = rng.permutation(len(eligible_ids))
        shuffled_eligible = [eligible_ids[int(i)] for i in perm]
    else:
        shuffled_eligible = []

    ineligible_ids = ineligible["query_id"].to_list()
    ordered_pool = shuffled_eligible + ineligible_ids

    selected = ordered_pool[:target_count]
    leftover = ordered_pool[target_count:]
    return selected, leftover


def _assert_disjoint_splits(df: pl.DataFrame) -> dict[str, int]:
    """Assert zero ``query_id`` overlap across train, val, and test splits."""
    train_qids = set(df.filter(pl.col("split") == "train")["query_id"].unique().to_list())
    val_qids = set(df.filter(pl.col("split") == "val")["query_id"].unique().to_list())
    test_qids = set(df.filter(pl.col("split") == "test")["query_id"].unique().to_list())

    overlaps = {
        "train_val": len(train_qids & val_qids),
        "train_test": len(train_qids & test_qids),
        "val_test": len(val_qids & test_qids),
    }
    if any(count > 0 for count in overlaps.values()):
        raise AssertionError(f"Detected query_id overlap across splits: {overlaps}")
    return overlaps


def _processed_sample_path(processed_dir: str | Path, locale: str = "us") -> Path:
    return resolve_project_path(processed_dir) / f"esci_{locale}_sample.parquet"


def build_esci_sample(
    esci_dir: str | Path = "data/raw/esci",
    processed_dir: str | Path = "data/processed",
    locale: str = "us",
    max_queries: int = 15000,
    min_candidates: int = 15,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Build and cache a query-disjoint Amazon ESCI sample Parquet file.

    Processes the raw ``~1.11 GB`` products Parquet strictly via Polars lazy scan,
    column projection, locale filtering, and a semi-join against the sampled
    examples' unique ``(product_id, product_locale)`` keys before collecting.

    Args:
        esci_dir: Directory containing (or receiving) raw ESCI Parquet files.
        processed_dir: Directory where ``esci_{locale}_sample.parquet`` is written.
        locale: ESCI locale filter (default ``"us"``).
        max_queries: Maximum unique queries to sample across train/val/test.
        min_candidates: Preferred minimum candidate count per query.
        seed: Random seed for deterministic query selection and val split carving.
        force: If ``True``, rebuild even if the cached sample already exists.

    Returns:
        Path to the saved sample Parquet file.
    """
    if max_queries <= 0:
        raise ValueError(f"max_queries must be positive, got {max_queries}")

    out_path = _processed_sample_path(processed_dir, locale=locale)
    if out_path.exists() and not force:
        logger.info("Using cached ESCI sample at %s", out_path)
        return out_path

    raw_dir = resolve_project_path(esci_dir)
    examples_path = raw_dir / ESCI_EXAMPLES_FILENAME
    products_path = raw_dir / ESCI_PRODUCTS_FILENAME
    if not examples_path.exists() or not products_path.exists():
        examples_path, products_path = download_esci_raw(raw_dir)

    with PeakMemoryTracker(max_ram_gb=MAX_RAM_CAP_GB, enforce_cap=True) as tracker:
        # 1. Inspect schemas without reading row data.
        ex_schema = pl.scan_parquet(examples_path).collect_schema()
        prod_schema = pl.scan_parquet(products_path).collect_schema()
        missing_ex = [
            c for c in ("query_id", "query", "product_id", "product_locale", "esci_label", "split")
            if c not in ex_schema
        ]
        if missing_ex:
            raise ValueError(f"Missing required columns in examples Parquet: {missing_ex}")
        missing_prod = [c for c in PRODUCT_COLUMNS if c not in prod_schema]
        if missing_prod:
            raise ValueError(f"Missing required columns in products Parquet: {missing_prod}")

        selected_ex_cols = [c for c in EXAMPLES_COLUMNS if c in ex_schema]

        # 2. Lazy-scan examples to summarize candidate counts and official splits.
        base_examples_lf = (
            pl.scan_parquet(examples_path)
            .select(selected_ex_cols)
            .filter(
                (pl.col("product_locale") == locale)
                & pl.col("esci_label").is_in(VALID_ESCI_LABELS)
                & pl.col("query_id").is_not_null()
                & pl.col("product_id").is_not_null()
            )
        )

        q_stats = (
            base_examples_lf.group_by("query_id")
            .agg(
                pl.len().alias("n_candidates"),
                pl.col("split").n_unique().alias("n_splits"),
                pl.col("split").first().alias("official_split"),
            )
            .collect(engine="streaming")
        )

        multi_split_df = q_stats.filter(pl.col("n_splits") > 1)
        if multi_split_df.height > 0:
            bad_qids = sorted(multi_split_df["query_id"].to_list())
            logger.warning(
                "Dropping %d raw query_id(s) spanning multiple official splits to prevent leakage: %s",
                multi_split_df.height,
                bad_qids[:20],
            )
            q_stats = q_stats.filter(pl.col("n_splits") == 1)

        logger.info(
            "Locale '%s' eligible queries=%d | cand min=%d p50=%.1f mean=%.2f max=%d | "
            "queries>=min_candidates(%d)=%d",
            locale,
            q_stats.height,
            int(q_stats["n_candidates"].min()),
            float(q_stats["n_candidates"].median()),
            float(q_stats["n_candidates"].mean()),
            int(q_stats["n_candidates"].max()),
            min_candidates,
            int((q_stats["n_candidates"] >= min_candidates).sum()),
        )

        # 3. Balance official train (~80%) and test (~20%) queries deterministically.
        train_pool = q_stats.filter(pl.col("official_split") == "train")
        test_pool = q_stats.filter(pl.col("official_split") == "test")

        actual_max = min(int(max_queries), train_pool.height + test_pool.height)
        target_test = int(round(actual_max * 0.20))
        target_train = actual_max - target_test

        rng_train = np.random.default_rng(seed)
        rng_test = np.random.default_rng(seed + 17)
        rng_val = np.random.default_rng(seed + 101)

        sel_train_official, left_train = _select_from_split(
            train_pool, target_train, min_candidates, rng_train
        )
        sel_test, left_test = _select_from_split(
            test_pool, target_test, min_candidates, rng_test
        )

        # Top up from the opposite official split only if one pool is exhausted.
        if len(sel_train_official) < target_train and left_test:
            need = target_train - len(sel_train_official)
            extra = left_test[:need]
            sel_test.extend(extra)
        elif len(sel_test) < target_test and left_train:
            need = target_test - len(sel_test)
            extra = left_train[:need]
            sel_train_official.extend(extra)

        # Carve ~15% of official-train queries into val strictly by query_id.
        sel_train_sorted = sorted(sel_train_official)
        n_val = int(round(len(sel_train_sorted) * 0.15)) if len(sel_train_sorted) >= 2 else 0
        if len(sel_train_sorted) >= 2 and n_val == 0:
            n_val = 1
        val_indices = (
            set(int(i) for i in rng_val.choice(len(sel_train_sorted), size=n_val, replace=False))
            if n_val > 0
            else set()
        )
        val_qids = [qid for idx, qid in enumerate(sel_train_sorted) if idx in val_indices]
        train_qids = [qid for idx, qid in enumerate(sel_train_sorted) if idx not in val_indices]
        test_qids = sorted(sel_test)

        qid_dtype = q_stats["query_id"].dtype
        split_map_df = pl.DataFrame(
            {
                "query_id": pl.Series("query_id", train_qids + val_qids + test_qids, dtype=qid_dtype),
                "final_split": (
                    ["train"] * len(train_qids)
                    + ["val"] * len(val_qids)
                    + ["test"] * len(test_qids)
                ),
            }
        )

        del q_stats, train_pool, test_pool
        gc.collect()

        # 4. Collect only the sampled examples rows.
        examples_sample_df = (
            base_examples_lf.join(split_map_df.lazy(), on="query_id", how="inner")
            .rename({"split": "official_split", "final_split": "split"})
            .collect(engine="streaming")
        )
        tracker.sample()

        # 5. Build unique (product_id, product_locale) keys and semi-join products lazily.
        needed_products_df = examples_sample_df.select(["product_id", "product_locale"]).unique()
        logger.info(
            "Sampled examples=%d rows (%d unique products); semi-joining products Parquet...",
            examples_sample_df.height,
            needed_products_df.height,
        )

        products_matched_df = (
            pl.scan_parquet(products_path)
            .select(list(PRODUCT_COLUMNS))
            .filter(pl.col("product_locale") == locale)
            .join(needed_products_df.lazy(), on=["product_id", "product_locale"], how="semi")
            .collect(engine="streaming")
        )
        tracker.sample()

        # Deduplicate product keys defensively so the left join preserves exact example rows.
        n_prod_before = products_matched_df.height
        products_matched_df = products_matched_df.unique(
            subset=["product_id", "product_locale"], keep="first", maintain_order=True
        )
        if products_matched_df.height != n_prod_before:
            logger.warning(
                "Deduplicated %d duplicate (product_id, product_locale) rows from products table",
                n_prod_before - products_matched_df.height,
            )

        del needed_products_df, split_map_df
        gc.collect()

        # 6. Join metadata, map labels, fill nulls, and normalize brand strings.
        n_examples_before = examples_sample_df.height
        joined_df = examples_sample_df.join(
            products_matched_df, on=["product_id", "product_locale"], how="left"
        )
        del examples_sample_df, products_matched_df
        gc.collect()

        if joined_df.height != n_examples_before:
            raise AssertionError(
                f"Row count changed after left join: {n_examples_before} -> {joined_df.height}"
            )

        fill_exprs = [
            pl.col(c).cast(pl.String).fill_null("").alias(c)
            for c in TEXT_COLUMNS
            if c in joined_df.columns
        ]
        cleaned_df = (
            joined_df.with_columns(
                pl.col("esci_label")
                .replace_strict(ESCI_LABEL_MAP, return_dtype=pl.Int8)
                .alias("relevance"),
                normalize_brand_expr("product_brand"),
                *fill_exprs,
            )
            .sort(["split", "query_id", "product_id"])
        )
        del joined_df
        gc.collect()

        _assert_disjoint_splits(cleaned_df)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.name}.tmp")
        cleaned_df.write_parquet(tmp_path, compression="zstd")
        tmp_path.replace(out_path)
        tracker.sample()

        logger.info(
            "Saved %s (%d rows, %.2f MiB) | peak_ram=%.3f GiB",
            out_path,
            cleaned_df.height,
            out_path.stat().st_size / (1024 ** 2),
            tracker.peak_ram_gb,
        )

    assert tracker.peak_ram_gb < MAX_RAM_CAP_GB, (
        f"Peak RSS {tracker.peak_ram_gb:.3f} GiB exceeded cap {MAX_RAM_CAP_GB:.1f} GiB"
    )
    return out_path


def load_esci_sample(processed_dir: str | Path = "data/processed", locale: str = "us") -> pl.DataFrame:
    """Load the cached Amazon ESCI sample Parquet into a Polars DataFrame."""
    path = _processed_sample_path(processed_dir, locale=locale)
    if not path.exists():
        raise FileNotFoundError(
            f"Cached ESCI sample not found at {path}. Run build_esci_sample() first."
        )
    return pl.read_parquet(path)


def get_esci_stats(df: pl.DataFrame) -> dict[str, Any]:
    """Compute schema, split-hygiene, brand-sparsity, and relevance diagnostics for an ESCI DataFrame."""
    total_rows = int(df.height)
    unique_queries = int(df["query_id"].n_unique())
    unique_products = int(df["product_id"].n_unique())

    missing_mask = pl.col("product_brand").is_null() | (
        pl.col("product_brand").cast(pl.String).str.strip_chars().is_in(["", MISSING_BRAND_TOKEN])
    )
    missing_brand_count = int(df.select(missing_mask.sum()).item())
    missing_brand_rate = float(missing_brand_count / total_rows) if total_rows > 0 else 0.0

    non_missing_df = df.filter(~missing_mask)
    unique_brands = int(non_missing_df["product_brand"].n_unique()) if non_missing_df.height > 0 else 0

    # Split counts (queries and docs).
    split_counts: dict[str, dict[str, int]] = {}
    for split_name in ("train", "val", "test"):
        sub = df.filter(pl.col("split") == split_name)
        split_counts[split_name] = {
            "docs": int(sub.height),
            "queries": int(sub["query_id"].n_unique()),
        }

    overlaps = _assert_disjoint_splits(df)

    # Label distribution (esci_label and numeric relevance).
    label_counts_df = df.group_by("esci_label").len()
    raw_label_counts = {str(r["esci_label"]): int(r["len"]) for r in label_counts_df.to_dicts()}
    label_distribution: dict[str, int] = {
        label: raw_label_counts.get(label, 0) for label in VALID_ESCI_LABELS
    }
    label_shares: dict[str, float] = {
        label: (count / total_rows if total_rows > 0 else 0.0)
        for label, count in label_distribution.items()
    }

    # Candidates per query stats and zero-relevant queries (max relevance == 0).
    per_query = df.group_by("query_id").agg(
        pl.len().alias("n_candidates"),
        pl.col("relevance").max().alias("max_rel"),
    )
    if per_query.height > 0:
        cand_stats = {
            "min": int(per_query["n_candidates"].min()),
            "p25": float(per_query["n_candidates"].quantile(0.25)),
            "median": float(per_query["n_candidates"].median()),
            "mean": float(per_query["n_candidates"].mean()),
            "p75": float(per_query["n_candidates"].quantile(0.75)),
            "max": int(per_query["n_candidates"].max()),
        }
        zero_relevant_queries = int((per_query["max_rel"] == 0).sum())
    else:
        cand_stats = {"min": 0, "p25": 0.0, "median": 0.0, "mean": 0.0, "p75": 0.0, "max": 0}
        zero_relevant_queries = 0

    # Cold-start test brand rates (excluding MISSING_BRAND_TOKEN).
    train_brands_df = (
        non_missing_df.filter(pl.col("split") == "train")
        .select("product_brand")
        .unique()
    )
    train_brands = set(train_brands_df["product_brand"].to_list())
    test_non_missing = non_missing_df.filter(pl.col("split") == "test")
    test_unique_brands = set(test_non_missing["product_brand"].unique().to_list())
    cold_start_unique_count = len(test_unique_brands - train_brands)
    cold_start_test_brand_rate = (
        float(cold_start_unique_count / len(test_unique_brands))
        if test_unique_brands
        else 0.0
    )

    test_non_missing_docs = int(test_non_missing.height)
    cold_start_test_doc_count = (
        int(test_non_missing.join(train_brands_df, on="product_brand", how="anti").height)
        if test_non_missing_docs > 0 and train_brands_df.height > 0
        else test_non_missing_docs
    )
    cold_start_test_brand_doc_rate = (
        float(cold_start_test_doc_count / test_non_missing_docs)
        if test_non_missing_docs > 0
        else 0.0
    )

    return {
        "total_rows": total_rows,
        "unique_queries": unique_queries,
        "unique_products": unique_products,
        "unique_brands": unique_brands,
        "missing_brand_count": missing_brand_count,
        "missing_brand_rate": missing_brand_rate,
        "split_counts": split_counts,
        "query_id_overlap": overlaps,
        "label_distribution": label_distribution,
        "label_shares": label_shares,
        "candidates_per_query": cand_stats,
        "zero_relevant_queries": zero_relevant_queries,
        "cold_start_test_unique_brands": len(test_unique_brands),
        "cold_start_test_unseen_unique_brands": cold_start_unique_count,
        "cold_start_test_brand_rate": cold_start_test_brand_rate,
        "cold_start_test_non_missing_docs": test_non_missing_docs,
        "cold_start_test_unseen_brand_docs": cold_start_test_doc_count,
        "cold_start_test_brand_doc_rate": cold_start_test_brand_doc_rate,
    }


def main() -> None:
    """CLI entrypoint to download ESCI data, build the US sample, and print stats."""
    import json

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    examples_path, products_path = download_esci_raw()
    print(f"Raw examples: {examples_path} ({examples_path.stat().st_size} bytes)")
    print(f"Raw products: {products_path} ({products_path.stat().st_size} bytes)")

    with PeakMemoryTracker(max_ram_gb=MAX_RAM_CAP_GB, enforce_cap=True) as tracker:
        sample_path = build_esci_sample()
        df = load_esci_sample()
        stats = get_esci_stats(df)

    print(f"Sample path: {sample_path} ({sample_path.stat().st_size} bytes)")
    print(f"Schema: {dict(df.schema)}")
    print(f"Peak RAM (GiB): {tracker.peak_ram_gb:.4f}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
