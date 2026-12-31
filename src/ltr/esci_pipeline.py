"""Phase 5: Leak-free Two-Stage Amazon ESCI ranking pipeline (BM25 + TF-IDF/SVD + LightGBM).

Stage 1 extracts query-product lexical, BM25Okapi, shared TF-IDF cosine, Bayesian-smoothed
brand statistics, and 64-dim L2-normalized TruncatedSVD product embeddings strictly fit on
``split == "train"``, trains a LightGBM LambdaRank model with validation early stopping,
evaluates test metrics against a BM25-only baseline, and exports top-K candidates aligned
row-for-row with product embeddings for Stage-2 MMR diversity re-ranking.
"""

from __future__ import annotations

import gc
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from rank_bm25 import BM25Okapi
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from ltr.metrics import assert_zero_query_leakage, evaluate_ranking_predictions
from ltr.utils import (
    PeakMemoryTracker,
    load_config,
    resolve_project_path,
    save_phase_report,
    set_global_seed,
)

MISSING_BRAND_TOKEN = "__MISSING_BRAND__"

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_BULLET_CHAR_LIMIT = 200
_DESC_CHAR_LIMIT = 300

FEATURE_NAMES: tuple[str, ...] = (
    "bm25_title",
    "bm25_full",
    "bm25_title_zscore",
    "bm25_full_zscore",
    "bm25_title_rank_pct",
    "bm25_full_rank_pct",
    "token_overlap_title",
    "jaccard_title",
    "query_cov_title",
    "query_cov_full",
    "exact_query_in_title",
    "query_prefix_in_title",
    "query_char_len",
    "title_char_len",
    "desc_char_len",
    "bullets_char_len",
    "query_tok_len",
    "title_tok_len",
    "title_to_query_len_ratio",
    "numeric_tok_match_ratio",
    "tfidf_cos_title",
    "tfidf_cos_full",
    "tfidf_cos_brand",
    "tfidf_cos_title_zscore",
    "has_brand",
    "has_description",
    "has_bullets",
    "has_color",
    "brand_in_query",
    "color_in_query",
    "log1p_brand_count_train",
    "brand_mean_rel_train",
    "is_cold_start_brand",
)

CANDIDATE_EXPORT_BASE_COLS: tuple[str, ...] = (
    "query_id",
    "query",
    "product_id",
    "product_title",
    "product_brand",
    "product_color",
    "esci_label",
    "relevance",
)


def _clean_text(value: Any) -> str:
    """Normalize nullable text values to a stripped string."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def _tokenize(text: str) -> list[str]:
    """Fast lowercased alphanumeric tokenizer."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def _is_missing_brand(raw_brand: str) -> bool:
    """Return True when a stripped brand string represents a missing brand."""
    return not raw_brand or raw_brand == MISSING_BRAND_TOKEN


def _phrase_in_query(phrase_lower: str, query_lower: str, query_tok_set: set[str]) -> float:
    """Check whether a normalized brand/color phrase matches a query cleanly."""
    if not phrase_lower or not query_lower:
        return 0.0
    phrase_toks = _tokenize(phrase_lower)
    if not phrase_toks:
        return 0.0
    if len(phrase_toks) == 1:
        return 1.0 if phrase_toks[0] in query_tok_set else 0.0
    return 1.0 if " ".join(phrase_toks) in query_lower else 0.0


def _extract_str_column(df: pl.DataFrame, col_name: str) -> list[str]:
    """Safely extract a DataFrame column as stripped Python strings."""
    if col_name not in df.columns:
        return [""] * df.height
    return [_clean_text(v) for v in df[col_name].to_list()]


def _compose_full_text(title: str, bullet: str, desc: str) -> str:
    """Compose compact product text: title + bullet[:200] + desc[:300]."""
    b_cut = bullet[:_BULLET_CHAR_LIMIT] if bullet else ""
    d_cut = desc[:_DESC_CHAR_LIMIT] if desc else ""
    parts = [p for p in (title, b_cut, d_cut) if p]
    return " ".join(parts)


def _compute_bm25_group(corpus_tokens: list[list[str]], query_tokens: list[str]) -> np.ndarray:
    """Score one query's candidate documents with BM25Okapi without ZeroDivisionError."""
    n = len(corpus_tokens)
    out = np.zeros(n, dtype=np.float32)
    if n == 0 or not query_tokens:
        return out
    if sum(len(doc) for doc in corpus_tokens) == 0:
        return out
    bm25 = BM25Okapi(corpus_tokens)
    scores = np.asarray(bm25.get_scores(query_tokens), dtype=np.float32)
    return np.where(np.isfinite(scores), scores, np.float32(0.0))


def _within_query_zscore(scores: np.ndarray) -> np.ndarray:
    """Compute finite float32 z-score within a single query group."""
    n = scores.size
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    vals = scores.astype(np.float64, copy=False)
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std <= 1e-12 or not math.isfinite(std):
        return np.zeros(n, dtype=np.float32)
    return ((vals - mean) / std).astype(np.float32)


def _within_query_rank_pct(scores: np.ndarray) -> np.ndarray:
    """Compute tie-averaged within-query percentile rank in (0, 1] (higher score -> higher)."""
    n = scores.size
    if n == 0:
        return np.empty(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)
    ranks = rankdata(scores.astype(np.float64, copy=False), method="average")
    return (ranks / float(n)).astype(np.float32)


def _l2_normalize_rows_inplace(mat: np.ndarray) -> np.ndarray:
    """L2-normalize matrix rows in-place in float32, keeping zero-norm rows at zero."""
    bad_mask = ~np.isfinite(mat)
    if np.any(bad_mask):
        mat[bad_mask] = np.float32(0.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 0.0
    if np.any(nonzero):
        mat[nonzero] /= norms[nonzero]
    if np.any(~nonzero):
        mat[~nonzero] = np.float32(0.0)
    return mat


def _compute_contiguous_group_lengths(qids: SequenceLike) -> np.ndarray:
    """Return run lengths for a DataFrame already sorted contiguously by query_id."""
    arr = np.asarray(qids)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.int32)
    if n == 1:
        return np.ones(1, dtype=np.int32)
    boundaries = np.flatnonzero(arr[1:] != arr[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))
    return (ends - starts).astype(np.int32)


def _group_row_indices(qids: list[Any]) -> dict[Any, np.ndarray]:
    """Map each query_id to its row indices in original DataFrame order."""
    buckets: dict[Any, list[int]] = defaultdict(list)
    for idx, qid in enumerate(qids):
        buckets[qid].append(idx)
    return {qid: np.asarray(idxs, dtype=np.int64) for qid, idxs in buckets.items()}


def _unique_text_index(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Deduplicate strings preserving first appearance and return (unique_texts, inverse_idx)."""
    seen: dict[str, int] = {}
    unique_texts: list[str] = []
    inv = np.empty(len(texts), dtype=np.int32)
    for i, text in enumerate(texts):
        pos = seen.get(text)
        if pos is None:
            pos = len(unique_texts)
            seen[text] = pos
            unique_texts.append(text)
        inv[i] = pos
    return unique_texts, inv


SequenceLike = Any


class ESCIFeatureExtractor:
    """Strictly leak-free feature & SVD-embedding extractor for Amazon ESCI products.

    Fits a single shared ``TfidfVectorizer``, ``TruncatedSVD``, and Bayesian-smoothed
    brand relevance table solely on ``train_df``. Cold-start brands in validation/test
    cleanly fall back to ``count = 0`` and ``brand_mean_rel = global_mean_rel_``.
    """

    def __init__(
        self,
        max_features: int = 25000,
        ngram_range: tuple[int, int] = (1, 2),
        svd_components: int = 64,
        brand_smoothing_m: float = 10.0,
        max_svd_fit_docs: int = 150000,
        embedding_batch_size: int = 20000,
        seed: int = 42,
    ) -> None:
        self.max_features = int(max_features)
        self.ngram_range = tuple(ngram_range)
        self.svd_components = int(svd_components)
        self.brand_smoothing_m = float(brand_smoothing_m)
        self.max_svd_fit_docs = int(max_svd_fit_docs)
        self.embedding_batch_size = int(embedding_batch_size)
        self.seed = int(seed)

        self.feature_names_: list[str] = list(FEATURE_NAMES)
        self.vectorizer_: TfidfVectorizer | None = None
        self.svd_: TruncatedSVD | None = None
        self.effective_svd_components_: int = 0
        self._tfidf_empty: bool = False

        self.global_mean_rel_: float = 0.0
        self.brand_counts_: dict[str, int] = {}
        self.brand_sums_: dict[str, float] = {}
        self.brand_mean_rel_: dict[str, float] = {}
        self._train_q_brand_stats: dict[tuple[Any, str], tuple[int, float]] = {}
        self._is_fitted: bool = False

    def fit(self, train_df: pl.DataFrame) -> ESCIFeatureExtractor:
        """Fit TF-IDF vectorizer, TruncatedSVD, and brand statistics ONLY on ``train_df``."""
        if train_df.height == 0:
            raise ValueError("train_df must be non-empty when fitting ESCIFeatureExtractor")
        if "relevance" not in train_df.columns:
            raise ValueError("train_df must contain a 'relevance' column")

        # 1. Bayesian-smoothed brand stats strictly from train_df.
        rel_arr = np.asarray(train_df["relevance"].to_list(), dtype=np.float64)
        if not np.all(np.isfinite(rel_arr)):
            raise ValueError("train_df['relevance'] contains non-finite values")
        self.global_mean_rel_ = float(np.mean(rel_arr))

        raw_brands = _extract_str_column(train_df, "product_brand")
        qids_tr = train_df["query_id"].to_list() if "query_id" in train_df.columns else [None] * train_df.height
        brand_sums: dict[str, float] = defaultdict(float)
        brand_counts: dict[str, int] = defaultdict(int)
        q_brand_sums: dict[tuple[Any, str], float] = defaultdict(float)
        q_brand_counts: dict[tuple[Any, str], int] = defaultdict(int)
        for qid_v, b_raw, rel in zip(qids_tr, raw_brands, rel_arr):
            if _is_missing_brand(b_raw):
                continue
            key = b_raw.lower()
            r_f = float(rel)
            brand_sums[key] += r_f
            brand_counts[key] += 1
            if qid_v is not None:
                qk = (qid_v, key)
                q_brand_sums[qk] += r_f
                q_brand_counts[qk] += 1

        m = self.brand_smoothing_m
        gmean = self.global_mean_rel_
        self.brand_counts_ = dict(brand_counts)
        self.brand_sums_ = dict(brand_sums)
        self.brand_mean_rel_ = {
            key: float((brand_sums[key] + m * gmean) / (cnt + m))
            for key, cnt in brand_counts.items()
        }
        self._train_q_brand_stats = {
            qk: (q_brand_counts[qk], q_brand_sums[qk]) for qk in q_brand_counts
        }

        # 2. Unique train product full texts + unique train queries for shared TF-IDF.
        titles = _extract_str_column(train_df, "product_title")
        bullets = _extract_str_column(train_df, "product_bullet_point")
        descs = _extract_str_column(train_df, "product_description")
        queries = _extract_str_column(train_df, "query")
        has_pid = "product_id" in train_df.columns
        pids = train_df["product_id"].to_list() if has_pid else [None] * train_df.height

        seen_products: set[Any] = set()
        unique_product_texts: list[str] = []
        for pid, title, bullet, desc in zip(pids, titles, bullets, descs):
            full_text = _compose_full_text(title, bullet, desc)
            dedup_key = pid if (has_pid and pid is not None) else full_text
            if dedup_key in seen_products:
                continue
            seen_products.add(dedup_key)
            if full_text:
                unique_product_texts.append(full_text)

        unique_queries = list({q for q in queries if q})

        # Also include non-missing train brand strings so brand cosines have vocab coverage.
        unique_brands = list(self.brand_counts_.keys())

        fit_corpus = unique_product_texts + unique_queries + unique_brands
        # Drop empty / punctuation-only entries check via sklearn fit fallback.
        if not fit_corpus:
            self._tfidf_empty = True
            self.vectorizer_ = None
            self.svd_ = None
            self.effective_svd_components_ = 0
            self._is_fitted = True
            return self

        vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            dtype=np.float32,
        )
        try:
            vectorizer.fit(fit_corpus)
        except ValueError:
            # Occurs when all documents are empty or contain only punctuation/stop tokens.
            self._tfidf_empty = True
            self.vectorizer_ = None
            self.svd_ = None
            self.effective_svd_components_ = 0
            self._is_fitted = True
            return self

        self._tfidf_empty = False
        self.vectorizer_ = vectorizer

        # 3. Fit TruncatedSVD on unique train product TF-IDF vectors (subsampled if huge).
        if not unique_product_texts:
            self.svd_ = None
            self.effective_svd_components_ = 0
            self._is_fitted = True
            return self

        svd_texts = unique_product_texts
        if len(svd_texts) > self.max_svd_fit_docs:
            rng = np.random.default_rng(self.seed)
            idx = np.sort(rng.choice(len(svd_texts), size=self.max_svd_fit_docs, replace=False))
            svd_texts = [svd_texts[int(i)] for i in idx]

        prod_mat = vectorizer.transform(svd_texts)
        n_docs, n_feats = prod_mat.shape
        eff_k = min(self.svd_components, n_docs - 1, n_feats - 1)
        if eff_k >= 1:
            svd = TruncatedSVD(n_components=eff_k, random_state=self.seed)
            svd.fit(prod_mat)
            self.svd_ = svd
            self.effective_svd_components_ = int(eff_k)
        else:
            self.svd_ = None
            self.effective_svd_components_ = 0

        del prod_mat, fit_corpus, unique_product_texts, svd_texts
        self._is_fitted = True
        return self

    def transform(self, df: pl.DataFrame, is_train: bool = False) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Transform a split DataFrame preserving exact row order.

        When ``is_train=True``, applies query-grouped Leave-One-Query-Out encoding
        for ``brand_mean_rel_train``, ``log1p_brand_count_train``, and
        ``is_cold_start_brand`` so a query's own labels never leak into its features.
        Returns ``(X: float32[N, F], feature_names, product_embeddings: float32[N, svd_components])``.
        """
        if not self._is_fitted:
            raise RuntimeError("ESCIFeatureExtractor must be fit() on train_df before transform()")

        n = df.height
        n_feat = len(self.feature_names_)
        if n == 0:
            return (
                np.empty((0, n_feat), dtype=np.float32),
                list(self.feature_names_),
                np.empty((0, self.svd_components), dtype=np.float32),
            )

        qids = df["query_id"].to_list()
        queries = _extract_str_column(df, "query")
        titles = _extract_str_column(df, "product_title")
        bullets = _extract_str_column(df, "product_bullet_point")
        descs = _extract_str_column(df, "product_description")
        brands = _extract_str_column(df, "product_brand")
        colors = _extract_str_column(df, "product_color")

        full_texts = [_compose_full_text(t, b, d) for t, b, d in zip(titles, bullets, descs)]

        X = np.zeros((n, n_feat), dtype=np.float32)
        col = {name: i for i, name in enumerate(self.feature_names_)}

        # Tokenize once per row for both BM25 and lexical overlap features.
        q_tokens_list: list[list[str]] = [_tokenize(q) for q in queries]
        t_tokens_list: list[list[str]] = [_tokenize(t) for t in titles]
        f_tokens_list: list[list[str]] = [_tokenize(f) for f in full_texts]

        # Row-wise lexical + metadata + leak-free brand features.
        brand_counts = self.brand_counts_
        brand_mean_rel = self.brand_mean_rel_
        gmean = self.global_mean_rel_

        c_tok_ov = col["token_overlap_title"]
        c_jacc = col["jaccard_title"]
        c_qcov_t = col["query_cov_title"]
        c_qcov_f = col["query_cov_full"]
        c_exact = col["exact_query_in_title"]
        c_pref = col["query_prefix_in_title"]
        c_q_clen = col["query_char_len"]
        c_t_clen = col["title_char_len"]
        c_d_clen = col["desc_char_len"]
        c_b_clen = col["bullets_char_len"]
        c_q_tlen = col["query_tok_len"]
        c_t_tlen = col["title_tok_len"]
        c_ratio = col["title_to_query_len_ratio"]
        c_num = col["numeric_tok_match_ratio"]
        c_has_brand = col["has_brand"]
        c_has_desc = col["has_description"]
        c_has_bul = col["has_bullets"]
        c_has_col = col["has_color"]
        c_b_in_q = col["brand_in_query"]
        c_c_in_q = col["color_in_query"]
        c_log_bc = col["log1p_brand_count_train"]
        c_b_mrel = col["brand_mean_rel_train"]
        c_b_cold = col["is_cold_start_brand"]

        brand_texts_for_tfidf: list[str] = [""] * n

        for i in range(n):
            q_raw = queries[i]
            t_raw = titles[i]
            b_raw = bullets[i]
            d_raw = descs[i]
            br_raw = brands[i]
            cl_raw = colors[i]

            q_toks = q_tokens_list[i]
            t_toks = t_tokens_list[i]
            f_toks = f_tokens_list[i]

            q_set = set(q_toks)
            t_set = set(t_toks)
            f_set = set(f_toks)

            inter_qt = len(q_set & t_set)
            union_qt = len(q_set | t_set)
            q_set_len = len(q_set)

            X[i, c_tok_ov] = float(inter_qt)
            X[i, c_jacc] = float(inter_qt / union_qt) if union_qt > 0 else 0.0
            X[i, c_qcov_t] = float(inter_qt / q_set_len) if q_set_len > 0 else 0.0
            X[i, c_qcov_f] = float(len(q_set & f_set) / q_set_len) if q_set_len > 0 else 0.0

            q_lower = " ".join(q_toks)
            t_lower = " ".join(t_toks)
            if q_lower and t_lower:
                X[i, c_exact] = 1.0 if q_lower in t_lower else 0.0
                X[i, c_pref] = 1.0 if t_lower.startswith(q_lower) else 0.0

            X[i, c_q_clen] = float(len(q_raw))
            X[i, c_t_clen] = float(len(t_raw))
            X[i, c_d_clen] = float(len(d_raw))
            X[i, c_b_clen] = float(len(b_raw))

            q_len = len(q_toks)
            t_len = len(t_toks)
            X[i, c_q_tlen] = float(q_len)
            X[i, c_t_tlen] = float(t_len)
            X[i, c_ratio] = float(t_len / max(q_len, 1))

            q_num_toks = [tok for tok in q_set if any(ch.isdigit() for ch in tok)]
            if q_num_toks:
                matched_num = sum(1 for tok in q_num_toks if tok in t_set)
                X[i, c_num] = float(matched_num / len(q_num_toks))

            has_desc = 1.0 if d_raw else 0.0
            has_bul = 1.0 if b_raw else 0.0
            has_col = 1.0 if cl_raw else 0.0
            X[i, c_has_desc] = has_desc
            X[i, c_has_bul] = has_bul
            X[i, c_has_col] = has_col

            if has_col:
                X[i, c_c_in_q] = _phrase_in_query(cl_raw.lower(), q_lower, q_set)

            if _is_missing_brand(br_raw):
                X[i, c_has_brand] = 0.0
                X[i, c_log_bc] = 0.0
                X[i, c_b_mrel] = gmean
                X[i, c_b_cold] = 0.0
            else:
                br_key = br_raw.lower()
                brand_texts_for_tfidf[i] = br_key
                X[i, c_has_brand] = 1.0
                X[i, c_b_in_q] = _phrase_in_query(br_key, q_lower, q_set)
                cnt = brand_counts.get(br_key)
                if cnt is None:
                    X[i, c_log_bc] = 0.0
                    X[i, c_b_mrel] = gmean
                    X[i, c_b_cold] = 1.0
                elif is_train:
                    # Leave-One-Query-Out target encoding prevents brand memorization on train
                    q_cnt, q_sum = self._train_q_brand_stats.get((qids[i], br_key), (0, 0.0))
                    loo_cnt = max(0, cnt - q_cnt)
                    if loo_cnt == 0:
                        X[i, c_log_bc] = 0.0
                        X[i, c_b_mrel] = gmean
                        X[i, c_b_cold] = 1.0
                    else:
                        loo_sum = self.brand_sums_[br_key] - q_sum
                        X[i, c_log_bc] = float(math.log1p(loo_cnt))
                        X[i, c_b_mrel] = float(
                            (loo_sum + self.brand_smoothing_m * gmean)
                            / (loo_cnt + self.brand_smoothing_m)
                        )
                        X[i, c_b_cold] = 0.0
                else:
                    X[i, c_log_bc] = float(math.log1p(cnt))
                    X[i, c_b_mrel] = brand_mean_rel[br_key]
                    X[i, c_b_cold] = 0.0

        # Batched TF-IDF cosines + TruncatedSVD product embeddings (reusing full_mat per chunk).
        embeddings = np.zeros((n, self.svd_components), dtype=np.float32)
        c_tf_title = col["tfidf_cos_title"]
        c_tf_full = col["tfidf_cos_full"]
        c_tf_brand = col["tfidf_cos_brand"]

        if not self._tfidf_empty and self.vectorizer_ is not None:
            vec = self.vectorizer_
            unique_q, q_inv = _unique_text_index(queries)
            q_unique_mat = vec.transform(unique_q)

            unique_br, br_inv = _unique_text_index(brand_texts_for_tfidf)
            br_unique_mat = vec.transform(unique_br)

            batch_size = max(1, self.embedding_batch_size)
            svd = self.svd_
            eff_k = self.effective_svd_components_

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                q_chunk = q_unique_mat[q_inv[start:end]]
                br_chunk = br_unique_mat[br_inv[start:end]]
                title_chunk = vec.transform(titles[start:end])
                full_chunk = vec.transform(full_texts[start:end])

                X[start:end, c_tf_title] = np.asarray(
                    q_chunk.multiply(title_chunk).sum(axis=1), dtype=np.float32
                ).ravel()
                X[start:end, c_tf_full] = np.asarray(
                    q_chunk.multiply(full_chunk).sum(axis=1), dtype=np.float32
                ).ravel()
                X[start:end, c_tf_brand] = np.asarray(
                    q_chunk.multiply(br_chunk).sum(axis=1), dtype=np.float32
                ).ravel()

                if svd is not None and eff_k > 0:
                    reduced = svd.transform(full_chunk).astype(np.float32, copy=False)
                    embeddings[start:end, :eff_k] = reduced

            del q_unique_mat, br_unique_mat

        embeddings = _l2_normalize_rows_inplace(embeddings)

        # Within-query BM25Okapi scores, z-scores, percentile ranks, and tfidf_cos_title z-score.
        c_bm25_t = col["bm25_title"]
        c_bm25_f = col["bm25_full"]
        c_bm25_tz = col["bm25_title_zscore"]
        c_bm25_fz = col["bm25_full_zscore"]
        c_bm25_tr = col["bm25_title_rank_pct"]
        c_bm25_fr = col["bm25_full_rank_pct"]
        c_tf_tz = col["tfidf_cos_title_zscore"]

        query_groups = _group_row_indices(qids)
        for idxs in query_groups.values():
            q_toks = q_tokens_list[int(idxs[0])]
            t_corpus = [t_tokens_list[int(i)] for i in idxs]
            f_corpus = [f_tokens_list[int(i)] for i in idxs]

            bt = _compute_bm25_group(t_corpus, q_toks)
            bf = _compute_bm25_group(f_corpus, q_toks)

            X[idxs, c_bm25_t] = bt
            X[idxs, c_bm25_f] = bf
            X[idxs, c_bm25_tz] = _within_query_zscore(bt)
            X[idxs, c_bm25_fz] = _within_query_zscore(bf)
            X[idxs, c_bm25_tr] = _within_query_rank_pct(bt)
            X[idxs, c_bm25_fr] = _within_query_rank_pct(bf)
            X[idxs, c_tf_tz] = _within_query_zscore(X[idxs, c_tf_title])

        # Guarantee strict float32 finiteness across the entire matrix.
        np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return X, list(self.feature_names_), embeddings


def _extract_top_k_candidates(
    test_df: pl.DataFrame,
    test_scores: np.ndarray,
    test_embeddings: np.ndarray,
    candidate_k: int,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Select top-K candidates per contiguous query_id group with aligned embeddings."""
    if test_df.height == 0:
        empty_df = test_df.select(list(CANDIDATE_EXPORT_BASE_COLS)).with_columns(
            pl.Series("stage1_score", np.empty(0, dtype=np.float32)),
            pl.Series("stage1_rank", np.empty(0, dtype=np.int32)),
        )
        return empty_df, np.empty((0, test_embeddings.shape[1]), dtype=np.float32)

    groups = _compute_contiguous_group_lengths(test_df["query_id"].to_list())
    sel_indices: list[np.ndarray] = []
    sel_ranks: list[np.ndarray] = []
    offset = 0
    for g_len in groups:
        g_int = int(g_len)
        g_scores = test_scores[offset : offset + g_int]
        order = np.argsort(-g_scores, kind="mergesort")[: min(candidate_k, g_int)]
        sel_indices.append(offset + order)
        sel_ranks.append(np.arange(1, order.size + 1, dtype=np.int32))
        offset += g_int

    idx_arr = np.concatenate(sel_indices).astype(np.int64, copy=False)
    rank_arr = np.concatenate(sel_ranks).astype(np.int32, copy=False)

    base_cols = [c for c in CANDIDATE_EXPORT_BASE_COLS if c in test_df.columns]
    cand_df = test_df.gather(idx_arr).select(base_cols).with_columns(
        pl.Series("stage1_score", test_scores[idx_arr].astype(np.float32, copy=False)),
        pl.Series("stage1_rank", rank_arr),
    )
    cand_embeddings = np.ascontiguousarray(test_embeddings[idx_arr], dtype=np.float32)
    return cand_df, cand_embeddings


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    """Atomically save compressed NumPy arrays to ``path``."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp_path.replace(path)


def _save_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Atomically write a Polars DataFrame to Parquet."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    df.write_parquet(tmp_path)
    tmp_path.replace(path)


def run_phase5_esci_pipeline(
    config: dict[str, Any] | None = None,
    df: pl.DataFrame | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run the full leak-free Phase 5 Stage-1 Amazon ESCI pipeline end-to-end."""
    cfg = load_config() if config is None else config
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    datasets_cfg = cfg.get("datasets", {})
    rerank_cfg = cfg.get("reranking", {})
    profiling_cfg = cfg.get("profiling", {})
    esci_cfg = cfg.get("esci_stage1", {})

    processed_dir = resolve_project_path(datasets_cfg.get("processed_dir", "data/processed"))
    candidate_k = int(rerank_cfg.get("candidate_k", 50))
    max_ram_gb = float(profiling_cfg.get("max_ram_gb", 6.0))

    max_features = int(esci_cfg.get("max_features", 25000))
    svd_components = int(esci_cfg.get("svd_components", 64))
    brand_smoothing_m = float(esci_cfg.get("brand_smoothing_m", 10.0))
    max_svd_fit_docs = int(esci_cfg.get("max_svd_fit_docs", 150000))
    embedding_batch_size = int(esci_cfg.get("embedding_batch_size", 20000))

    lgbm_params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [5, 10],
        "learning_rate": float(esci_cfg.get("learning_rate", 0.05)),
        "num_leaves": int(esci_cfg.get("num_leaves", 31)),
        "min_child_samples": int(esci_cfg.get("min_child_samples", 50)),
        "reg_lambda": float(esci_cfg.get("reg_lambda", 5.0)),
        "subsample": float(esci_cfg.get("subsample", 0.8)),
        "subsample_freq": int(esci_cfg.get("subsample_freq", 1)),
        "colsample_bytree": float(esci_cfg.get("colsample_bytree", 0.8)),
        "n_estimators": int(esci_cfg.get("n_estimators", 400)),
        "random_state": seed,
        "n_jobs": int(esci_cfg.get("n_jobs", -1)),
        "verbose": -1,
    }
    early_stopping_rounds = int(esci_cfg.get("early_stopping_rounds", 40))

    t_total = time.perf_counter()
    timings: dict[str, float] = {}

    with PeakMemoryTracker(max_ram_gb=max_ram_gb) as tracker:
        # 1. Load dataset and strictly partition by split.
        t0 = time.perf_counter()
        if df is None:
            from ltr.data_esci import load_esci_sample

            full_df = load_esci_sample(processed_dir=processed_dir)
        else:
            full_df = df

        train_df = full_df.filter(pl.col("split") == "train").sort("query_id", maintain_order=True)
        val_df = full_df.filter(pl.col("split") == "val").sort("query_id", maintain_order=True)
        test_df = full_df.filter(pl.col("split") == "test").sort("query_id", maintain_order=True)
        if df is None:
            del full_df

        if train_df.height == 0 or val_df.height == 0 or test_df.height == 0:
            raise ValueError(
                f"Expected non-empty train/val/test splits, got "
                f"train={train_df.height}, val={val_df.height}, test={test_df.height}"
            )

        train_qids_list = train_df["query_id"].to_list()
        val_qids_list = val_df["query_id"].to_list()
        test_qids_list = test_df["query_id"].to_list()
        assert_zero_query_leakage(train_qids_list, val_qids_list, test_qids_list)

        train_groups = _compute_contiguous_group_lengths(train_qids_list)
        val_groups = _compute_contiguous_group_lengths(val_qids_list)
        test_groups = _compute_contiguous_group_lengths(test_qids_list)

        y_train = np.asarray(train_df["relevance"].to_list(), dtype=np.int32)
        y_val = np.asarray(val_df["relevance"].to_list(), dtype=np.int32)
        y_test = np.asarray(test_df["relevance"].to_list(), dtype=np.int32)
        timings["load"] = round(time.perf_counter() - t0, 4)

        # 2. Fit feature extractor strictly on train_df.
        t0 = time.perf_counter()
        extractor = ESCIFeatureExtractor(
            max_features=max_features,
            ngram_range=(1, 2),
            svd_components=svd_components,
            brand_smoothing_m=brand_smoothing_m,
            max_svd_fit_docs=max_svd_fit_docs,
            embedding_batch_size=embedding_batch_size,
            seed=seed,
        )
        extractor.fit(train_df)
        timings["fit_features"] = round(time.perf_counter() - t0, 4)

        # 3. Transform splits (free train/val embeddings immediately to minimize peak RSS).
        # Use Leave-One-Query-Out brand target encoding on train to prevent self-target leakage.
        t0 = time.perf_counter()
        X_train, feature_names, train_emb = extractor.transform(train_df, is_train=True)
        del train_emb, train_df
        timings["transform_train"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        X_val, _, val_emb = extractor.transform(val_df)
        del val_emb, val_df
        timings["transform_val"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        X_test, _, test_emb = extractor.transform(test_df)
        timings["transform_test"] = round(time.perf_counter() - t0, 4)
        gc.collect()

        # Brand cold-start and missingness diagnostics.
        feat_idx = {name: i for i, name in enumerate(feature_names)}
        c_has_brand = feat_idx["has_brand"]
        c_cold = feat_idx["is_cold_start_brand"]

        missing_brand_train = float(np.mean(X_train[:, c_has_brand] == 0.0))
        missing_brand_val = float(np.mean(X_val[:, c_has_brand] == 0.0))
        missing_brand_test = float(np.mean(X_test[:, c_has_brand] == 0.0))
        cold_val = float(np.mean(X_val[:, c_cold] == 1.0))
        cold_test = float(np.mean(X_test[:, c_cold] == 1.0))
        non_missing_test = X_test[:, c_has_brand] == 1.0
        cold_non_missing_test = (
            float(np.mean(X_test[non_missing_test, c_cold] == 1.0))
            if np.any(non_missing_test)
            else 0.0
        )

        # 4. Train Stage-1 LightGBM LambdaRanker with early stopping on validation set.
        t0 = time.perf_counter()
        ranker = lgb.LGBMRanker(**lgbm_params)
        ranker.fit(
            X_train,
            y_train,
            group=train_groups,
            eval_X=X_val,
            eval_y=y_val,
            eval_group=[val_groups],
            callbacks=[lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)],
        )
        best_iter = int(getattr(ranker, "best_iteration_", 0) or lgbm_params["n_estimators"])
        timings["train_lgbm"] = round(time.perf_counter() - t0, 4)

        del X_train, X_val
        gc.collect()

        # 5. Evaluate Stage-1 and BM25-only baseline on test split.
        t0 = time.perf_counter()
        test_scores = np.asarray(ranker.predict(X_test), dtype=np.float32)
        if not np.all(np.isfinite(test_scores)):
            raise ValueError("Stage-1 LightGBM produced non-finite test predictions")

        bm25_title_scores = X_test[:, feat_idx["bm25_title"]]
        test_qids_arr = np.asarray(test_qids_list)

        stage1_metrics = evaluate_ranking_predictions(y_test, test_scores, test_qids_arr, ks=(5, 10))
        bm25_metrics = evaluate_ranking_predictions(
            y_test, bm25_title_scores, test_qids_arr, ks=(5, 10)
        )
        lift = {
            k: round(float(stage1_metrics[k]) - float(bm25_metrics[k]), 6)
            for k in ("ndcg@5", "ndcg@10", "mrr@10", "map@10")
        }

        gain_imp = np.asarray(ranker.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
        split_imp = np.asarray(ranker.booster_.feature_importance(importance_type="split"), dtype=np.int64)
        if not np.all(np.isfinite(gain_imp)):
            raise ValueError("LightGBM feature importances contain non-finite values")

        importances_all = [
            {
                "feature": feature_names[i],
                "gain": round(float(gain_imp[i]), 4),
                "split": int(split_imp[i]),
            }
            for i in np.argsort(-gain_imp, kind="mergesort")
        ]
        top_20_importances = importances_all[:20]

        # 6. Extract top-K candidates per test query with row-aligned SVD embeddings.
        cand_df, cand_emb = _extract_top_k_candidates(
            test_df=test_df,
            test_scores=test_scores,
            test_embeddings=test_emb,
            candidate_k=candidate_k,
        )
        del test_emb, X_test

        artifacts: dict[str, str] = {}
        if save_outputs:
            processed_dir.mkdir(parents=True, exist_ok=True)
            cand_path = processed_dir / "esci_stage1_candidates.parquet"
            emb_path = processed_dir / "esci_stage1_embeddings.npz"
            _save_parquet_atomic(cand_df, cand_path)
            _save_npz_atomic(emb_path, embeddings=cand_emb)
            from ltr.utils import PROJECT_ROOT

            def _rel_posix(p: Path) -> str:
                try:
                    return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
                except ValueError:
                    return p.name

            artifacts["candidates_parquet"] = _rel_posix(cand_path)
            artifacts["embeddings_npz"] = _rel_posix(emb_path)

        timings["eval_and_export"] = round(time.perf_counter() - t0, 4)

    timings["total"] = round(time.perf_counter() - t_total, 4)

    payload: dict[str, Any] = {
        "dataset": "amazon_esci_us",
        "split_sizes": {
            "train": {"n_queries": int(train_groups.size), "n_rows": int(y_train.size)},
            "val": {"n_queries": int(val_groups.size), "n_rows": int(y_val.size)},
            "test": {"n_queries": int(test_groups.size), "n_rows": int(y_test.size)},
        },
        "brand_stats": {
            "n_train_brands": int(len(extractor.brand_counts_)),
            "global_mean_rel_train": round(float(extractor.global_mean_rel_), 6),
            "brand_smoothing_m": float(brand_smoothing_m),
            "missing_brand_rate_train": round(missing_brand_train, 6),
            "missing_brand_rate_val": round(missing_brand_val, 6),
            "missing_brand_rate_test": round(missing_brand_test, 6),
            "cold_start_brand_rate_val": round(cold_val, 6),
            "cold_start_brand_rate_test": round(cold_test, 6),
            "cold_start_non_missing_rate_test": round(cold_non_missing_test, 6),
        },
        "model_params": lgbm_params,
        "early_stopping_rounds": early_stopping_rounds,
        "best_iteration": best_iter,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "embedding_dim": svd_components,
        "effective_svd_components": int(extractor.effective_svd_components_),
        "candidate_k": candidate_k,
        "n_candidates_exported": int(cand_df.height),
        "test_metrics_stage1": stage1_metrics,
        "test_metrics_bm25_title": bm25_metrics,
        "lift_over_bm25_title": lift,
        "top_20_feature_importances": top_20_importances,
        "timings_s": timings,
        "peak_ram_gb": round(float(tracker.peak_ram_gb), 4),
        "artifacts": artifacts,
    }

    if save_outputs:
        report_path = save_phase_report(
            phase=5,
            payload=payload,
            seed=seed,
            peak_ram_gb=tracker.peak_ram_gb,
            max_ram_gb=max_ram_gb,
        )
        artifacts["report_json"] = str(report_path)

    result = dict(payload)
    result["feature_importances"] = importances_all
    return result


def main() -> None:
    """CLI entrypoint to execute Phase 5 Amazon ESCI Stage-1 pipeline."""
    result = run_phase5_esci_pipeline(save_outputs=True)
    m = result["test_metrics_stage1"]
    b = result["test_metrics_bm25_title"]
    print(
        f"Phase 5 ESCI Stage-1 complete | best_iter={result['best_iteration']} | "
        f"NDCG@5={m['ndcg@5']:.4f} (BM25={b['ndcg@5']:.4f}) | "
        f"NDCG@10={m['ndcg@10']:.4f} (BM25={b['ndcg@10']:.4f}) | "
        f"MRR@10={m['mrr@10']:.4f} | MAP@10={m['map@10']:.4f} | "
        f"candidates={result['n_candidates_exported']} | "
        f"peak_ram_gb={result['peak_ram_gb']:.3f} | "
        f"total_s={result['timings_s']['total']:.2f}"
    )


if __name__ == "__main__":
    main()
