"""Query-level split integrity, leakage, grouping, and MSLR loader tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ltr.data_mslr import (
    MSLR_NUM_FEATURES,
    assert_zero_query_leakage,
    compute_group_slices,
    get_mslr_stats,
    load_mslr_all_splits,
    load_mslr_split,
    split_by_query_id,
)
from ltr.utils import resolve_project_path

_MSLR_DIR = resolve_project_path("data/raw/mslr")
_HAS_REAL_MSLR_PARQUET = all(
    (_MSLR_DIR / name).is_file()
    for name in ("train.parquet", "validation.parquet", "test.parquet")
)
_HAS_REAL_MSLR_TXT = all(
    (_MSLR_DIR / name).is_file()
    for name in ("train.txt", "vali.txt", "test.txt")
)
_HAS_REAL_MSLR = _HAS_REAL_MSLR_TXT or _HAS_REAL_MSLR_PARQUET


class TestZeroQueryLeakage:
    def test_disjoint_splits_pass(self) -> None:
        assert_zero_query_leakage(
            np.array([1, 1, 2]),
            np.array([3, 4, 4]),
            np.array([5, 6]),
        )

    def test_single_or_empty_splits_pass(self) -> None:
        assert_zero_query_leakage()
        assert_zero_query_leakage(np.array([1, 2, 3]))
        assert_zero_query_leakage(np.array([], dtype=np.int64), np.array([1, 2]))

    def test_overlap_raises_assertion_with_sample_ids(self) -> None:
        with pytest.raises(AssertionError, match=r"overlap|leakage"):
            assert_zero_query_leakage(
                np.array([10, 20, 30, 30]),
                np.array([40, 20, 50]),
                np.array([60, 70]),
            )

    def test_overlap_between_first_and_third_split_raises(self) -> None:
        with pytest.raises(AssertionError, match=r"99"):
            assert_zero_query_leakage(
                np.array([1, 99, 2]),
                np.array([3, 4]),
                np.array([99, 5]),
            )


class TestComputeGroupSlices:
    def test_empty_input(self) -> None:
        order_idx, unique_qids, group_sizes = compute_group_slices(np.array([], dtype=np.int64))
        assert order_idx.shape == (0,)
        assert unique_qids.shape == (0,)
        assert group_sizes.shape == (0,)

    def test_single_query_preserves_order(self) -> None:
        qids = np.array([7, 7, 7, 7])
        order_idx, unique_qids, group_sizes = compute_group_slices(qids)
        np.testing.assert_array_equal(order_idx, np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(unique_qids, np.array([7]))
        np.testing.assert_array_equal(group_sizes, np.array([4]))

    def test_unsorted_interleaved_stable_grouping(self) -> None:
        qids = np.array([30, 10, 20, 10, 30, 10, 20])
        order_idx, unique_qids, group_sizes = compute_group_slices(qids)
        np.testing.assert_array_equal(order_idx, np.array([1, 3, 5, 2, 6, 0, 4]))
        np.testing.assert_array_equal(unique_qids, np.array([10, 20, 30]))
        np.testing.assert_array_equal(group_sizes, np.array([3, 2, 2]))
        assert int(group_sizes.sum()) == len(qids)
        grouped = qids[order_idx]
        # Verify exact contiguous groups with no interleaving.
        start = 0
        for q, sz in zip(unique_qids.tolist(), group_sizes.tolist()):
            assert np.all(grouped[start : start + sz] == q)
            start += sz

    def test_non_1d_raises(self) -> None:
        with pytest.raises(ValueError):
            compute_group_slices(np.array([[1, 2], [3, 4]]))


class TestSplitByQueryId:
    def test_shuffled_interleaved_zero_overlap_and_exact_coverage(self) -> None:
        rng = np.random.default_rng(7)
        qids = np.repeat(np.arange(100, dtype=np.int64), rng.integers(1, 15, size=100))
        rng.shuffle(qids)

        tr, va, te = split_by_query_id(qids, train_frac=0.7, val_frac=0.15, seed=42)
        assert tr.dtype == bool and va.dtype == bool and te.dtype == bool
        assert len(tr) == len(va) == len(te) == len(qids)
        np.testing.assert_array_equal(tr.astype(int) + va.astype(int) + te.astype(int), 1)
        assert int(tr.sum() + va.sum() + te.sum()) == len(qids)
        assert_zero_query_leakage(qids[tr], qids[va], qids[te])
        assert len(np.unique(qids[tr])) == 70
        assert len(np.unique(qids[va])) == 15
        assert len(np.unique(qids[te])) == 15

    def test_deterministic_by_seed(self) -> None:
        qids = np.repeat(np.arange(40, dtype=np.int64), 3)
        r1 = split_by_query_id(qids, seed=123)
        r2 = split_by_query_id(qids, seed=123)
        for m1, m2 in zip(r1, r2):
            np.testing.assert_array_equal(m1, m2)

    def test_two_way_split_sum_one(self) -> None:
        qids = np.repeat(np.arange(20, dtype=np.int64), 2)
        tr, va, te = split_by_query_id(qids, train_frac=0.8, val_frac=0.2, seed=42)
        assert int(te.sum()) == 0
        assert len(np.unique(qids[tr])) == 16
        assert len(np.unique(qids[va])) == 4
        assert_zero_query_leakage(qids[tr], qids[va], qids[te])

    def test_empty_qids(self) -> None:
        tr, va, te = split_by_query_id(np.array([], dtype=np.int64))
        assert tr.size == va.size == te.size == 0

    @pytest.mark.parametrize(
        "train_frac,val_frac",
        [
            (0.0, 0.0),
            (-0.1, 0.5),
            (0.5, -0.1),
            (0.7, 0.4),
            (1.1, 0.0),
            (np.nan, 0.2),
        ],
    )
    def test_invalid_fractions_raise(self, train_frac: float, val_frac: float) -> None:
        with pytest.raises(ValueError):
            split_by_query_id(np.array([1, 2, 3]), train_frac=train_frac, val_frac=val_frac)


class TestSyntheticFormatLoaders:
    def test_nested_parquet_unsorted_and_subsampling(self, tmp_path: Path) -> None:
        rows = [
            (300, [0.0, 2.0], [[1.0] * MSLR_NUM_FEATURES, [2.0] * MSLR_NUM_FEATURES], 2),
            (100, [1.0, 0.0, 3.0], [[3.0] * MSLR_NUM_FEATURES, [4.0] * MSLR_NUM_FEATURES, [5.0] * MSLR_NUM_FEATURES], 3),
            (200, [0.0], [[6.0] * MSLR_NUM_FEATURES], 1),
        ]
        table = pa.table(
            {
                "query": pa.array([r[0] for r in rows], type=pa.int64()),
                "labels": pa.array([r[1] for r in rows], type=pa.list_(pa.float64())),
                "features": pa.array([r[2] for r in rows], type=pa.list_(pa.list_(pa.float64()))),
                "n": pa.array([r[3] for r in rows], type=pa.int64()),
            }
        )
        pq.write_table(table, tmp_path / "validation.parquet")

        X, y, qids = load_mslr_split("vali", mslr_dir=tmp_path)
        assert X.dtype == np.float32
        assert y.dtype == np.float64
        assert qids.dtype == np.int64
        assert X.shape == (6, MSLR_NUM_FEATURES)
        np.testing.assert_array_equal(qids, np.array([100, 100, 100, 200, 300, 300]))
        np.testing.assert_array_equal(y, np.array([1.0, 0.0, 3.0, 0.0, 0.0, 2.0]))
        assert X[0, 0] == 3.0 and X[3, 0] == 6.0 and X[5, 0] == 2.0

        X_s1, y_s1, q_s1 = load_mslr_split("validation", mslr_dir=tmp_path, max_queries=2, seed=42)
        X_s2, y_s2, q_s2 = load_mslr_split("val", mslr_dir=tmp_path, max_queries=2, seed=42)
        np.testing.assert_array_equal(X_s1, X_s2)
        np.testing.assert_array_equal(y_s1, y_s2)
        np.testing.assert_array_equal(q_s1, q_s2)
        assert len(np.unique(q_s1)) == 2
        assert np.all(np.diff(q_s1) >= 0)

    def test_svmlight_preferred_over_parquet(self, tmp_path: Path) -> None:
        # Write parquet with qid 999, txt with qids 20 and 10; txt must win.
        table = pa.table(
            {
                "query": pa.array([999], type=pa.int64()),
                "labels": pa.array([[4.0]], type=pa.list_(pa.float64())),
                "features": pa.array([[[9.0] * MSLR_NUM_FEATURES]], type=pa.list_(pa.list_(pa.float64()))),
                "n": pa.array([1], type=pa.int64()),
            }
        )
        pq.write_table(table, tmp_path / "train.parquet")
        (tmp_path / "train.txt").write_text(
            "2 qid:20 1:1.5 136:3.0 # comment\n"
            "0 qid:10 2:2.5\n"
            "1 qid:10 1:0.25 136:4.0\n",
            encoding="utf-8",
        )
        X, y, qids = load_mslr_split("train", mslr_dir=tmp_path)
        assert X.dtype == np.float32
        assert X.shape == (3, MSLR_NUM_FEATURES)
        np.testing.assert_array_equal(qids, np.array([10, 10, 20]))
        np.testing.assert_array_equal(y, np.array([0.0, 1.0, 2.0]))
        assert X[0, 1] == 2.5 and X[0, 0] == 0.0
        assert X[1, 0] == 0.25 and X[1, 135] == 4.0
        assert X[2, 0] == 1.5 and X[2, 135] == 3.0

        stats = get_mslr_stats(X, y, qids)
        assert stats["n_docs"] == 3
        assert stats["n_queries"] == 2
        assert stats["n_features"] == MSLR_NUM_FEATURES
        assert stats["zero_relevant_queries"] == 0
        assert stats["label_distribution"] == {"0": 1, "1": 1, "2": 1}
        assert stats["docs_per_query_min"] == 1
        assert stats["docs_per_query_median"] == 1.5
        assert stats["docs_per_query_max"] == 2
        assert stats["nan_count"] == 0
        assert stats["inf_count"] == 0

    def test_invalid_split_or_max_queries_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            load_mslr_split("invalid", mslr_dir=tmp_path)
        with pytest.raises(ValueError):
            load_mslr_split("train", mslr_dir=tmp_path, max_queries=0)
        with pytest.raises(FileNotFoundError):
            load_mslr_split("train", mslr_dir=tmp_path)


@pytest.mark.skipif(not _HAS_REAL_MSLR, reason="Raw MSLR-WEB10K files not downloaded")
class TestRealMSLRWEB10K:
    def test_real_mslr_zero_query_overlap(self) -> None:
        splits = load_mslr_all_splits(mslr_dir=_MSLR_DIR, seed=42)
        assert set(splits.keys()) == {"train", "val", "test"}
        X_tr, y_tr, q_tr = splits["train"]
        X_va, y_va, q_va = splits["val"]
        X_te, y_te, q_te = splits["test"]

        assert_zero_query_leakage(q_tr, q_va, q_te)

        assert len(np.unique(q_tr)) == 6000
        assert len(np.unique(q_va)) == 2000
        assert len(np.unique(q_te)) == 2000

        for name, (X, y, q) in splits.items():
            assert X.dtype == np.float32, f"{name} X dtype must be float32"
            assert y.dtype == np.float64, f"{name} y dtype must be float64"
            assert q.dtype == np.int64, f"{name} qids dtype must be int64"
            assert X.shape[1] == MSLR_NUM_FEATURES
            assert X.shape[0] == y.shape[0] == q.shape[0]
            assert np.all(np.diff(q) >= 0), f"{name} qids must be sorted contiguously"
            assert not np.isnan(X).any() and not np.isinf(X).any()
            assert not np.isnan(y).any() and not np.isinf(y).any()

    def test_load_mslr_split_subsampling_deterministic_and_grouped(self) -> None:
        X1, y1, q1 = load_mslr_split("train", mslr_dir=_MSLR_DIR, max_queries=500, seed=42)
        X2, y2, q2 = load_mslr_split("train", mslr_dir=_MSLR_DIR, max_queries=500, seed=42)

        assert X1.dtype == np.float32
        assert y1.dtype == np.float64
        assert q1.dtype == np.int64
        assert X1.shape[1] == MSLR_NUM_FEATURES
        assert np.array_equal(X1, X2)
        assert np.array_equal(y1, y2)
        assert np.array_equal(q1, q2)
        assert not np.isnan(X1).any() and not np.isinf(X1).any()
        assert not np.isnan(y1).any() and not np.isinf(y1).any()

        order_idx, unique_qids, group_sizes = compute_group_slices(q1)
        assert unique_qids.size == 500
        assert int(group_sizes.sum()) == len(q1) == X1.shape[0] == y1.shape[0]
        np.testing.assert_array_equal(order_idx, np.arange(len(q1), dtype=np.int64))
        _, direct_counts = np.unique(q1, return_counts=True)
        np.testing.assert_array_equal(group_sizes, direct_counts)
