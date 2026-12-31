"""Unit and integration tests for the leak-free Phase 5 Amazon ESCI pipeline."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ltr.esci_pipeline import (
    ESCIFeatureExtractor,
    FEATURE_NAMES,
    MISSING_BRAND_TOKEN,
    run_phase5_esci_pipeline,
)


def _make_synthetic_esci_df(seed: int = 123) -> pl.DataFrame:
    """Build a realistic synthetic mini-ESCI DataFrame with zero query leakage."""
    rng = np.random.default_rng(seed)

    catalog_templates = [
        ("running shoes", "SonyRun", "black", "lightweight breathable marathon running shoes size 10", "cushion foam sole 2024"),
        ("wireless headphones", "AudioPro", "silver", "noise cancelling bluetooth over ear wireless headphones", "30 hour battery usb3"),
        ("ceramic coffee mug", "HomeCraft", "white", "12oz dishwasher safe ceramic coffee mug", "heat resistant handle"),
        ("mechanical keyboard", "KeyForge", "blue", "rgb backlit tactile mechanical keyboard compact 75%", "hot swappable switches"),
        ("insulated water bottle", "HydroPeak", "green", "32oz stainless steel insulated water bottle", "leak proof sports cap"),
        ("yoga exercise mat", "ZenFit", "purple", "non slip thick foam yoga exercise mat", "carrying strap included"),
    ]
    distractors = [
        ("garden hose nozzle", "YardMax", "yellow", "heavy duty metal spray nozzle", "8 spray patterns"),
        ("cat scratching post", "PawJoy", "beige", "sisal rope tower scratching post", "easy assembly"),
        ("scented soy candle", "GlowLab", "red", "vanilla lavender soy wax candle", "40 hour burn time"),
        ("phone screen protector", "ShieldX", "clear", "tempered glass film protector 6.1", "bubble free install"),
    ]
    label_for_rel = {3: "E", 2: "S", 1: "C", 0: "I"}

    rows: list[dict[str, object]] = []
    split_specs = [
        ("train", 20, 0),
        ("val", 6, 100),
        ("test", 6, 200),
    ]
    prod_counter = 0

    for split_name, n_queries, qid_base in split_specs:
        for q_offset in range(n_queries):
            qid = f"q_{qid_base + q_offset}"
            tpl_idx = (q_offset + qid_base) % len(catalog_templates)
            query, good_brand, good_color, good_title, good_desc = catalog_templates[tpl_idx]

            # 6 relevant/partially relevant products + 6 distractors = 12 candidates per query.
            for j in range(12):
                prod_counter += 1
                if j < 2:
                    rel = 3
                    title = f"{good_brand} {good_color} {good_title} pro model {j}"
                    bullet = f"premium {query} featuring {good_desc}"
                    desc = f"official {good_brand} {good_title} ideal for daily use {good_desc}"
                    brand = good_brand
                    color = good_color
                elif j < 4:
                    rel = 2
                    title = f"{good_color} {good_title.split()[0]} substitute {query.split()[-1]} {j}"
                    bullet = f"alternative style similar to {query}"
                    desc = f"compatible accessory and replacement option {good_desc}"
                    brand = good_brand if j == 2 else f"AltBrand{j}"
                    color = good_color if j == 2 else "gray"
                elif j < 6:
                    rel = 1
                    title = f"cleaning kit for {query} variant {j}"
                    bullet = f"complement item pairs well with {query.split()[-1]}"
                    desc = "compact maintenance bundle and travel pouch"
                    brand = MISSING_BRAND_TOKEN if (j == 5 and split_name == "train") else "CareCo"
                    color = "clear"
                else:
                    rel = 0
                    d_tpl = distractors[(j + q_offset) % len(distractors)]
                    d_brand, d_color, d_title, d_desc = d_tpl[1], d_tpl[2], d_tpl[3], d_tpl[4]
                    title = f"{d_brand} {d_title} batch {j}"
                    bullet = d_desc
                    desc = f"unrelated product listing {d_title} {d_desc}"
                    brand = "TestOnlyGhostBrand" if (split_name == "test" and q_offset == 0 and j == 11) else d_brand
                    color = d_color

                if rng.random() < 0.08 and split_name != "test":
                    desc = ""
                rows.append(
                    {
                        "query_id": qid,
                        "query": query,
                        "product_id": f"P{prod_counter:05d}",
                        "product_title": title,
                        "product_description": desc,
                        "product_bullet_point": bullet,
                        "product_brand": brand,
                        "product_color": color,
                        "esci_label": label_for_rel[rel],
                        "relevance": rel,
                        "split": split_name,
                        "product_locale": "us",
                    }
                )

    return pl.DataFrame(rows).with_columns(pl.col("relevance").cast(pl.Int8))


def test_zero_test_leakage_cold_start_brand() -> None:
    df = _make_synthetic_esci_df()
    train_df = df.filter(pl.col("split") == "train")
    test_df = df.filter(pl.col("split") == "test")

    # Inject a brand that appears ONLY in test (and verify another seen brand is not cold-start).
    ghost_brand = "BrandNeverSeenInTrainXYZ"
    seen_brand = "SonyRun"
    extra_rows = pl.DataFrame(
        [
            {
                "query_id": "q_leak_check",
                "query": "running shoes",
                "product_id": "P_GHOST",
                "product_title": "BrandNeverSeenInTrainXYZ running shoes 10",
                "product_description": "desc",
                "product_bullet_point": "bullet",
                "product_brand": ghost_brand,
                "product_color": "black",
                "esci_label": "E",
                "relevance": 3,
                "split": "test",
                "product_locale": "us",
            },
            {
                "query_id": "q_leak_check",
                "query": "running shoes",
                "product_id": "P_SEEN",
                "product_title": "SonyRun running shoes 10",
                "product_description": "desc",
                "product_bullet_point": "bullet",
                "product_brand": seen_brand,
                "product_color": "black",
                "esci_label": "E",
                "relevance": 3,
                "split": "test",
                "product_locale": "us",
            },
        ]
    ).with_columns(pl.col("relevance").cast(pl.Int8))
    check_df = pl.concat([test_df.head(2), extra_rows])

    ext = ESCIFeatureExtractor(svd_components=16, brand_smoothing_m=10.0, seed=42)
    ext.fit(train_df)
    X_check, names, _ = ext.transform(check_df)
    idx = {n: i for i, n in enumerate(names)}

    expected_gmean = float(np.mean(train_df["relevance"].to_numpy()))
    assert math.isclose(ext.global_mean_rel_, expected_gmean, rel_tol=1e-6, abs_tol=1e-6)

    ghost_row = 2
    assert X_check[ghost_row, idx["has_brand"]] == pytest.approx(1.0)
    assert X_check[ghost_row, idx["is_cold_start_brand"]] == pytest.approx(1.0)
    assert X_check[ghost_row, idx["log1p_brand_count_train"]] == pytest.approx(0.0)
    assert X_check[ghost_row, idx["brand_mean_rel_train"]] == pytest.approx(expected_gmean, abs=1e-6)

    seen_row = 3
    seen_train_rels = train_df.filter(pl.col("product_brand") == seen_brand)["relevance"].to_numpy()
    expected_smoothed = (float(seen_train_rels.sum()) + 10.0 * expected_gmean) / (len(seen_train_rels) + 10.0)
    assert X_check[seen_row, idx["is_cold_start_brand"]] == pytest.approx(0.0)
    assert X_check[seen_row, idx["log1p_brand_count_train"]] == pytest.approx(
        math.log1p(len(seen_train_rels)), abs=1e-6
    )
    assert X_check[seen_row, idx["brand_mean_rel_train"]] == pytest.approx(expected_smoothed, abs=1e-6)


def test_transform_preserves_row_order_on_unsorted_qids() -> None:
    df = _make_synthetic_esci_df()
    train_df = df.filter(pl.col("split") == "train")
    test_df = df.filter(pl.col("split") == "test")

    ext = ESCIFeatureExtractor(svd_components=16, seed=7)
    ext.fit(train_df)
    X_sorted, names, emb_sorted = ext.transform(test_df)

    perm = np.random.default_rng(99).permutation(test_df.height)
    test_shuffled = test_df.gather(perm)
    X_shuf, names_shuf, emb_shuf = ext.transform(test_shuffled)

    assert names == names_shuf == list(FEATURE_NAMES)
    assert X_shuf.dtype == np.float32
    assert emb_shuf.dtype == np.float32
    np.testing.assert_allclose(X_shuf, X_sorted[perm], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(emb_shuf, emb_sorted[perm], rtol=1e-5, atol=1e-5)


def test_resilience_to_nulls_empty_and_punctuation_queries() -> None:
    df = _make_synthetic_esci_df()
    train_df = df.filter(pl.col("split") == "train")
    ext = ESCIFeatureExtractor(svd_components=16, seed=42).fit(train_df)

    edge_df = pl.DataFrame(
        [
            {
                "query_id": "q_punct",
                "query": "!!! ??? ---",
                "product_id": "P_E1",
                "product_title": None,
                "product_description": None,
                "product_bullet_point": None,
                "product_brand": None,
                "product_color": None,
                "esci_label": "I",
                "relevance": 0,
                "split": "test",
                "product_locale": "us",
            },
            {
                "query_id": "q_punct",
                "query": "!!! ??? ---",
                "product_id": "P_E2",
                "product_title": "",
                "product_description": "",
                "product_bullet_point": "",
                "product_brand": MISSING_BRAND_TOKEN,
                "product_color": "",
                "esci_label": "I",
                "relevance": 0,
                "split": "test",
                "product_locale": "us",
            },
            {
                "query_id": "q_empty_docs",
                "query": "shoes 10",
                "product_id": "P_E3",
                "product_title": "",
                "product_description": None,
                "product_bullet_point": "",
                "product_brand": None,
                "product_color": None,
                "esci_label": "I",
                "relevance": 0,
                "split": "test",
                "product_locale": "us",
            },
            {
                "query_id": "q_single",
                "query": "ceramic mug 12oz",
                "product_id": "P_E4",
                "product_title": "ceramic mug 12oz",
                "product_description": "nice",
                "product_bullet_point": "sturdy",
                "product_brand": "HomeCraft",
                "product_color": "white",
                "esci_label": "E",
                "relevance": 3,
                "split": "test",
                "product_locale": "us",
            },
        ]
    ).with_columns(pl.col("relevance").cast(pl.Int8))

    X_edge, names, emb_edge = ext.transform(edge_df)
    idx = {n: i for i, n in enumerate(names)}

    assert X_edge.shape == (4, len(FEATURE_NAMES))
    assert emb_edge.shape == (4, 16)
    assert np.all(np.isfinite(X_edge))
    assert np.all(np.isfinite(emb_edge))
    assert X_edge[0, idx["has_brand"]] == 0.0
    assert X_edge[1, idx["has_brand"]] == 0.0
    assert X_edge[3, idx["numeric_tok_match_ratio"]] == pytest.approx(1.0)
    assert X_edge[3, idx["exact_query_in_title"]] == pytest.approx(1.0)
    assert np.allclose(emb_edge[0], 0.0)
    assert np.linalg.norm(emb_edge[3]) == pytest.approx(1.0, abs=1e-5)


def test_svd_embeddings_unit_norm_and_finite() -> None:
    df = _make_synthetic_esci_df()
    train_df = df.filter(pl.col("split") == "train")
    test_df = df.filter(pl.col("split") == "test")

    ext = ESCIFeatureExtractor(svd_components=32, seed=42).fit(train_df)
    _, _, emb = ext.transform(test_df)

    assert emb.dtype == np.float32
    assert emb.shape == (test_df.height, 32)
    assert np.all(np.isfinite(emb))

    norms = np.linalg.norm(emb, axis=1)
    nonzero = norms > 0.0
    assert np.any(nonzero)
    np.testing.assert_allclose(norms[nonzero], 1.0, rtol=1e-5, atol=1e-5)


def test_transform_before_fit_raises() -> None:
    df = _make_synthetic_esci_df().head(4)
    ext = ESCIFeatureExtractor()
    with pytest.raises(RuntimeError):
        ext.transform(df)


def test_run_phase5_esci_pipeline_end_to_end_synthetic() -> None:
    df = _make_synthetic_esci_df()
    cfg = {
        "seed": 42,
        "datasets": {"processed_dir": "data/processed"},
        "reranking": {"candidate_k": 8},
        "profiling": {"max_ram_gb": 6.0},
        "esci_stage1": {
            "svd_components": 32,
            "n_estimators": 60,
            "early_stopping_rounds": 20,
            "num_leaves": 15,
            "min_child_samples": 10,
            "n_jobs": 2,
        },
    }

    result = run_phase5_esci_pipeline(config=cfg, df=df, save_outputs=False)

    assert result["best_iteration"] >= 1
    assert result["n_features"] == len(FEATURE_NAMES)
    assert result["n_candidates_exported"] == 6 * 8
    assert result["effective_svd_components"] >= 1
    assert result["artifacts"] == {}

    for block_name in ("test_metrics_stage1", "test_metrics_bm25_title"):
        metrics = result[block_name]
        for key in ("ndcg@5", "ndcg@10", "mrr@10", "map@10"):
            val = float(metrics[key])
            assert math.isfinite(val)
            assert 0.0 <= val <= 1.0

    imps = result["feature_importances"]
    assert len(imps) == len(FEATURE_NAMES)
    assert len(result["top_20_feature_importances"]) == 20
    assert all(math.isfinite(item["gain"]) and item["gain"] >= 0.0 for item in imps)
    assert result["brand_stats"]["cold_start_brand_rate_test"] > 0.0
    assert result["brand_stats"]["missing_brand_rate_train"] > 0.0
