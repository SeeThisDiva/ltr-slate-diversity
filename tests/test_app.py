"""Tests for the Streamlit Slate diversity inspector app and UI hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import polars as pl
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "simulator.py"


def _write_synthetic_artifacts(root: Path) -> None:
    proc = root / "data" / "processed"
    reports = root / "reports"
    figures = root / "figures"
    proc.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    embs: list[np.ndarray] = []
    brands_q1 = ["BrandA", "BrandA", "BrandA", "BrandB", "", "BrandC", "BrandA", "BrandD"]
    brands_q2 = ["Acme", "Acme", "__MISSING_BRAND__", "Kestrel", "Boreal", "Acme"]

    for q_idx, (qid, query, brands) in enumerate(
        [("q1", "running shoes", brands_q1), ("q2", "espresso grinder", brands_q2)]
    ):
        for rank_idx, brand in enumerate(brands, start=1):
            label = ["E", "S", "C", "I"][rank_idx % 4]
            rel = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}[label]
            score = 5.0 - 0.35 * rank_idx
            rows.append(
                {
                    "query_id": qid,
                    "query": query,
                    "product_id": f"p_{q_idx}_{rank_idx}",
                    "product_title": f"{query.title()} <Model> #{rank_idx}",
                    "product_brand": brand,
                    "product_color": "Black" if rank_idx % 2 == 0 else "",
                    "esci_label": label,
                    "relevance": rel,
                    "stage1_score": score,
                    "stage1_rank": rank_idx,
                }
            )
            vec = rng.normal(size=12).astype(np.float32)
            embs.append(vec)

    pl.DataFrame(rows).write_parquet(proc / "esci_stage1_candidates.parquet")
    np.savez(proc / "esci_stage1_embeddings.npz", embeddings=np.vstack(embs))

    phase2 = {
        "seed": 42,
        "models": {
            "pointwise_mse": {
                "train_time_s": 0.42,
                "test": {"ndcg@5": 0.31, "ndcg@10": 0.35, "mrr@10": 0.58, "map@10": 0.41},
            },
            "from_scratch_lambdamart": {
                "train_time_s": 2.15,
                "test": {"ndcg@5": 0.41, "ndcg@10": 0.44, "mrr@10": 0.67, "map@10": 0.49},
            },
            "lightgbm_lambdarank": {
                "train_time_s": 0.18,
                "test": {"ndcg@5": 0.43, "ndcg@10": 0.46, "mrr@10": 0.69, "map@10": 0.51},
            },
        },
    }
    phase4 = {
        "oracle_ceiling": {"test": {"ndcg@10": 0.46}},
        "by_eta": {
            "0.5": {
                "naive_click": {"test": {"ndcg@10": 0.40}},
                "unclipped_ips": {"test": {"ndcg@10": 0.43}},
                "best_clipped_ips": {"clip_tau": 0.10, "test": {"ndcg@10": 0.44}},
            },
            "1.5": {
                "naive_click": {"test": {"ndcg@10": 0.34}},
                "unclipped_ips": {"test": {"ndcg@10": 0.30}},
                "best_clipped_ips": {"clip_tau": 0.05, "test": {"ndcg@10": 0.41}},
            },
        },
    }
    sweep = []
    for policy in ("mmr", "exposure_fairness", "hybrid"):
        for lam in (0.0, 0.5, 0.75, 1.0):
            sweep.append(
                {
                    "policy": policy,
                    "lambda": lam,
                    "ndcg@10": 0.68 + 0.12 * lam,
                    "brand_exposure_gini": 0.25 + 0.35 * lam,
                    "mean_ild": 0.78 - 0.20 * lam,
                    "mean_unique_brands_per_slate": 7.5 - 2.0 * lam,
                }
            )
    phase7 = {
        "n_test_queries": 2,
        "slate_k": 10,
        "peak_ram_gb": 0.412,
        "stage1_baseline": {
            "ndcg@10": 0.80,
            "brand_exposure_gini": 0.60,
            "mean_ild": 0.58,
        },
        "sweep_results": sweep,
        "latency_profiles": {
            "mmr_precomputed_sim": {
                "cold_ms": 0.312,
                "p50_ms": 0.114,
                "p95_ms": 0.181,
                "p99_ms": 0.244,
                "qps": 8200.0,
            },
            "exposure_fairness": {
                "cold_ms": 0.295,
                "p50_ms": 0.098,
                "p95_ms": 0.155,
                "p99_ms": 0.210,
                "qps": 9100.0,
            },
        },
    }
    (reports / "metrics_phase_2.json").write_text(json.dumps(phase2), encoding="utf-8")
    (reports / "metrics_phase_4.json").write_text(json.dumps(phase4), encoding="utf-8")
    (reports / "metrics_phase_7.json").write_text(json.dumps(phase7), encoding="utf-8")


def test_app_empty_artifacts_no_exception(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LTR_ROOT", str(tmp_path))
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 2
    assert at.tabs[0].label == "Slate inspector"
    assert at.tabs[1].label == "Benchmark reports"


def test_app_initial_load_no_exception() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception


def test_app_policy_and_lambda_interactions(monkeypatch, tmp_path: Path) -> None:
    _write_synthetic_artifacts(tmp_path)
    monkeypatch.setenv("LTR_ROOT", str(tmp_path))

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    # Switch through every policy and lambda setting
    for policy in ("MMR", "Exposure-fairness", "Hybrid"):
        at.radio(key="policy").set_value(policy).run()
        assert not at.exception
        for lam in (0.0, 0.5, 1.0):
            at.slider(key="lam").set_value(lam).run()
            assert not at.exception

    # Confirm search filter returning zero matches does not crash
    at.text_input(key="query_search").set_value("zzzz_no_match").run()
    assert not at.exception

    # Confirm clearing filter restores query selector cleanly
    at.text_input(key="query_search").set_value("shoes").run()
    assert not at.exception


def test_app_ui_static_hygiene() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    # No emojis or miscellaneous pictographs
    emoji_re = re.compile(
        "["
        "\U0001F300-\U0001FAFF"
        "\U00002600-\U000027BF"
        "\U0001F1E6-\U0001F1FF"
        "]"
    )
    assert not emoji_re.search(source), "Found emoji or pictograph character in simulator.py"

    # No purple/violet/indigo slop hex colors
    forbidden_hexes = (
        "#8b5cf6",
        "#7c3aed",
        "#a855f7",
        "#9333ea",
        "#6366f1",
        "#818cf8",
        "#c084fc",
    )
    lower = source.lower()
    for hx in forbidden_hexes:
        assert hx not in lower, f"Found forbidden purple hex {hx} in simulator.py"

    # No double exclamation marks or placeholder tokens
    assert "!!" not in source, "Found '!!' in simulator.py"
    for token in ("TODO", "TBD", "FIXME"):
        assert re.search(rf"\b{token}\b", source) is None, f"Found placeholder {token}"
