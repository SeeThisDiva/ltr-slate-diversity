"""End-to-end stress audit for reports, figures, live Streamlit UI, and repo hygiene."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = PROJECT_ROOT / "figures"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
APP_PATH = PROJECT_ROOT / "app" / "simulator.py"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"

REPORT_PHASES = (1, 2, 3, 4, 5, 7)

EXPECTED_FIGURES = (
    "phase2_lambdamart_benchmark.png",
    "phase3_click_position_bias.png",
    "phase4_ips_debiasing_curves.png",
    "phase7_pareto_frontier.png",
    "phase7_latency_profile.png",
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Disallowed non-standard JSON constant: {token}")


def _load_report(phase: int) -> dict[str, Any]:
    path = REPORTS_DIR / f"metrics_phase_{phase}.json"
    assert path.is_file(), f"Missing report file: {path}"
    raw_text = path.read_text(encoding="utf-8")
    data = json.loads(raw_text, parse_constant=_reject_json_constant)
    assert isinstance(data, dict), f"Phase {phase} report root must be a JSON object"
    return data


def _assert_no_nonfinite_floats(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} at {path}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nonfinite_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_nonfinite_floats(item, f"{path}[{idx}]")


# Report JSON integrity audit


@pytest.mark.parametrize("phase", REPORT_PHASES)
def test_report_json_integrity(phase: int) -> None:
    data = _load_report(phase)

    # Zero NaN/Inf floats recursively
    _assert_no_nonfinite_floats(data, f"phase{phase}")

    # Reproducibility seed & RAM cap metadata
    assert data.get("seed") == 42, f"Phase {phase}: expected seed == 42, got {data.get('seed')!r}"
    peak_ram = data.get("peak_ram_gb")
    assert isinstance(peak_ram, (int, float)) and not isinstance(peak_ram, bool)
    assert 0.0 < float(peak_ram) < 6.0, f"Phase {phase}: peak_ram_gb={peak_ram} not in (0, 6.0)"
    assert data.get("ram_within_cap") is True, (
        f"Phase {phase}: ram_within_cap={data.get('ram_within_cap')!r}"
    )

    # Hardware metadata completeness
    hw = data.get("hardware")
    assert isinstance(hw, dict), f"Phase {phase}: missing hardware metadata dict"
    assert isinstance(hw.get("os"), str) and hw["os"].strip(), f"Phase {phase}: missing hardware.os"
    assert isinstance(hw.get("python_version"), str) and hw["python_version"].strip(), (
        f"Phase {phase}: missing hardware.python_version"
    )
    for core_key in ("cpu_physical_cores", "cpu_logical_cores"):
        val = hw.get(core_key)
        assert isinstance(val, int) and val > 0, f"Phase {phase}: invalid hardware.{core_key}={val!r}"
    total_ram = hw.get("total_ram_gb")
    assert isinstance(total_ram, (int, float)) and float(total_ram) > 0.0, (
        f"Phase {phase}: invalid hardware.total_ram_gb={total_ram!r}"
    )
    packages = hw.get("packages")
    assert isinstance(packages, dict) and len(packages) > 0, (
        f"Phase {phase}: missing/empty hardware.packages"
    )
    for pkg_name, pkg_ver in packages.items():
        assert isinstance(pkg_name, str) and pkg_name.strip()
        assert isinstance(pkg_ver, str) and pkg_ver.strip()


# Semantic consistency checks


def test_semantic_phase1_leakage_and_ndcg_parity() -> None:
    p1 = _load_report(1)
    assert p1.get("zero_query_leakage") is True
    verif = p1.get("sklearn_ndcg_verification", {})
    assert float(verif["max_abs_error_linear"]) <= 1e-6
    assert float(verif["max_abs_error_exponential"]) <= 1e-6


def test_semantic_phase2_models_and_speed() -> None:
    p2 = _load_report(2)
    models = p2.get("models", {})
    expected = ("pointwise_mse", "from_scratch_lambdamart", "lightgbm_lambdarank")
    for name in expected:
        assert name in models, f"Phase 2 missing model {name!r}"
        test_ndcg = float(models[name]["test"]["ndcg@10"])
        val_ndcg = float(models[name]["val"]["ndcg@10"])
        assert 0.0 < test_ndcg < 1.0, f"{name} test NDCG@10 out of (0, 1): {test_ndcg}"
        assert 0.0 < val_ndcg < 1.0, f"{name} val NDCG@10 out of (0, 1): {val_ndcg}"
        assert float(models[name]["train_time_s"]) > 0.0

    lgbm_time = float(models["lightgbm_lambdarank"]["train_time_s"])
    scratch_time = float(models["from_scratch_lambdamart"]["train_time_s"])
    assert lgbm_time < scratch_time, (
        f"Expected LightGBM ({lgbm_time:.3f}s) faster than from-scratch ({scratch_time:.3f}s)"
    )


def test_semantic_phase3_position_bias_monotonicity() -> None:
    p3 = _load_report(3)
    eta_results = p3["eta_results"]
    pct_05 = float(eta_results["0.5"]["stats"]["pct_clicks_top5"])
    pct_10 = float(eta_results["1.0"]["stats"]["pct_clicks_top5"])
    pct_15 = float(eta_results["1.5"]["stats"]["pct_clicks_top5"])
    assert pct_05 < pct_10 < pct_15, (
        f"Expected pct_clicks_top5 strictly increasing with eta: "
        f"eta=0.5:{pct_05:.4f}, eta=1.0:{pct_10:.4f}, eta=1.5:{pct_15:.4f}"
    )


def test_semantic_phase4_ips_debiasing_eta15() -> None:
    p4 = _load_report(4)
    e15 = p4["eta_benchmarks"]["1.5"]
    naive_ndcg = float(e15["naive_click"]["test_metrics"]["ndcg@10"])
    clipped_ndcg = float(e15["best_clipped_ips"]["test_metrics"]["ndcg@10"])
    assert clipped_ndcg > naive_ndcg, (
        f"At eta=1.5 expected best_clipped_ips ({clipped_ndcg:.6f}) > naive_click ({naive_ndcg:.6f})"
    )

    unclip_ess = float(e15["unclipped_ips"]["weight_diagnostics"]["ess"])
    clipped_ess = float(e15["best_clipped_ips"]["weight_diagnostics"]["ess"])
    assert unclip_ess < clipped_ess, (
        f"At eta=1.5 expected unclipped ESS ({unclip_ess:.2f}) < clipped ESS ({clipped_ess:.2f})"
    )


def test_semantic_phase5_stage1_lift_and_exports() -> None:
    p5 = _load_report(5)
    lift = float(p5["lift_over_bm25_title"]["ndcg@10"])
    assert lift > 0.0, f"Expected Stage-1 NDCG@10 lift over BM25 > 0, got {lift}"

    stage1_ndcg = float(p5["test_metrics_stage1"]["ndcg@10"])
    bm25_ndcg = float(p5["test_metrics_bm25_title"]["ndcg@10"])
    assert stage1_ndcg > bm25_ndcg

    cand_path = DATA_PROCESSED_DIR / "esci_stage1_candidates.parquet"
    emb_path = DATA_PROCESSED_DIR / "esci_stage1_embeddings.npz"
    assert cand_path.is_file(), f"Missing exported candidates parquet: {cand_path}"
    assert emb_path.is_file(), f"Missing exported embeddings npz: {emb_path}"

    df = pl.read_parquet(cand_path)
    with np.load(emb_path) as data:
        assert "embeddings" in data.files, f"Missing 'embeddings' array in {emb_path}"
        emb_rows = int(data["embeddings"].shape[0])
        assert data["embeddings"].ndim == 2
        assert np.all(np.isfinite(data["embeddings"]))

    assert df.height > 0
    assert df.height == emb_rows, f"Row mismatch: parquet={df.height}, embeddings={emb_rows}"
    if "n_candidates_exported" in p5:
        assert df.height == int(p5["n_candidates_exported"]), (
            f"Exported row count {df.height} != report n_candidates_exported {p5['n_candidates_exported']}"
        )


def test_semantic_phase7_fairness_identity_and_latency() -> None:
    p7 = _load_report(7)
    assert p7.get("lam1_identity_verified") is True

    base_gini = float(p7["stage1_baseline"]["brand_exposure_gini"])
    rec_gini = float(p7["recommended_operating_point"]["brand_exposure_gini"])
    assert rec_gini < base_gini, (
        f"Expected recommended brand_exposure_gini ({rec_gini:.6f}) < baseline ({base_gini:.6f})"
    )

    lat_profiles = p7.get("latency_profiles", {})
    assert len(lat_profiles) > 0, "Phase 7 missing latency_profiles"
    for name, prof in lat_profiles.items():
        vals = [
            float(prof["min_ms"]),
            float(prof["p50_ms"]),
            float(prof["p95_ms"]),
            float(prof["p99_ms"]),
            float(prof["max_ms"]),
        ]
        assert all(math.isfinite(v) and v >= 0.0 for v in vals), f"{name}: invalid latency values {vals}"
        assert vals[0] <= vals[1] <= vals[2] <= vals[3] <= vals[4], (
            f"{name}: non-monotonic percentiles min/p50/p95/p99/max = {vals}"
        )
        qps = float(prof["qps"])
        assert math.isfinite(qps) and qps > 0.0, f"{name}: invalid qps={qps}"


# Publication figure validation


@pytest.mark.parametrize("filename", EXPECTED_FIGURES)
def test_publication_figure_valid_png(filename: str) -> None:
    path = FIGURES_DIR / filename
    assert path.is_file(), f"Missing figure: {path}"
    size = path.stat().st_size
    assert size > 10_000, f"Figure {filename} unexpectedly small: {size} bytes"
    with path.open("rb") as handle:
        header = handle.read(len(PNG_MAGIC))
    assert header == PNG_MAGIC, f"Figure {filename} has invalid PNG magic bytes: {header!r}"


# Live Streamlit app tests against real artifacts


def test_streamlit_app_real_artifacts_stress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LTR_ROOT", raising=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load raised exception: {at.exception}"

    # Verify real test queries are loaded
    query_select = at.selectbox(key="selected_query")
    assert len(query_select.options) >= 100, (
        f"Expected real ESCI test queries loaded, got only {len(query_select.options)}"
    )

    # Cycle all policies across lambda in (0.0, 0.5, 1.0)
    for policy in ("MMR", "Exposure-fairness", "Hybrid"):
        at.radio(key="policy").set_value(policy).run()
        assert not at.exception, f"Exception after selecting policy={policy!r}: {at.exception}"
        for lam in (0.0, 0.5, 1.0):
            at.slider(key="lam").set_value(lam).run()
            assert not at.exception, (
                f"Exception after policy={policy!r}, lam={lam}: {at.exception}"
            )

    # Non-matching query search & reset back to ""
    at.text_input(key="query_search").set_value("zzzzzz_no_match_99999").run()
    assert not at.exception, f"Exception on non-matching search: {at.exception}"
    inspector_text = "\n".join(m.value for m in at.tabs[0].markdown)
    assert "No matching queries" in inspector_text

    at.text_input(key="query_search").set_value("").run()
    assert not at.exception, f"Exception after clearing search: {at.exception}"
    assert len(at.selectbox(key="selected_query").options) >= 100

    # Verify Benchmark reports tab renders real Phase 2, Phase 4, and Phase 7 data
    assert len(at.tabs) == 2
    assert at.tabs[1].label == "Benchmark reports"
    reports_text = "\n".join(m.value for m in at.tabs[1].markdown)
    assert "Benchmark reports not available" not in reports_text
    assert "Pointwise MSE" in reports_text, "Missing Phase 2 'Pointwise MSE' in Benchmark reports tab"
    assert "Unclipped IPS" in reports_text, "Missing Phase 4 'Unclipped IPS' in Benchmark reports tab"
    assert ("Latency" in reports_text or "latency" in reports_text) and "p99" in reports_text, (
        "Missing Phase 7 latency/p99 metrics in Benchmark reports tab"
    )
    # Also ensure Phase 2/4/7 numbers are real (not '-' placeholders for all rows)
    assert "From-scratch LambdaMART" in reports_text
    assert "LightGBM lambdarank" in reports_text
    assert "Oracle test NDCG@10:" in reports_text
    assert "0.4080" in reports_text, "Expected real Phase 4 oracle test NDCG@10 (0.4080) in reports tab"


# UI static hygiene audit on app/simulator.py


def test_app_ui_static_hygiene() -> None:
    source = APP_PATH.read_text(encoding="utf-8")

    # Zero emojis / pictographs
    emoji_re = re.compile(
        "["
        "\U0001F300-\U0001FAFF"
        "\U00002600-\U000027BF"
        "\U0001F1E6-\U0001F1FF"
        "]"
    )
    assert not emoji_re.search(source), "Found emoji/pictograph in app/simulator.py"

    # Zero purple hexes
    lower = source.lower()
    forbidden_hexes = ("#8b5cf6", "#7c3aed", "#a855f7", "#9333ea", "#6d28d9")
    for hx in forbidden_hexes:
        assert hx not in lower, f"Found forbidden purple hex {hx} in app/simulator.py"

    # Zero double exclamation marks
    assert "!!" not in source, "Found '!!' in app/simulator.py"

    # Zero TODO/TBD/FIXME placeholders
    for token in ("TODO", "TBD", "FIXME"):
        assert re.search(rf"\b{token}\b", source) is None, f"Found {token} in app/simulator.py"

    # Zero hue-rotate or linear-gradient CSS slop
    assert "hue-rotate" not in lower, "Found hue-rotate CSS in app/simulator.py"
    assert "linear-gradient" not in lower, "Found linear-gradient CSS in app/simulator.py"


# .gitignore hygiene check


def test_gitignore_hygiene() -> None:
    assert GITIGNORE_PATH.is_file(), f"Missing .gitignore at {GITIGNORE_PATH}"
    lines = [
        line.strip()
        for line in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    required_rules = (
        "data/",
        ".venv/",
        "*.parquet",
        "*.npz",
        "*.zip",
        "__pycache__/",
        ".pytest_cache/",
    )
    for rule in required_rules:
        assert rule in lines, f"Missing required .gitignore rule: {rule!r}"

    # Ensure reports/metrics_phase_*.json and figures/*.png are NOT ignored
    for phase in REPORT_PHASES:
        rel = f"reports/metrics_phase_{phase}.json"
        assert rel not in lines and "reports/" not in lines and "*.json" not in lines, (
            f".gitignore appears to ignore {rel}"
        )
    for fig in EXPECTED_FIGURES:
        rel = f"figures/{fig}"
        assert rel not in lines and "figures/" not in lines and "*.png" not in lines, (
            f".gitignore appears to ignore {rel}"
        )

    # Double-check with git check-ignore if this directory is a git repo
    if (PROJECT_ROOT / ".git").exists():
        for phase in REPORT_PHASES:
            rel = f"reports/metrics_phase_{phase}.json"
            proc = subprocess.run(
                ["git", "check-ignore", "-q", rel],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, f"git check-ignore reports {rel} as ignored (rc={proc.returncode})"
        for fig in EXPECTED_FIGURES:
            rel = f"figures/{fig}"
            proc = subprocess.run(
                ["git", "check-ignore", "-q", rel],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 1, f"git check-ignore reports {rel} as ignored (rc={proc.returncode})"
        for must_ignore in (
            "data/processed/esci_stage1_candidates.parquet",
            "data/processed/esci_stage1_embeddings.npz",
            ".venv/Scripts/pytest.exe",
            "__pycache__/foo.pyc",
            ".pytest_cache/v/cache/nodeids",
        ):
            proc = subprocess.run(
                ["git", "check-ignore", "-q", must_ignore],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"git check-ignore did NOT ignore {must_ignore} (rc={proc.returncode})"
