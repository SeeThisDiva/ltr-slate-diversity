"""Interactive Streamlit inspector for slate diversity and exposure-fairness re-ranking."""

from __future__ import annotations

import html
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from ltr.metrics import (
    brand_exposure_shares,
    exposure_gini,
    intra_list_diversity,
    ndcg_at_k,
)
from ltr.reranker import (
    MISSING_BRAND_TOKEN,
    compute_similarity_matrix,
    exposure_fairness_rerank,
    hybrid_mmr_exposure_rerank,
    mmr_rerank,
)
from ltr.utils import PROJECT_ROOT

# Graphite dark palette with a single cobalt accent matching .streamlit/config.toml
SIDEBAR_BG = "#0f0f10"
PAGE_BG = "#141415"
CARD_BG = "#19191b"
CONTROL_BG = "#232325"
HAIRLINE = "rgba(237, 237, 237, 0.08)"
GRIDLINE = "rgba(237, 237, 237, 0.06)"
TEXT_PRIMARY = "#ededed"
TEXT_SECONDARY = "#a1a1a6"
TEXT_MUTED = "#85858b"
ACCENT = "#38bdf8"
POSITIVE = "#4cc38a"
NEGATIVE = "#e5484d"

POLICY_LABELS = ("MMR", "Exposure-fairness", "Hybrid")
POLICY_KEY_MAP = {
    "MMR": "mmr",
    "Exposure-fairness": "exposure_fairness",
    "Hybrid": "hybrid",
}

REPORT_PHASES = (1, 2, 3, 4, 5, 7)

FIGURE_SPECS = (
    (
        "phase7_pareto_frontier.png",
        "Phase 7: Relevance versus brand exposure Gini and intra-list diversity",
    ),
    (
        "phase7_latency_profile.png",
        "Phase 7: Re-ranking tail latency profile for top-50 to top-10",
    ),
    (
        "phase2_lambdamart_benchmark.png",
        "Phase 2: LambdaMART vs pointwise MSE and LightGBM on MSLR-WEB10K",
    ),
    (
        "phase3_click_position_bias.png",
        "Phase 3: Position-based model click share by logged rank",
    ),
    (
        "phase4_ips_debiasing_curves.png",
        "Phase 4: IPS debiasing lift and clipping sweep across position bias",
    ),
)

GRADE_LABELS = {
    "E": ("Exact", "grade-exact"),
    "S": ("Substitute", "grade-substitute"),
    "C": ("Complement", "grade-complement"),
    "I": ("Irrelevant", "grade-irrelevant"),
}
REL_TO_LABEL = {3: "E", 2: "S", 1: "C", 0: "I"}

LATENCY_LABELS = {
    "mmr_precomputed_sim": "MMR (cached sim)",
    "mmr_with_sim_compute": "MMR (on-the-fly sim)",
    "exposure_fairness": "Exposure-fairness",
    "hybrid_with_sim_compute": "Hybrid (on-the-fly sim)",
}


def _get_root() -> Path:
    env_root = os.environ.get("LTR_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return PROJECT_ROOT


def _file_sig(path: Path) -> tuple[int, int] | None:
    if not path.is_file():
        return None
    stat = path.stat()
    return (int(stat.st_mtime_ns), int(stat.st_size))


def _display_brand(raw: Any) -> str:
    if raw is None:
        return "Unbranded"
    if isinstance(raw, (float, np.floating)) and math.isnan(float(raw)):
        return "Unbranded"
    text = str(raw).strip()
    if text == "" or text == MISSING_BRAND_TOKEN:
        return "Unbranded"
    return text


def _grade_badge(esci_label: Any, relevance: float) -> tuple[str, str]:
    code = str(esci_label).strip().upper() if esci_label is not None else ""
    if code not in GRADE_LABELS:
        rel_int = int(round(float(relevance))) if math.isfinite(float(relevance)) else 0
        code = REL_TO_LABEL.get(rel_int, "I")
    return GRADE_LABELS[code]


def _format_latency_ms(val_ms: float) -> str:
    if val_ms < 0.10:
        return f"{val_ms:.3f} ms"
    return f"{val_ms:.2f} ms"


def _format_delta(delta: float, decimals: int = 3, suffix: str = " vs Stage-1") -> tuple[str, str]:
    threshold = 0.5 * (10.0 ** (-decimals))
    if abs(delta) < threshold:
        return f"{0.0:.{decimals}f}{suffix}", "delta-flat"
    if delta > 0.0:
        return f"+{delta:.{decimals}f}{suffix}", "delta-pos"
    return f"{delta:.{decimals}f}{suffix}", "delta-neg"


def _format_int_delta(delta: int, suffix: str = " vs Stage-1") -> tuple[str, str]:
    if delta == 0:
        return f"0{suffix}", "delta-flat"
    if delta > 0:
        return f"+{delta}{suffix}", "delta-pos"
    return f"{delta}{suffix}", "delta-neg"


def _inject_styles() -> None:
    css = (
        "@import url('https://fonts.googleapis.com/css2?"
        "family=IBM+Plex+Mono:wght@400;500&"
        "family=IBM+Plex+Sans:wght@400;500;600&display=swap');"
        ":root {"
        f"--bg-sidebar: {SIDEBAR_BG};"
        f"--bg-page: {PAGE_BG};"
        f"--bg-card: {CARD_BG};"
        f"--bg-control: {CONTROL_BG};"
        f"--hairline: {HAIRLINE};"
        f"--text-primary: {TEXT_PRIMARY};"
        f"--text-secondary: {TEXT_SECONDARY};"
        f"--text-muted: {TEXT_MUTED};"
        f"--accent: {ACCENT};"
        f"--positive: {POSITIVE};"
        f"--negative: {NEGATIVE};"
        "--font-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;"
        "--font-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;"
        "}"
        "html, body, [class*='st-'], .stApp {"
        "font-family: var(--font-sans);"
        "color: var(--text-primary);"
        "background-color: var(--bg-page);"
        "}"
        "#MainMenu, footer, [data-testid='stDecoration'] {visibility: hidden; height: 0;}"
        "[data-testid='stHeader'] {background: transparent; height: 2.5rem;}"
        "[data-testid='stAppViewContainer'] {background-color: var(--bg-page);}"
        ".block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1360px;}"
        "[data-testid='stSidebar'] {"
        "background-color: var(--bg-sidebar);"
        "border-right: 1px solid var(--hairline);"
        "}"
        "[data-testid='stSidebar'] .block-container {padding-top: 1.5rem;}"
        ".sidebar-heading {"
        "font-size: 0.75rem; font-weight: 500; color: var(--text-muted);"
        "margin: 0 0 12px 0; letter-spacing: 0;"
        "}"
        ".sidebar-divider {height: 1px; background: var(--hairline); margin: 16px 0;}"
        ".sidebar-note {"
        "font-size: 0.75rem; color: var(--text-muted); line-height: 1.45; margin-top: 4px;"
        "}"
        ".sidebar-meta {"
        "background: var(--bg-card); border: 1px solid var(--hairline); border-radius: 8px;"
        "padding: 12px; margin-top: 16px;"
        "}"
        ".sidebar-meta-row {"
        "display: flex; justify-content: space-between; align-items: baseline;"
        "font-size: 0.75rem; padding: 3px 0;"
        "}"
        ".sidebar-meta-key {color: var(--text-muted);}"
        ".sidebar-meta-val {"
        "color: var(--text-primary); font-family: var(--font-mono);"
        "font-variant-numeric: tabular-nums; font-weight: 500;"
        "}"
        "[data-testid='stSidebar'] input, "
        "[data-testid='stSidebar'] [data-baseweb='select'] > div {"
        "background-color: var(--bg-control) !important;"
        "border: 1px solid var(--hairline) !important;"
        "border-radius: 8px !important;"
        "font-size: 0.875rem;"
        "}"
        "[data-testid='stTabs'] [role='tablist'] {"
        "gap: 20px; border-bottom: 1px solid var(--hairline); margin-bottom: 20px;"
        "}"
        "[data-testid='stTabs'] button[role='tab'] {"
        "font-family: var(--font-sans); font-size: 0.875rem; font-weight: 500;"
        "color: var(--text-secondary); padding: 8px 2px 10px 2px; border: none;"
        "background: transparent;"
        "}"
        "[data-testid='stTabs'] button[role='tab'][aria-selected='true'] {"
        "color: var(--text-primary);"
        "}"
        "[data-testid='stTabs'] [data-baseweb='tab-highlight'] {"
        "background-color: var(--accent) !important; height: 2px;"
        "}"
        "[data-testid='stVerticalBlockBorderWrapper'] {"
        "background-color: var(--bg-card);"
        "border: 1px solid var(--hairline) !important;"
        "border-radius: 12px !important;"
        "padding: 16px 20px;"
        "}"
        ".page-header {margin-bottom: 20px;}"
        ".page-title {"
        "font-size: 1.5rem; font-weight: 500; color: var(--text-primary);"
        "letter-spacing: -0.02em; line-height: 1.25; margin: 0;"
        "}"
        ".page-subtitle {"
        "font-size: 0.875rem; font-weight: 400; color: var(--text-secondary);"
        "margin: 4px 0 0 0; line-height: 1.45;"
        "}"
        ".stat-grid {"
        "display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));"
        "gap: 12px; margin-bottom: 16px;"
        "}"
        "@media (max-width: 900px) {"
        ".stat-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}"
        "}"
        ".stat-card {"
        "background: var(--bg-card); border: 1px solid var(--hairline);"
        "border-radius: 12px; padding: 16px;"
        "}"
        ".stat-label {"
        "font-size: 0.75rem; font-weight: 400; color: var(--text-secondary);"
        "margin-bottom: 8px;"
        "}"
        ".stat-value {"
        "font-family: var(--font-mono); font-size: 1.375rem; font-weight: 500;"
        "color: var(--text-primary); font-variant-numeric: tabular-nums;"
        "line-height: 1.2; letter-spacing: -0.02em;"
        "}"
        ".stat-denom {font-size: 0.95rem; color: var(--text-muted); font-weight: 400;}"
        ".stat-delta {"
        "font-family: var(--font-mono); font-size: 0.75rem; font-weight: 400;"
        "font-variant-numeric: tabular-nums; margin-top: 8px;"
        "}"
        ".delta-pos {color: var(--positive);}"
        ".delta-neg {color: var(--negative);}"
        ".delta-flat {color: var(--text-muted);}"
        ".card-header {"
        "display: flex; justify-content: space-between; align-items: baseline;"
        "gap: 12px; margin-bottom: 8px;"
        "}"
        ".card-title {"
        "font-size: 0.9375rem; font-weight: 500; color: var(--text-primary); margin: 0;"
        "}"
        ".card-meta {"
        "font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-muted);"
        "font-variant-numeric: tabular-nums; white-space: nowrap;"
        "}"
        ".card-sub {"
        "font-size: 0.8125rem; color: var(--text-secondary); margin: 0 0 12px 0;"
        "}"
        ".brand-list {"
        "display: flex; flex-direction: column; gap: 10px;"
        "max-height: 360px; overflow-y: auto; padding-right: 4px;"
        "}"
        ".brand-row {display: flex; flex-direction: column; gap: 4px;}"
        ".brand-row-top {"
        "display: flex; justify-content: space-between; align-items: baseline; gap: 8px;"
        "font-size: 0.8125rem;"
        "}"
        ".brand-name {"
        "color: var(--text-primary); font-weight: 400;"
        "overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"
        "}"
        ".brand-stats {"
        "display: flex; gap: 8px; flex-shrink: 0; font-family: var(--font-mono);"
        "font-size: 0.75rem; font-variant-numeric: tabular-nums;"
        "}"
        ".brand-count {color: var(--text-muted);}"
        ".brand-share {color: var(--text-primary); font-weight: 500; min-width: 44px; text-align: right;}"
        ".brand-track {"
        "width: 100%; height: 4px; border-radius: 2px;"
        "background: rgba(237, 237, 237, 0.08); overflow: hidden;"
        "}"
        ".brand-fill {height: 100%; border-radius: 2px;}"
        ".table-wrap {"
        "background: var(--bg-card); border: 1px solid var(--hairline);"
        "border-radius: 12px; overflow-x: auto;"
        "}"
        ".data-table {"
        "width: 100%; border-collapse: collapse; font-size: 0.8125rem;"
        "}"
        ".data-table th {"
        "text-align: left; font-weight: 500; font-size: 0.75rem;"
        "color: var(--text-muted); padding: 10px 14px;"
        "border-bottom: 1px solid var(--hairline); white-space: nowrap;"
        "}"
        ".data-table td {"
        "padding: 10px 14px; border-bottom: 1px solid rgba(237, 237, 237, 0.05);"
        "color: var(--text-primary); vertical-align: middle;"
        "}"
        ".data-table tr:last-child td {border-bottom: none;}"
        ".data-table tbody tr:hover {background: rgba(237, 237, 237, 0.025);}"
        ".col-num {text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums;}"
        ".col-mono {font-family: var(--font-mono); font-variant-numeric: tabular-nums;}"
        ".col-center {text-align: center;}"
        ".cell-brand {"
        "max-width: 168px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"
        "color: var(--text-secondary);"
        "}"
        ".cell-title {min-width: 260px; line-height: 1.4;}"
        ".cell-color {color: var(--text-muted); font-size: 0.75rem; margin-left: 6px;}"
        ".grade-pill {"
        "display: inline-block; padding: 2px 8px; border-radius: 6px;"
        "font-size: 0.75rem; font-weight: 500; line-height: 1.35; white-space: nowrap;"
        "border: 1px solid transparent;"
        "}"
        ".grade-exact {"
        "color: #4cc38a; background: rgba(76, 195, 138, 0.10);"
        "border-color: rgba(76, 195, 138, 0.20);"
        "}"
        ".grade-substitute {"
        "color: #38bdf8; background: rgba(56, 189, 248, 0.10);"
        "border-color: rgba(56, 189, 248, 0.20);"
        "}"
        ".grade-complement {"
        "color: #a1a1a6; background: rgba(161, 161, 166, 0.10);"
        "border-color: rgba(161, 161, 166, 0.18);"
        "}"
        ".grade-irrelevant {"
        "color: #e5484d; background: rgba(229, 72, 77, 0.10);"
        "border-color: rgba(229, 72, 77, 0.20);"
        "}"
        ".empty-card {"
        "background: var(--bg-card); border: 1px solid var(--hairline);"
        "border-radius: 12px; padding: 24px; margin: 4px 0 16px 0;"
        "}"
        ".empty-title {"
        "font-size: 0.9375rem; font-weight: 500; color: var(--text-primary); margin: 0 0 6px 0;"
        "}"
        ".empty-body {"
        "font-size: 0.875rem; color: var(--text-secondary); margin: 0 0 12px 0; line-height: 1.5;"
        "}"
        ".empty-cmd {"
        "display: inline-block; font-family: var(--font-mono); font-size: 0.8125rem;"
        "color: var(--text-primary); background: var(--bg-control);"
        "border: 1px solid var(--hairline); border-radius: 8px; padding: 6px 10px;"
        "}"
        ".table-footnote {"
        "font-size: 0.75rem; color: var(--text-muted); margin-top: 8px; line-height: 1.4;"
        "}"
        ".section-gap {height: 16px;}"
        ".mini-grid {"
        "display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));"
        "gap: 12px; margin-bottom: 16px;"
        "}"
        "@media (max-width: 900px) {"
        ".mini-grid {grid-template-columns: 1fr;}"
        "}"
        ".mini-card {"
        "background: var(--bg-card); border: 1px solid var(--hairline);"
        "border-radius: 12px; padding: 16px;"
        "}"
        ".mini-row {"
        "display: flex; justify-content: space-between; align-items: baseline;"
        "font-size: 0.8125rem; padding: 4px 0;"
        "}"
        ".mini-key {color: var(--text-secondary);}"
        ".mini-val {"
        "color: var(--text-primary); font-family: var(--font-mono);"
        "font-variant-numeric: tabular-nums; font-weight: 500;"
        "}"
    )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _load_stage1_pool(
    cand_path_str: str,
    emb_path_str: str,
    cand_sig: tuple[int, int],
    emb_sig: tuple[int, int],
) -> dict[str, Any]:
    del cand_sig, emb_sig
    df = pl.read_parquet(cand_path_str)
    with np.load(emb_path_str) as emb_data:
        embeddings = np.asarray(emb_data["embeddings"], dtype=np.float32)

    if df.height != embeddings.shape[0]:
        raise ValueError(
            f"Candidate rows ({df.height}) do not match embedding rows ({embeddings.shape[0]})"
        )

    row_idx = np.arange(df.height, dtype=np.int64)
    df_sorted = df.with_columns(pl.Series("_row_idx", row_idx)).sort(
        ["query_id", "stage1_rank"], descending=[False, False]
    )

    qids = df_sorted["query_id"].to_numpy()
    orig_idx = df_sorted["_row_idx"].to_numpy()
    aligned_embeddings = np.ascontiguousarray(embeddings[orig_idx], dtype=np.float32)

    queries_col = df_sorted["query"].to_list()
    titles_col = (
        df_sorted["product_title"].to_list()
        if "product_title" in df_sorted.columns
        else [""] * df_sorted.height
    )
    brands_raw = (
        df_sorted["product_brand"].to_list()
        if "product_brand" in df_sorted.columns
        else [MISSING_BRAND_TOKEN] * df_sorted.height
    )
    colors_col = (
        df_sorted["product_color"].to_list()
        if "product_color" in df_sorted.columns
        else [None] * df_sorted.height
    )
    labels_col = (
        df_sorted["esci_label"].to_list()
        if "esci_label" in df_sorted.columns
        else [None] * df_sorted.height
    )
    product_ids_col = (
        df_sorted["product_id"].to_list()
        if "product_id" in df_sorted.columns
        else [str(i) for i in range(df_sorted.height)]
    )
    scores_all = df_sorted["stage1_score"].to_numpy().astype(np.float64, copy=False)
    rels_all = df_sorted["relevance"].to_numpy().astype(np.float64, copy=False)
    ranks_all = df_sorted["stage1_rank"].to_numpy().astype(np.int64, copy=False)

    brands_norm = [
        MISSING_BRAND_TOKEN
        if b is None or (isinstance(b, float) and math.isnan(b)) or str(b).strip() == ""
        else str(b).strip()
        for b in brands_raw
    ]

    if df_sorted.height == 0:
        return {"queries": [], "catalog_brands": 0, "n_rows": 0}

    boundaries = np.flatnonzero(qids[1:] != qids[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(qids)]))

    query_text_counts: dict[str, int] = {}
    raw_entries: list[dict[str, Any]] = []
    for s, e in zip(starts, ends):
        si, ei = int(s), int(e)
        q_text = str(queries_col[si])
        query_text_counts[q_text] = query_text_counts.get(q_text, 0) + 1
        qid_val = qids[si].item() if hasattr(qids[si], "item") else qids[si]
        raw_entries.append(
            {
                "query_id": qid_val,
                "query": q_text,
                "start": si,
                "end": ei,
                "scores": scores_all[si:ei],
                "relevance": rels_all[si:ei],
                "stage1_rank": ranks_all[si:ei],
                "brands": brands_norm[si:ei],
                "titles": [str(t) if t is not None else "" for t in titles_col[si:ei]],
                "colors": [
                    "" if c is None or (isinstance(c, float) and math.isnan(c)) else str(c).strip()
                    for c in colors_col[si:ei]
                ],
                "esci_labels": labels_col[si:ei],
                "product_ids": [str(p) for p in product_ids_col[si:ei]],
            }
        )

    for entry in raw_entries:
        q_text = entry["query"]
        if query_text_counts[q_text] > 1:
            entry["display_label"] = f"{q_text} (#{entry['query_id']})"
        else:
            entry["display_label"] = q_text

    raw_entries.sort(key=lambda item: (item["query"].lower(), str(item["query_id"])))
    return {
        "queries": raw_entries,
        "embeddings": aligned_embeddings,
        "catalog_brands": len(set(brands_norm)),
        "n_rows": int(df_sorted.height),
    }


@st.cache_data(show_spinner=False)
def _load_json_report(path_str: str, sig: tuple[int, int]) -> dict[str, Any]:
    del sig
    with Path(path_str).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _load_all_reports(root: Path) -> dict[int, dict[str, Any] | None]:
    reports_dir = root / "reports"
    loaded: dict[int, dict[str, Any] | None] = {}
    for phase in REPORT_PHASES:
        path = reports_dir / f"metrics_phase_{phase}.json"
        sig = _file_sig(path)
        if sig is None:
            loaded[phase] = None
        else:
            try:
                loaded[phase] = _load_json_report(str(path), sig)
            except (OSError, json.JSONDecodeError, ValueError):
                loaded[phase] = None
    return loaded


@st.cache_data(show_spinner=False)
def _cached_sim_matrix(
    emb_path_str: str,
    emb_sig: tuple[int, int],
    query_id_str: str,
    emb_q: np.ndarray,
) -> np.ndarray:
    del emb_path_str, emb_sig, query_id_str
    return compute_similarity_matrix(emb_q, clip_min=0.0, clip_max=1.0)


def _run_policy(
    policy_label: str,
    scores: np.ndarray,
    brands: list[str],
    sim_matrix: np.ndarray,
    slate_k: int,
    lam: float,
    alpha: float,
) -> np.ndarray:
    if policy_label == "MMR":
        return mmr_rerank(scores, sim_matrix=sim_matrix, slate_k=slate_k, lam=lam)
    if policy_label == "Exposure-fairness":
        return exposure_fairness_rerank(
            scores,
            brands=brands,
            slate_k=slate_k,
            lam=lam,
            missing_brand_token=MISSING_BRAND_TOKEN,
        )
    return hybrid_mmr_exposure_rerank(
        scores,
        brands=brands,
        sim_matrix=sim_matrix,
        slate_k=slate_k,
        lam=lam,
        alpha=alpha,
        missing_brand_token=MISSING_BRAND_TOKEN,
    )


def _measure_warm_latency_ms(
    policy_label: str,
    scores: np.ndarray,
    brands: list[str],
    sim_matrix: np.ndarray,
    slate_k: int,
    lam: float,
    alpha: float,
    repeats: int = 5,
) -> tuple[np.ndarray, float]:
    # One warmup call before timing repeats for consistent warm cache behavior
    idx = _run_policy(policy_label, scores, brands, sim_matrix, slate_k, lam, alpha)
    timings_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        idx = _run_policy(policy_label, scores, brands, sim_matrix, slate_k, lam, alpha)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    return idx, float(np.median(timings_ms))


def _evaluate_slate(
    idx: np.ndarray,
    relevance: np.ndarray,
    brands: list[str],
    sim_matrix: np.ndarray,
    slate_k: int,
) -> dict[str, Any]:
    n = len(relevance)
    k_eff = len(idx)
    if n == 0 or k_eff == 0:
        return {
            "ndcg": 0.0,
            "ild": 0.0,
            "unique_brands": 0,
            "shares": {},
            "gini": 0.0,
            "slate_brands": [],
        }

    # Score selected slate in strict rank order against full Stage-1 pool IDCG
    synthetic_scores = np.full(n, -1e9, dtype=np.float64)
    synthetic_scores[idx] = np.arange(k_eff, 0, -1, dtype=np.float64)
    ndcg_val = ndcg_at_k(relevance, synthetic_scores, k=slate_k, ignore_ties=True)

    slate_sim = sim_matrix[np.ix_(idx, idx)]
    ild_val = intra_list_diversity(slate_sim, is_similarity_matrix=True)
    slate_brands = [brands[int(i)] for i in idx]
    shares = brand_exposure_shares([slate_brands], attention_fn="log")
    unique_in_slate = len({_display_brand(b) for b in slate_brands})
    gini_val = exposure_gini([slate_brands], all_brands=set(slate_brands), attention_fn="log")

    return {
        "ndcg": float(ndcg_val),
        "ild": float(ild_val),
        "unique_brands": int(unique_in_slate),
        "shares": shares,
        "gini": float(gini_val),
        "slate_brands": slate_brands,
    }


def _render_empty_card(title: str, body: str, command: str | None = None) -> None:
    cmd_html = f'<div class="empty-cmd">{html.escape(command)}</div>' if command else ""
    markup = (
        '<div class="empty-card">'
        f'<div class="empty-title">{html.escape(title)}</div>'
        f'<div class="empty-body">{html.escape(body)}</div>'
        f"{cmd_html}"
        "</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def _render_stat_cards(
    slate_k: int,
    k_eff: int,
    active_metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    latency_ms: float,
) -> None:
    ndcg_d, ndcg_cls = _format_delta(active_metrics["ndcg"] - base_metrics["ndcg"], decimals=3)
    ild_d, ild_cls = _format_delta(active_metrics["ild"] - base_metrics["ild"], decimals=3)
    brand_d, brand_cls = _format_int_delta(
        active_metrics["unique_brands"] - base_metrics["unique_brands"]
    )
    lat_str = _format_latency_ms(latency_ms)

    markup = (
        '<div class="stat-grid">'
        '<div class="stat-card">'
        f'<div class="stat-label">NDCG@{slate_k}</div>'
        f'<div class="stat-value">{active_metrics["ndcg"]:.4f}</div>'
        f'<div class="stat-delta {ndcg_cls}">{html.escape(ndcg_d)}</div>'
        "</div>"
        '<div class="stat-card">'
        '<div class="stat-label">Intra-list diversity</div>'
        f'<div class="stat-value">{active_metrics["ild"]:.4f}</div>'
        f'<div class="stat-delta {ild_cls}">{html.escape(ild_d)}</div>'
        "</div>"
        '<div class="stat-card">'
        '<div class="stat-label">Unique brands</div>'
        f'<div class="stat-value">{active_metrics["unique_brands"]}'
        f'<span class="stat-denom"> / {k_eff}</span></div>'
        f'<div class="stat-delta {brand_cls}">{html.escape(brand_d)}</div>'
        "</div>"
        '<div class="stat-card">'
        '<div class="stat-label">Re-rank latency</div>'
        f'<div class="stat-value">{html.escape(lat_str)}</div>'
        '<div class="stat-delta delta-flat">median of 5 warm runs</div>'
        "</div>"
        "</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def _build_pareto_figure(
    phase7: dict[str, Any],
    active_policy_label: str,
    active_lam: float,
    x_mode: str,
) -> tuple[go.Figure | None, str]:
    sweep = phase7.get("sweep_results", [])
    stage1 = phase7.get("stage1_baseline", {})
    if not sweep:
        return None, ""

    use_gini = x_mode == "Exposure Gini"
    x_key = "brand_exposure_gini" if use_gini else "mean_ild"
    x_title = "Brand exposure Gini (lower is fairer)" if use_gini else "Mean intra-list diversity (higher is more diverse)"

    series_style = [
        ("mmr", "MMR", "#a1a1a6", "circle", "solid"),
        ("exposure_fairness", "Exposure-fairness", "#ededed", "square", "solid"),
        ("hybrid", "Hybrid", "#4cc38a", "diamond", "solid"),
    ]

    fig = go.Figure()
    for policy_key, label, color, symbol, dash in series_style:
        pts = sorted(
            [r for r in sweep if r.get("policy") == policy_key],
            key=lambda item: float(item.get("lambda", 0.0)),
        )
        if not pts:
            continue
        x_vals = [float(p.get(x_key, 0.0)) for p in pts]
        y_vals = [float(p.get("ndcg@10", 0.0)) for p in pts]
        custom = [
            [
                float(p.get("lambda", 0.0)),
                float(p.get("brand_exposure_gini", 0.0)),
                float(p.get("mean_ild", 0.0)),
                float(p.get("mean_unique_brands_per_slate", 0.0)),
            ]
            for p in pts
        ]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=1.8, dash=dash),
                marker=dict(color=color, size=6.5, symbol=symbol, line=dict(width=0)),
                customdata=custom,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "lambda: %{customdata[0]:.2f}<br>"
                    "NDCG@10: %{y:.4f}<br>"
                    "Exposure Gini: %{customdata[1]:.4f}<br>"
                    "Mean ILD: %{customdata[2]:.4f}<br>"
                    "Brands/slate: %{customdata[3]:.2f}"
                    "<extra></extra>"
                ),
            )
        )

    if stage1:
        fig.add_trace(
            go.Scatter(
                x=[float(stage1.get(x_key, 0.0))],
                y=[float(stage1.get("ndcg@10", 0.0))],
                mode="markers",
                name="Stage-1",
                marker=dict(color=NEGATIVE, size=9, symbol="x", line=dict(width=1.5, color=NEGATIVE)),
                customdata=[[
                    float(stage1.get("brand_exposure_gini", 0.0)),
                    float(stage1.get("mean_ild", 0.0)),
                ]],
                hovertemplate=(
                    "<b>Stage-1 (lambda 1.00)</b><br>"
                    "NDCG@10: %{y:.4f}<br>"
                    "Exposure Gini: %{customdata[0]:.4f}<br>"
                    "Mean ILD: %{customdata[1]:.4f}"
                    "<extra></extra>"
                ),
            )
        )

    active_key = POLICY_KEY_MAP.get(active_policy_label, "mmr")
    policy_pts = [r for r in sweep if r.get("policy") == active_key]
    active_note = ""
    if policy_pts:
        nearest = min(policy_pts, key=lambda r: abs(float(r.get("lambda", 0.0)) - active_lam))
        near_lam = float(nearest.get("lambda", active_lam))
        is_exact = abs(near_lam - active_lam) < 1e-6
        active_note = (
            f"Highlighted: {active_policy_label} at lambda {near_lam:.2f}"
            if is_exact
            else f"Nearest sweep point: {active_policy_label} at lambda {near_lam:.2f} (slider {active_lam:.2f})"
        )
        fig.add_trace(
            go.Scatter(
                x=[float(nearest.get(x_key, 0.0))],
                y=[float(nearest.get("ndcg@10", 0.0))],
                mode="markers",
                name="Active",
                marker=dict(
                    color=ACCENT,
                    size=13,
                    symbol="circle",
                    line=dict(color=TEXT_PRIMARY, width=1.8),
                ),
                customdata=[[
                    near_lam,
                    float(nearest.get("brand_exposure_gini", 0.0)),
                    float(nearest.get("mean_ild", 0.0)),
                ]],
                hovertemplate=(
                    f"<b>Active: {active_policy_label}</b><br>"
                    "lambda: %{customdata[0]:.2f}<br>"
                    "NDCG@10: %{y:.4f}<br>"
                    "Exposure Gini: %{customdata[1]:.4f}<br>"
                    "Mean ILD: %{customdata[2]:.4f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(family="IBM Plex Sans, -apple-system, sans-serif", size=12, color=TEXT_SECONDARY),
        margin=dict(l=48, r=16, t=42, b=46),
        height=328,
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=TEXT_SECONDARY),
            itemclick="toggleothers",
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11.5, color=TEXT_SECONDARY)),
            gridcolor=GRIDLINE,
            zeroline=False,
            showline=True,
            linecolor=HAIRLINE,
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=TEXT_MUTED),
        ),
        yaxis=dict(
            title=dict(text="NDCG@10 (higher is better)", font=dict(size=11.5, color=TEXT_SECONDARY)),
            gridcolor=GRIDLINE,
            zeroline=False,
            showline=True,
            linecolor=HAIRLINE,
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=TEXT_MUTED),
        ),
        hoverlabel=dict(
            bgcolor=CONTROL_BG,
            bordercolor=HAIRLINE,
            font=dict(family="IBM Plex Mono, monospace", size=11.5, color=TEXT_PRIMARY),
        ),
    )
    return fig, active_note


def _render_pareto_card(
    phase7: dict[str, Any] | None,
    active_policy_label: str,
    active_lam: float,
) -> None:
    with st.container(border=True):
        top_left, top_right = st.columns([3, 2], vertical_alignment="center")
        with top_left:
            st.markdown(
                '<div class="card-title">Pareto frontier</div>',
                unsafe_allow_html=True,
            )
        with top_right:
            x_mode = st.radio(
                "Pareto x-axis",
                options=["Exposure Gini", "Intra-list diversity"],
                index=0,
                horizontal=True,
                label_visibility="collapsed",
                key="pareto_axis",
            )

        if not phase7 or not phase7.get("sweep_results"):
            st.markdown(
                '<div class="card-sub">NDCG@10 sweep across diversity and fairness policies</div>'
                '<div class="empty-body" style="margin-top: 24px;">'
                "Phase 7 sweep report is not available yet"
                "</div>"
                '<div class="empty-cmd">python -m ltr.cli phase7</div>',
                unsafe_allow_html=True,
            )
            return

        fig, active_note = _build_pareto_figure(phase7, active_policy_label, active_lam, x_mode)
        if active_note:
            st.markdown(
                f'<div class="card-sub">{html.escape(active_note)}</div>',
                unsafe_allow_html=True,
            )
        if fig is not None:
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displayModeBar": False},
            )


def _render_brand_exposure_card(metrics: dict[str, Any]) -> None:
    shares: dict[str, float] = metrics["shares"]
    slate_brands: list[str] = metrics["slate_brands"]
    gini = metrics["gini"]

    counts: dict[str, int] = {}
    for raw_b in slate_brands:
        label = _display_brand(raw_b)
        counts[label] = counts.get(label, 0) + 1

    # Merge shares keyed by raw token into display labels in case missing tokens match
    display_shares: dict[str, float] = {}
    for raw_b, share in shares.items():
        label = _display_brand(raw_b)
        display_shares[label] = display_shares.get(label, 0.0) + float(share)
    ordered = sorted(display_shares.items(), key=lambda kv: (-kv[1], kv[0]))

    max_share = ordered[0][1] if ordered else 1.0
    rows_html: list[str] = []
    for idx, (brand_label, share) in enumerate(ordered):
        width_pct = max(2.0, min(100.0, 100.0 * share / max(max_share, 1e-12)))
        bar_color = ACCENT if idx == 0 else "#71717a"
        esc_brand = html.escape(brand_label)
        cnt = counts.get(brand_label, 1)
        rows_html.append(
            '<div class="brand-row">'
            '<div class="brand-row-top">'
            f'<span class="brand-name" title="{esc_brand}">{esc_brand}</span>'
            '<span class="brand-stats">'
            f'<span class="brand-count">{cnt}x</span>'
            f'<span class="brand-share">{100.0 * share:.1f}%</span>'
            "</span>"
            "</div>"
            '<div class="brand-track">'
            f'<div class="brand-fill" style="width: {width_pct:.1f}%; background: {bar_color};"></div>'
            "</div>"
            "</div>"
        )

    body = "".join(rows_html) if rows_html else '<div class="card-sub">No items in slate</div>'
    with st.container(border=True):
        markup = (
            '<div class="card-header">'
            '<div class="card-title">Brand exposure share</div>'
            f'<div class="card-meta">Gini {gini:.3f}</div>'
            "</div>"
            '<div class="card-sub">Attention weight v(r) = 1 / log2(r + 1)</div>'
            f'<div class="brand-list">{body}</div>'
        )
        st.markdown(markup, unsafe_allow_html=True)


def _render_slate_table(
    query_entry: dict[str, Any],
    selected_idx: np.ndarray,
    slate_k: int,
) -> None:
    scores = query_entry["scores"]
    ranks = query_entry["stage1_rank"]
    brands = query_entry["brands"]
    titles = query_entry["titles"]
    colors = query_entry["colors"]
    esci_labels = query_entry["esci_labels"]
    rels = query_entry["relevance"]
    n_candidates = len(scores)
    esc_query = html.escape(query_entry["query"])

    header_markup = (
        '<div class="section-gap"></div>'
        '<div class="card-header">'
        f'<div class="card-title">Re-ranked top-{min(slate_k, len(selected_idx))} slate</div>'
        f'<div class="card-meta">Query: &quot;{esc_query}&quot; | {n_candidates} candidates</div>'
        "</div>"
    )
    st.markdown(header_markup, unsafe_allow_html=True)

    rows: list[str] = []
    for new_rank, raw_i in enumerate(selected_idx, start=1):
        i = int(raw_i)
        s1_rank = int(ranks[i])
        shift = s1_rank - new_rank
        if shift > 0:
            shift_str, shift_cls = f"+{shift}", "delta-pos"
        elif shift < 0:
            shift_str, shift_cls = f"{shift}", "delta-neg"
        else:
            shift_str, shift_cls = "0", "delta-flat"

        grade_text, grade_cls = _grade_badge(esci_labels[i], float(rels[i]))
        brand_text = _display_brand(brands[i])
        esc_brand = html.escape(brand_text)
        esc_title = html.escape(titles[i] or "Untitled product")
        color_val = colors[i]
        color_html = f'<span class="cell-color">{html.escape(color_val)}</span>' if color_val else ""

        rows.append(
            "<tr>"
            f'<td class="col-mono col-center">{new_rank}</td>'
            f'<td class="col-mono col-center {shift_cls}" title="Stage-1 rank {s1_rank}">{shift_str}</td>'
            f'<td><span class="grade-pill {grade_cls}">{html.escape(grade_text)}</span></td>'
            f'<td class="cell-brand" title="{esc_brand}">{esc_brand}</td>'
            f'<td class="col-num">{float(scores[i]):.3f}</td>'
            f'<td class="cell-title">{esc_title}{color_html}</td>'
            "</tr>"
        )

    table_html = (
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        '<th class="col-center">Rank</th>'
        '<th class="col-center">Shift</th>'
        "<th>Grade</th>"
        "<th>Brand</th>"
        '<th class="col-num">Stage-1 score</th>'
        "<th>Product title</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table>"
        "</div>"
        '<div class="table-footnote">'
        "Positive shift means an item moved up relative to Stage-1 order; hover any shift for its original rank"
        "</div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_html_table(
    title: str,
    meta: str,
    columns: list[tuple[str, str]],
    rows: list[list[tuple[str, str]]],
    footnote: str = "",
) -> None:
    ths = "".join(
        f'<th class="{cls}">{html.escape(label)}</th>' for label, cls in columns
    )
    body_rows: list[str] = []
    for row in rows:
        tds = "".join(f'<td class="{cls}">{val}</td>' for val, cls in row)
        body_rows.append(f"<tr>{tds}</tr>")
    foot_html = f'<div class="table-footnote">{html.escape(footnote)}</div>' if footnote else ""
    markup = (
        '<div class="card-header">'
        f'<div class="card-title">{html.escape(title)}</div>'
        f'<div class="card-meta">{html.escape(meta)}</div>'
        "</div>"
        '<div class="table-wrap">'
        '<table class="data-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f'<tbody>{"".join(body_rows)}</tbody>'
        "</table>"
        "</div>"
        f"{foot_html}"
        '<div class="section-gap"></div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def _fmt_float(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "-"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(num):
        return "-"
    return f"{num:.{decimals}f}"


def _render_phase_summaries(reports: dict[int, dict[str, Any] | None]) -> None:
    cards: list[str] = []

    p1 = reports.get(1)
    if p1:
        sk = p1.get("sklearn_ndcg_verification", {})
        leak_ok = "Pass" if p1.get("zero_query_leakage") else "Fail"
        leak_cls = "delta-pos" if p1.get("zero_query_leakage") else "delta-neg"
        exp_err = sk.get("max_abs_error_exponential")
        exp_str = f"{float(exp_err):.2e}" if isinstance(exp_err, (int, float)) else "-"
        cards.append(
            '<div class="mini-card">'
            '<div class="card-title" style="margin-bottom: 10px;">Phase 1 verification</div>'
            f'<div class="mini-row"><span class="mini-key">Query leakage check</span><span class="mini-val {leak_cls}">{leak_ok}</span></div>'
            f'<div class="mini-row"><span class="mini-key">Max NDCG error vs sklearn</span><span class="mini-val">{html.escape(exp_str)}</span></div>'
            f'<div class="mini-row"><span class="mini-key">Peak RSS</span><span class="mini-val">{_fmt_float(p1.get("peak_ram_gb"), 3)} GiB</span></div>'
            "</div>"
        )

    p3 = reports.get(3)
    p3_etas = (p3.get("eta_results") or p3.get("by_eta")) if p3 else None
    if p3_etas:
        eta_rows: list[str] = []
        for eta_key, info in sorted(p3_etas.items(), key=lambda kv: float(kv[0])):
            stats = info.get("stats", info) if isinstance(info, dict) else {}
            pct_top5 = stats.get("pct_clicks_top5")
            if isinstance(pct_top5, (int, float)):
                pct_val = float(pct_top5)
                val_str = f"{pct_val:.1f}%" if pct_val > 1.0 else f"{100.0 * pct_val:.1f}%"
            else:
                val_str = "-"
            eta_rows.append(
                f'<div class="mini-row"><span class="mini-key">eta = {html.escape(str(eta_key))} top-5 share</span>'
                f'<span class="mini-val">{html.escape(val_str)}</span></div>'
            )
        cards.append(
            '<div class="mini-card">'
            '<div class="card-title" style="margin-bottom: 10px;">Phase 3 click bias</div>'
            f'{"".join(eta_rows)}'
            "</div>"
        )

    p5 = reports.get(5)
    if p5:
        s5_rows: list[str] = []
        test_q = (
            p5.get("split_sizes", {}).get("test", {}).get("n_queries")
            if isinstance(p5.get("split_sizes"), dict)
            else None
        )
        if test_q is None:
            test_q = p5.get("n_test_queries", p5.get("n_queries"))
        s1_ndcg = (
            p5.get("test_metrics_stage1", {}).get("ndcg@10")
            if isinstance(p5.get("test_metrics_stage1"), dict)
            else None
        )
        if test_q is not None:
            s5_rows.append(
                '<div class="mini-row"><span class="mini-key">Stage-1 test queries</span>'
                f'<span class="mini-val">{int(test_q)}</span></div>'
            )
        if isinstance(s1_ndcg, (int, float)):
            s5_rows.append(
                '<div class="mini-row"><span class="mini-key">Stage-1 NDCG@10</span>'
                f'<span class="mini-val">{float(s1_ndcg):.4f}</span></div>'
            )
        for label, key, dec in (
            ("Candidate cutoff", "candidate_k", 0),
            ("Peak RSS", "peak_ram_gb", 3),
        ):
            raw_val = p5.get(key)
            if raw_val is None:
                continue
            val_str = f"{int(raw_val)}" if dec == 0 else f"{float(raw_val):.{dec}f} GiB"
            s5_rows.append(
                f'<div class="mini-row"><span class="mini-key">{html.escape(label)}</span>'
                f'<span class="mini-val">{html.escape(val_str)}</span></div>'
            )
        if s5_rows:
            cards.append(
                '<div class="mini-card">'
                '<div class="card-title" style="margin-bottom: 10px;">Phase 5 ESCI Stage-1</div>'
                f'{"".join(s5_rows)}'
                "</div>"
            )

    if cards:
        st.markdown(f'<div class="mini-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_benchmark_tab(root: Path, reports: dict[int, dict[str, Any] | None]) -> None:
    figures_dir = root / "figures"
    available_figs = [
        (figures_dir / fname, caption)
        for fname, caption in FIGURE_SPECS
        if (figures_dir / fname).is_file()
    ]
    has_any_report = any(v is not None for v in reports.values())

    if not has_any_report and not available_figs:
        _render_empty_card(
            "Benchmark reports not available",
            "Run the pipeline to populate reports/metrics_phase_*.json and figures/*.png",
            "python -m ltr.cli reproduce",
        )
        return

    _render_phase_summaries(reports)

    # Phase 2 table
    p2 = reports.get(2)
    if p2 and p2.get("models"):
        models = p2["models"]
        specs = (
            ("pointwise_mse", "Pointwise MSE"),
            ("from_scratch_lambdamart", "From-scratch LambdaMART"),
            ("lightgbm_lambdarank", "LightGBM lambdarank"),
        )
        rows: list[list[tuple[str, str]]] = []
        for key, label in specs:
            if key not in models:
                continue
            m = models[key]
            test_m = m.get("test", m)
            rows.append(
                [
                    (html.escape(label), ""),
                    (_fmt_float(test_m.get("ndcg@5"), 4), "col-num"),
                    (_fmt_float(test_m.get("ndcg@10"), 4), "col-num"),
                    (_fmt_float(test_m.get("mrr@10"), 4), "col-num"),
                    (_fmt_float(test_m.get("map@10"), 4), "col-num"),
                    (_fmt_float(m.get("train_time_s"), 2), "col-num"),
                ]
            )
        if rows:
            _render_html_table(
                "Phase 2 ranking model benchmark",
                f"MSLR-WEB10K | seed {p2.get('seed', 42)}",
                [
                    ("Model", ""),
                    ("NDCG@5", "col-num"),
                    ("NDCG@10", "col-num"),
                    ("MRR@10", "col-num"),
                    ("MAP@10", "col-num"),
                    ("Train time (s)", "col-num"),
                ],
                rows,
                footnote="Test-split metrics evaluated against ground-truth relevance labels",
            )

    # Phase 4 table
    p4 = reports.get(4)
    p4_etas = (p4.get("eta_benchmarks") or p4.get("by_eta")) if p4 else None
    if p4 and p4_etas:
        oracle_blk = p4.get("oracle_ceiling", {})
        oracle_val = (oracle_blk.get("test_metrics") or oracle_blk.get("test") or {}).get("ndcg@10")
        oracle_meta = f"Oracle test NDCG@10: {_fmt_float(oracle_val, 4)}" if oracle_val is not None else "Oracle test NDCG@10"
        rows4: list[list[tuple[str, str]]] = []
        for eta_key, info in sorted(p4_etas.items(), key=lambda kv: float(kv[0])):
            naive_blk = info.get("naive_click", {})
            unclip_blk = info.get("unclipped_ips", {})
            clipped_info = info.get("best_clipped_ips", {})
            naive = (naive_blk.get("test_metrics") or naive_blk.get("test") or {}).get("ndcg@10")
            unclip = (unclip_blk.get("test_metrics") or unclip_blk.get("test") or {}).get("ndcg@10")
            clipped = (clipped_info.get("test_metrics") or clipped_info.get("test") or {}).get("ndcg@10")
            best_tau = clipped_info.get("best_tau", clipped_info.get("clip_tau", info.get("best_clip_tau")))
            if isinstance(naive, (int, float)) and isinstance(clipped, (int, float)):
                lift_val = float(clipped) - float(naive)
                lift_str, lift_cls = _format_delta(lift_val, decimals=4, suffix="")
            else:
                lift_str, lift_cls = "-", "delta-flat"
            rows4.append(
                [
                    (html.escape(str(eta_key)), "col-mono"),
                    (_fmt_float(naive, 4), "col-num"),
                    (_fmt_float(unclip, 4), "col-num"),
                    (_fmt_float(clipped, 4), "col-num"),
                    (_fmt_float(best_tau, 2), "col-num"),
                    (html.escape(lift_str), f"col-num {lift_cls}"),
                ]
            )
        if rows4:
            _render_html_table(
                "Phase 4 IPS click debiasing",
                oracle_meta,
                [
                    ("eta", ""),
                    ("Naive click", "col-num"),
                    ("Unclipped IPS", "col-num"),
                    ("Clipped IPS", "col-num"),
                    ("Best tau_clip", "col-num"),
                    ("Lift vs naive", "col-num"),
                ],
                rows4,
                footnote="Test NDCG@10 scored on oracle labels with clipping floor tuned on validation split",
            )

    # Phase 7 latency table
    p7 = reports.get(7)
    if p7 and p7.get("latency_profiles"):
        lat_map = p7["latency_profiles"]
        report_peak = p7.get("peak_ram_gb")
        ordered_keys = [
            k
            for k in (
                "mmr_precomputed_sim",
                "mmr_with_sim_compute",
                "exposure_fairness",
                "hybrid_with_sim_compute",
            )
            if k in lat_map
        ] + [k for k in lat_map if k not in LATENCY_LABELS]

        rows7: list[list[tuple[str, str]]] = []
        for key in ordered_keys:
            prof = lat_map[key]
            peak_val = prof.get("peak_ram_gb", report_peak)
            rows7.append(
                [
                    (html.escape(LATENCY_LABELS.get(key, key)), ""),
                    (_fmt_float(prof.get("cold_ms"), 3), "col-num"),
                    (_fmt_float(prof.get("p50_ms"), 3), "col-num"),
                    (_fmt_float(prof.get("p95_ms"), 3), "col-num"),
                    (_fmt_float(prof.get("p99_ms"), 3), "col-num"),
                    (_fmt_float(prof.get("qps"), 0), "col-num"),
                    (_fmt_float(peak_val, 3), "col-num"),
                ]
            )
        if rows7:
            _render_html_table(
                "Phase 7 re-ranking latency profile",
                f"Top-50 to top-{p7.get('slate_k', 10)} | {p7.get('n_test_queries', '-')} queries",
                [
                    ("Pipeline", ""),
                    ("Cold (ms)", "col-num"),
                    ("p50 (ms)", "col-num"),
                    ("p95 (ms)", "col-num"),
                    ("p99 (ms)", "col-num"),
                    ("QPS", "col-num"),
                    ("Peak RAM (GiB)", "col-num"),
                ],
                rows7,
                footnote="Warm latency measured per query after warmup using time.perf_counter",
            )

    if available_figs:
        st.markdown(
            '<div class="card-header" style="margin-top: 8px;">'
            '<div class="card-title">Saved figures</div>'
            f'<div class="card-meta">{len(available_figs)} generated</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        for idx in range(0, len(available_figs), 2):
            cols = st.columns(2, gap="medium")
            for col_offset, col in enumerate(cols):
                fig_idx = idx + col_offset
                if fig_idx >= len(available_figs):
                    break
                fig_path, caption = available_figs[fig_idx]
                with col:
                    with st.container(border=True):
                        st.image(str(fig_path), width="stretch")
                        st.markdown(
                            f'<div class="table-footnote" style="margin-top: 8px;">{html.escape(caption)}</div>',
                            unsafe_allow_html=True,
                        )


def main() -> None:
    st.set_page_config(
        page_title="Slate diversity inspector",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    root = _get_root()
    cand_path = root / "data" / "processed" / "esci_stage1_candidates.parquet"
    emb_path = root / "data" / "processed" / "esci_stage1_embeddings.npz"
    cand_sig = _file_sig(cand_path)
    emb_sig = _file_sig(emb_path)

    pool: dict[str, Any] | None = None
    load_error: str | None = None
    if cand_sig is not None and emb_sig is not None:
        try:
            pool = _load_stage1_pool(str(cand_path), str(emb_path), cand_sig, emb_sig)
        except Exception as exc:
            load_error = str(exc)

    reports = _load_all_reports(root)
    phase7 = reports.get(7)

    with st.sidebar:
        st.markdown('<div class="sidebar-heading">Controls</div>', unsafe_allow_html=True)
        search_text = st.text_input(
            "Filter queries",
            value="",
            placeholder="Search queries",
            key="query_search",
        )

        selected_query: dict[str, Any] | None = None
        if pool is not None and pool["queries"]:
            term = search_text.strip().lower()
            filtered = (
                [
                    q
                    for q in pool["queries"]
                    if term in q["query"].lower() or term in str(q["query_id"]).lower()
                ]
                if term
                else pool["queries"]
            )
            if filtered:
                label_to_entry = {q["display_label"]: q for q in filtered}
                chosen_label = st.selectbox(
                    "Query",
                    options=list(label_to_entry.keys()),
                    index=0,
                    key="selected_query",
                )
                selected_query = label_to_entry.get(chosen_label)
            else:
                st.markdown(
                    '<div class="sidebar-note">No queries match the current filter</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div class="sidebar-note">Stage-1 query pool not loaded</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

        policy_label = st.radio(
            "Re-ranking policy",
            options=list(POLICY_LABELS),
            index=0,
            key="policy",
        )
        lam = st.slider(
            "Relevance weight (lambda)",
            min_value=0.0,
            max_value=1.0,
            value=0.75,
            step=0.05,
            format="%.2f",
            key="lam",
        )
        alpha = st.slider(
            "Diversity vs fairness blend (alpha)",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            format="%.2f",
            disabled=(policy_label != "Hybrid"),
            key="alpha",
        )
        slate_k = st.slider(
            "Slate cutoff (k)",
            min_value=5,
            max_value=15,
            value=10,
            step=1,
            key="slate_k",
        )

        st.markdown(
            '<div class="sidebar-note">'
            "lambda 1.0 keeps Stage-1 order; alpha 1.0 favors diversity inside Hybrid"
            "</div>",
            unsafe_allow_html=True,
        )

        if pool is not None:
            cand_count = len(selected_query["scores"]) if selected_query is not None else 0
            meta_html = (
                '<div class="sidebar-meta">'
                '<div class="sidebar-meta-row">'
                '<span class="sidebar-meta-key">Test queries</span>'
                f'<span class="sidebar-meta-val">{len(pool["queries"])}</span>'
                "</div>"
                '<div class="sidebar-meta-row">'
                '<span class="sidebar-meta-key">Catalog brands</span>'
                f'<span class="sidebar-meta-val">{pool["catalog_brands"]}</span>'
                "</div>"
                '<div class="sidebar-meta-row">'
                '<span class="sidebar-meta-key">Query candidates</span>'
                f'<span class="sidebar-meta-val">{cand_count}</span>'
                "</div>"
                "</div>"
            )
            st.markdown(meta_html, unsafe_allow_html=True)

    st.markdown(
        '<div class="page-header">'
        '<h1 class="page-title">Slate diversity inspector</h1>'
        '<p class="page-subtitle">'
        "Compare Stage-1 relevance ranking against diversity and exposure-fairness re-ranking on Amazon ESCI queries"
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    tab_inspector, tab_reports = st.tabs(["Slate inspector", "Benchmark reports"])

    with tab_inspector:
        if load_error is not None:
            _render_empty_card(
                "Could not load Stage-1 candidates",
                load_error,
            )
        elif pool is None:
            _render_empty_card(
                "Stage-1 candidates not available",
                "Generate data/processed/esci_stage1_candidates.parquet and esci_stage1_embeddings.npz to inspect live slates",
                "python -m ltr.cli phase5",
            )
            _render_pareto_card(phase7, policy_label, lam)
        elif not pool["queries"]:
            _render_empty_card(
                "Stage-1 candidate pool is empty",
                "The parquet file loaded cleanly but contains zero queries",
            )
        elif selected_query is None:
            _render_empty_card(
                "No matching queries",
                "Clear or broaden the search filter in the sidebar to inspect a query slate",
            )
        else:
            scores = selected_query["scores"]
            rels = selected_query["relevance"]
            brands = selected_query["brands"]
            emb_q = pool["embeddings"][selected_query["start"]:selected_query["end"]]
            sim_matrix = _cached_sim_matrix(
                str(emb_path),
                emb_sig,
                str(selected_query["query_id"]),
                emb_q,
            )

            k_eff = min(int(slate_k), len(scores))
            stage1_idx = np.argsort(-scores, kind="mergesort")[:k_eff]
            active_idx, latency_ms = _measure_warm_latency_ms(
                policy_label=policy_label,
                scores=scores,
                brands=brands,
                sim_matrix=sim_matrix,
                slate_k=k_eff,
                lam=float(lam),
                alpha=float(alpha),
            )

            base_metrics = _evaluate_slate(stage1_idx, rels, brands, sim_matrix, k_eff)
            active_metrics = _evaluate_slate(active_idx, rels, brands, sim_matrix, k_eff)

            _render_stat_cards(
                slate_k=k_eff,
                k_eff=k_eff,
                active_metrics=active_metrics,
                base_metrics=base_metrics,
                latency_ms=latency_ms,
            )

            left_col, right_col = st.columns([2, 1], gap="medium")
            with left_col:
                _render_pareto_card(phase7, policy_label, float(lam))
            with right_col:
                _render_brand_exposure_card(active_metrics)

            _render_slate_table(selected_query, active_idx, k_eff)

    with tab_reports:
        _render_benchmark_tab(root, reports)


if __name__ == "__main__":
    main()
