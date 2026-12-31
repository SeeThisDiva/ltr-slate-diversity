"""Phase 7: Slate re-ranking Pareto frontier, latency profiling, and publication figures."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from ltr.metrics import (
    brand_coverage,
    exposure_gini,
    intra_list_diversity,
    map_at_k,
    mrr_at_k,
    ndcg_at_k,
)
from ltr.profiling import profile_reranker_latency
from ltr.reranker import (
    MISSING_BRAND_TOKEN,
    StatefulExposureReranker,
    StatefulHybridReranker,
    compute_similarity_matrix,
    mmr_rerank,
)
from ltr.utils import (
    PROJECT_ROOT,
    PeakMemoryTracker,
    load_config,
    load_phase_report,
    resolve_project_path,
    save_phase_report,
    set_global_seed,
)

# Clean editorial plot palette (graphite neutrals + cobalt accent)
PALETTE = {
    "bg": "#fafafa",
    "panel": "#ffffff",
    "ink": "#171717",
    "secondary": "#525252",
    "muted": "#737373",
    "grid": "#e5e5e5",
    "accent": "#0284c7",
    "emerald": "#059669",
    "amber": "#b45309",
    "crimson": "#dc2626",
    "slate": "#475569",
}


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["panel"],
            "axes.edgecolor": "#d4d4d8",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "text.color": PALETTE["ink"],
            "axes.labelcolor": PALETTE["secondary"],
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["panel"],
            "legend.edgecolor": "#e4e4e7",
            "legend.fontsize": 8.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": PALETTE["bg"],
        }
    )


def load_stage1_pool(
    processed_dir: str | Path = "data/processed",
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load Stage-1 top-K test candidates and aligned embeddings grouped by query_id."""
    pdir = resolve_project_path(processed_dir)
    cand_path = pdir / "esci_stage1_candidates.parquet"
    emb_path = pdir / "esci_stage1_embeddings.npz"
    if not cand_path.exists():
        raise FileNotFoundError(f"Missing Stage-1 candidates: {cand_path}. Run phase5 first.")
    if not emb_path.exists():
        raise FileNotFoundError(f"Missing Stage-1 embeddings: {emb_path}. Run phase5 first.")

    df = pl.read_parquet(cand_path)
    emb_data = np.load(emb_path)
    embeddings = np.asarray(emb_data["embeddings"], dtype=np.float32)
    if df.height != embeddings.shape[0]:
        raise ValueError(
            f"Alignment mismatch: parquet rows={df.height} vs embeddings rows={embeddings.shape[0]}"
        )

    # Sort deterministically by (query_id, stage1_rank) keeping original embedding indices aligned.
    row_idx = np.arange(df.height, dtype=np.int64)
    df_with_idx = df.with_columns(pl.Series("_row_idx", row_idx)).sort(
        ["query_id", "stage1_rank"], descending=[False, False]
    )

    qids = df_with_idx["query_id"].to_numpy()
    orig_idx = df_with_idx["_row_idx"].to_numpy()
    scores_all = df_with_idx["stage1_score"].to_numpy().astype(np.float64, copy=False)
    rels_all = df_with_idx["relevance"].to_numpy().astype(np.float64, copy=False)
    brands_all = [
        MISSING_BRAND_TOKEN if b is None or str(b).strip() == "" else str(b).strip()
        for b in df_with_idx["product_brand"].to_list()
    ]
    queries_text = df_with_idx["query"].to_list()

    boundaries = np.flatnonzero(qids[1:] != qids[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(qids)]))

    all_brands_set: set[str] = set()
    query_batches: list[dict[str, Any]] = []
    for s, e in zip(starts, ends):
        si, ei = int(s), int(e)
        emb_q = embeddings[orig_idx[si:ei]]
        brands_q = brands_all[si:ei]
        all_brands_set.update(brands_q)
        query_batches.append(
            {
                "query_id": qids[si].item() if hasattr(qids[si], "item") else qids[si],
                "query": str(queries_text[si]),
                "scores": scores_all[si:ei],
                "relevance": rels_all[si:ei],
                "brands": brands_q,
                "embeddings": emb_q,
                "sim_matrix": compute_similarity_matrix(emb_q, clip_min=0.0, clip_max=1.0),
            }
        )

    return query_batches, sorted(all_brands_set)


def _evaluate_policy(
    policy: str,
    lam: float,
    query_batches: list[dict[str, Any]],
    all_brands: list[str],
    slate_k: int = 10,
    alpha: float = 0.5,
) -> dict[str, Any]:
    ndcg5_list: list[float] = []
    ndcg10_list: list[float] = []
    mrr10_list: list[float] = []
    map10_list: list[float] = []
    ild_list: list[float] = []
    slates_brands: list[list[str]] = []

    exp_reranker = StatefulExposureReranker(missing_brand_token=MISSING_BRAND_TOKEN)
    hyb_reranker = StatefulHybridReranker(missing_brand_token=MISSING_BRAND_TOKEN)

    for qb in query_batches:
        scores = qb["scores"]
        rel = qb["relevance"]
        brands = qb["brands"]
        sim = qb["sim_matrix"]
        n = len(scores)
        if n == 0:
            continue

        if policy == "stage1":
            idx = np.argsort(-scores, kind="mergesort")[: min(slate_k, n)]
        elif policy == "mmr":
            idx = mmr_rerank(scores, sim_matrix=sim, slate_k=slate_k, lam=lam)
        elif policy == "exposure_fairness":
            idx = exp_reranker.rerank_query(scores, brands, slate_k=slate_k, lam=lam)
        elif policy == "hybrid":
            idx = hyb_reranker.rerank_query(
                scores,
                brands=brands,
                sim_matrix=sim,
                slate_k=slate_k,
                lam=lam,
                alpha=alpha,
            )
        else:
            raise ValueError(f"Unknown policy: {policy!r}")

        # Score the re-ranked slate in strict top-1..top-k order against full-pool IDCG!
        k_eff = len(idx)
        synthetic_slate_scores = np.full(n, -1e9, dtype=np.float64)
        synthetic_slate_scores[idx] = np.arange(k_eff, 0, -1, dtype=np.float64)

        ndcg5_list.append(ndcg_at_k(rel, synthetic_slate_scores, k=5, ignore_ties=True))
        ndcg10_list.append(ndcg_at_k(rel, synthetic_slate_scores, k=10, ignore_ties=True))
        mrr10_list.append(mrr_at_k(rel, synthetic_slate_scores, k=10, ignore_ties=True))
        map10_list.append(map_at_k(rel, synthetic_slate_scores, k=10))

        slate_sim = sim[np.ix_(idx, idx)]
        ild_list.append(intra_list_diversity(slate_sim, is_similarity_matrix=True))
        slates_brands.append([brands[int(i)] for i in idx])

    gini = exposure_gini(slates_brands, all_brands=all_brands, attention_fn="log")
    cov = brand_coverage(slates_brands, all_brands=all_brands)

    return {
        "policy": policy,
        "lambda": float(lam),
        "alpha": float(alpha) if policy == "hybrid" else None,
        "n_queries": len(ndcg10_list),
        "ndcg@5": float(np.mean(ndcg5_list)) if ndcg5_list else 0.0,
        "ndcg@10": float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        "mrr@10": float(np.mean(mrr10_list)) if mrr10_list else 0.0,
        "map@10": float(np.mean(map10_list)) if map10_list else 0.0,
        "mean_ild": float(np.mean(ild_list)) if ild_list else 0.0,
        "brand_exposure_gini": float(gini),
        "unique_brands_shown": int(cov["unique_brands_shown"]),
        "catalog_brands": int(cov["catalog_brands"]),
        "catalog_coverage": float(cov["catalog_coverage"]),
        "mean_unique_brands_per_slate": float(cov["mean_unique_brands_per_slate"]),
    }


def _compute_pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated points maximizing ndcg@10 and minimizing brand_exposure_gini."""
    frontier: list[dict[str, Any]] = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            better_or_eq = (
                q["ndcg@10"] >= p["ndcg@10"] - 1e-12
                and q["brand_exposure_gini"] <= p["brand_exposure_gini"] + 1e-12
            )
            strictly_better = (
                q["ndcg@10"] > p["ndcg@10"] + 1e-12
                or q["brand_exposure_gini"] < p["brand_exposure_gini"] - 1e-12
            )
            if better_or_eq and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda r: (r["brand_exposure_gini"], -r["ndcg@10"]))


def _generate_all_figures(
    phase7_report: dict[str, Any],
    reports_dir: Path,
    figures_dir: Path,
) -> list[str]:
    _apply_plot_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    # 1. Phase 2: LambdaMART vs Pointwise vs LightGBM
    p2_path = reports_dir / "metrics_phase_2.json"
    if p2_path.exists():
        p2 = load_phase_report(2, reports_dir)
        models = p2.get("models", {})
        ordered = [
            ("pointwise_mse", "Pointwise MSE"),
            ("from_scratch_lambdamart", "From-Scratch\nLambdaMART"),
            ("lightgbm_lambdarank", "LightGBM\nlambdarank"),
        ]
        labels, ndcg10s, times = [], [], []
        for key, lbl in ordered:
            if key in models:
                m = models[key]
                test_m = m.get("test", m)
                labels.append(lbl)
                ndcg10s.append(float(test_m.get("ndcg@10", 0.0)))
                times.append(float(m.get("train_time_s", 0.0)))
        if labels:
            fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
            colors = [PALETTE["slate"], PALETTE["accent"], PALETTE["emerald"]][: len(labels)]
            bars0 = axes[0].bar(labels, ndcg10s, color=colors, width=0.58)
            axes[0].set_title("MSLR-WEB10K Test NDCG@10")
            axes[0].set_ylabel("NDCG@10")
            axes[0].set_ylim(0, max(ndcg10s) * 1.22 if max(ndcg10s) > 0 else 1.0)
            for b, v in zip(bars0, ndcg10s):
                axes[0].text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)

            bars1 = axes[1].bar(labels, times, color=colors, width=0.58)
            axes[1].set_title("Training Wall-Clock Time (log scale)")
            axes[1].set_ylabel("Seconds")
            axes[1].set_yscale("log")
            axes[1].set_ylim(min(times) * 0.4, max(times) * 3.0)
            for b, v in zip(bars1, times):
                axes[1].text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.5)

            fig.suptitle("Phase 2: From-Scratch LambdaMART vs Baselines", fontsize=12, fontweight="bold", y=1.02)
            plt.tight_layout()
            out = figures_dir / "phase2_lambdamart_benchmark.png"
            fig.savefig(out)
            plt.close(fig)
            generated.append(str(out))

    # 2. Phase 3: Click Position Bias Curves
    p3_path = reports_dir / "metrics_phase_3.json"
    if p3_path.exists():
        p3 = load_phase_report(3, reports_dir)
        by_eta = p3.get("eta_results", p3.get("by_eta", {}))
        if by_eta:
            fig, ax = plt.subplots(figsize=(7.8, 3.9))
            eta_colors = {0: PALETTE["slate"], 1: PALETTE["accent"], 2: PALETTE["crimson"]}
            for i, (eta_key, info) in enumerate(sorted(by_eta.items(), key=lambda kv: float(kv[0]))):
                stats = info.get("stats", info)
                raw_hist = stats.get("rank_histogram_1_to_30", {})
                if isinstance(raw_hist, dict):
                    if not raw_hist:
                        continue
                    sorted_items = sorted(raw_hist.items(), key=lambda kv: int(kv[0]))
                    ranks = np.array([int(k) for k, _ in sorted_items], dtype=np.int64)
                    hist_vals = np.array([float(v) for _, v in sorted_items], dtype=np.float64)
                else:
                    if not raw_hist:
                        continue
                    ranks = np.arange(1, len(raw_hist) + 1, dtype=np.int64)
                    hist_vals = np.asarray(raw_hist, dtype=np.float64)
                total = max(float(np.sum(hist_vals)), 1.0)
                shares = 100.0 * hist_vals / total
                pct5 = float(stats.get("pct_clicks_top5", 0.0))
                ax.plot(
                    ranks,
                    shares,
                    marker="o",
                    markersize=3.2,
                    linewidth=2.0,
                    color=eta_colors.get(i, PALETTE["slate"]),
                    label=f"eta = {eta_key} (top-5: {pct5:.1f}%)",
                )
            ax.set_title("Phase 3: Position-Based Model Click Concentration by Logged Rank")
            ax.set_xlabel("Logged Rank Position (1 = Top)")
            ax.set_ylabel("Share of Total Clicks (%)")
            ax.set_xlim(1, 30)
            ax.legend()
            out = figures_dir / "phase3_click_position_bias.png"
            fig.savefig(out)
            plt.close(fig)
            generated.append(str(out))

    # 3. Phase 4: IPS Debiasing & Clipping Curves
    p4_path = reports_dir / "metrics_phase_4.json"
    if p4_path.exists():
        p4 = load_phase_report(4, reports_dir)
        by_eta = p4.get("eta_benchmarks", p4.get("by_eta", {}))
        oracle_blk = p4.get("oracle_ceiling", {})
        oracle = float(oracle_blk.get("test_metrics", oracle_blk.get("test", {})).get("ndcg@10", 0.0))
        if by_eta:
            fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
            etas_sorted = sorted(by_eta.keys(), key=lambda x: float(x))
            x = np.arange(len(etas_sorted))
            w = 0.25

            def _t_ndcg(blk: dict[str, Any]) -> float:
                return float(blk.get("test_metrics", blk.get("test", {})).get("ndcg@10", 0.0))

            naive_vals = [_t_ndcg(by_eta[e]["naive_click"]) for e in etas_sorted]
            unclip_vals = [_t_ndcg(by_eta[e]["unclipped_ips"]) for e in etas_sorted]
            clip_vals = [_t_ndcg(by_eta[e]["best_clipped_ips"]) for e in etas_sorted]

            axes[0].bar(x - w, naive_vals, width=w, color=PALETTE["slate"], label="Naive Click")
            axes[0].bar(x, unclip_vals, width=w, color=PALETTE["crimson"], label="Unclipped IPS")
            axes[0].bar(x + w, clip_vals, width=w, color=PALETTE["accent"], label="Clipped IPS (val-tuned)")
            axes[0].axhline(oracle, color=PALETTE["emerald"], linestyle="--", linewidth=1.4, label=f"Oracle Ceiling ({oracle:.3f})")
            axes[0].set_xticks(x)
            axes[0].set_xticklabels([f"eta = {e}" for e in etas_sorted])
            axes[0].set_ylabel("Oracle Test NDCG@10")
            axes[0].set_title("Debiasing Lift vs Position Bias Severity")
            low_y = max(0.0, min(naive_vals + unclip_vals + clip_vals) - 0.05)
            axes[0].set_ylim(low_y, min(1.0, max(oracle, max(clip_vals)) + 0.05))
            axes[0].legend(fontsize=7.8)

            # Right panel: Clipping curve for highest eta
            high_eta = etas_sorted[-1]
            curve = by_eta[high_eta].get("clipping_curve", by_eta[high_eta].get("clip_sweep", []))
            if curve:
                taus = [float(c.get("tau", c.get("clip_tau", 0.0))) for c in curve]
                t_ndcg = [_t_ndcg(c) for c in curve]
                ess_ratio = [100.0 * float(c["weight_diagnostics"]["ess_ratio"]) for c in curve]
                ax_r = axes[1]
                l1 = ax_r.plot(taus, t_ndcg, marker="o", linewidth=2.0, color=PALETTE["accent"], label="Oracle Test NDCG@10")
                ax_r.axhline(
                    _t_ndcg(by_eta[high_eta]["unclipped_ips"]),
                    color=PALETTE["crimson"],
                    linestyle=":",
                    linewidth=1.3,
                    label="Unclipped IPS",
                )
                ax_r.set_xscale("log")
                ax_r.set_xlabel("Propensity Clipping Floor (tau_clip)")
                ax_r.set_ylabel("Oracle Test NDCG@10", color=PALETTE["accent"])
                ax_r.set_title(f"Clipped IPS Sweep at Severe Bias (eta = {high_eta})")

                ax_r2 = ax_r.twinx()
                l2 = ax_r2.plot(taus, ess_ratio, marker="s", linestyle="--", linewidth=1.4, color=PALETTE["slate"], label="ESS Ratio (%)")
                ax_r2.set_ylabel("Effective Sample Size Ratio (%)", color=PALETTE["slate"])
                ax_r2.grid(False)
                lines = l1 + l2
                ax_r.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.8)

            fig.suptitle("Phase 4: Inverse Propensity Scoring (IPS) Click Debiasing", fontsize=12, fontweight="bold", y=1.02)
            plt.tight_layout()
            out = figures_dir / "phase4_ips_debiasing_curves.png"
            fig.savefig(out)
            plt.close(fig)
            generated.append(str(out))

    # 4. Phase 7: Pareto Frontier (Money Chart)
    sweep = phase7_report.get("sweep_results", [])
    stage1 = phase7_report.get("stage1_baseline", {})
    if sweep:
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
        style_map = {
            "mmr": ("MMR", PALETTE["slate"], "o"),
            "exposure_fairness": ("Exposure-Fairness", PALETTE["accent"], "s"),
            "hybrid": ("Hybrid (alpha=0.5)", PALETTE["emerald"], "^"),
        }
        for pol, (label, color, marker) in style_map.items():
            pts = sorted([r for r in sweep if r["policy"] == pol], key=lambda d: d["lambda"])
            if not pts:
                continue
            axes[0].plot(
                [p["brand_exposure_gini"] for p in pts],
                [p["ndcg@10"] for p in pts],
                marker=marker,
                markersize=5.5,
                linewidth=2.0,
                color=color,
                label=label,
            )
            axes[1].plot(
                [p["mean_ild"] for p in pts],
                [p["ndcg@10"] for p in pts],
                marker=marker,
                markersize=5.5,
                linewidth=2.0,
                color=color,
                label=label,
            )

        if stage1:
            axes[0].scatter(
                [stage1["brand_exposure_gini"]],
                [stage1["ndcg@10"]],
                s=90,
                marker="D",
                color=PALETTE["crimson"],
                zorder=5,
                label="Stage-1 Only (lambda=1.0)",
            )
            axes[1].scatter(
                [stage1["mean_ild"]],
                [stage1["ndcg@10"]],
                s=90,
                marker="D",
                color=PALETTE["crimson"],
                zorder=5,
                label="Stage-1 Only (lambda=1.0)",
            )

        axes[0].set_title("Relevance vs Seller Exposure Inequality")
        axes[0].set_xlabel("Brand Exposure Gini (lower = fairer)")
        axes[0].set_ylabel("NDCG@10 (higher = more relevant)")
        axes[0].legend(fontsize=8)

        axes[1].set_title("Relevance vs Intra-List Diversity")
        axes[1].set_xlabel("Mean Intra-List Diversity (higher = more diverse)")
        axes[1].set_ylabel("NDCG@10 (higher = more relevant)")
        axes[1].legend(fontsize=8)

        fig.suptitle("Phase 7: Amazon ESCI Top-50 to Top-10 Pareto Frontier", fontsize=12, fontweight="bold", y=1.02)
        plt.tight_layout()
        out = figures_dir / "phase7_pareto_frontier.png"
        fig.savefig(out)
        plt.close(fig)
        generated.append(str(out))

    # 5. Phase 7: Latency Profile
    latencies = phase7_report.get("latency_profiles", {})
    if latencies:
        keys = [k for k in ["mmr_precomputed_sim", "mmr_with_sim_compute", "exposure_fairness", "hybrid_with_sim_compute"] if k in latencies]
        pretty = {
            "mmr_precomputed_sim": "MMR\n(cached sim)",
            "mmr_with_sim_compute": "MMR\n(on-the-fly sim)",
            "exposure_fairness": "Exposure-\nFairness",
            "hybrid_with_sim_compute": "Hybrid\n(on-the-fly sim)",
        }
        x = np.arange(len(keys))
        w = 0.25
        p50 = [float(latencies[k]["p50_ms"]) for k in keys]
        p95 = [float(latencies[k]["p95_ms"]) for k in keys]
        p99 = [float(latencies[k]["p99_ms"]) for k in keys]

        fig, ax = plt.subplots(figsize=(8.6, 3.9))
        b1 = ax.bar(x - w, p50, width=w, color=PALETTE["slate"], label="p50")
        b2 = ax.bar(x, p95, width=w, color=PALETTE["amber"], label="p95")
        b3 = ax.bar(x + w, p99, width=w, color=PALETTE["accent"], label="p99")
        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, v + max(p99) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)

        ax.set_xticks(x)
        ax.set_xticklabels([pretty[k] for k in keys])
        ax.set_ylabel("Warm Latency (ms / query)")
        ax.set_title("Phase 7: Re-Ranking Tail Latency Profile (Top-50 to Top-10)")
        ax.set_ylim(0, max(p99) * 1.25 if p99 else 1.0)
        ax.legend()
        out = figures_dir / "phase7_latency_profile.png"
        fig.savefig(out)
        plt.close(fig)
        generated.append(str(out))

    return generated


def regenerate_figures(
    reports_dir: str | Path = "reports",
    figures_dir: str | Path = "figures",
) -> list[str]:
    """Regenerate all publication figures from existing phase JSON reports."""
    rdir = resolve_project_path(reports_dir)
    fdir = resolve_project_path(figures_dir)
    p7 = load_phase_report(7, rdir) if (rdir / "metrics_phase_7.json").exists() else {}
    return _generate_all_figures(p7, rdir, fdir)


def run_phase7_benchmark(
    config: dict[str, Any] | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Run Phase 7 Pareto sweep, cold/warm latency profiling, and figure generation."""
    cfg = load_config() if config is None else config
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)

    processed_dir = cfg.get("datasets", {}).get("processed_dir", "data/processed")
    rerank_cfg = cfg.get("reranking", {})
    prof_cfg = cfg.get("profiling", {})
    slate_k = int(rerank_cfg.get("slate_k", 10))
    config_grid = sorted({float(x) for x in rerank_cfg.get("lambda_grid", [0.0, 0.25, 0.5, 0.75, 0.9, 1.0])})
    lambda_sweep = sorted(set(config_grid) | {0.1, 0.4, 0.6, 0.85})
    warmup_q = int(prof_cfg.get("latency_warmup_queries", 50))
    eval_q = int(prof_cfg.get("latency_eval_queries", 1000))
    max_ram_gb = float(prof_cfg.get("max_ram_gb", 6.0))

    with PeakMemoryTracker(max_ram_gb=max_ram_gb, enforce_cap=False) as tracker:
        query_batches, all_brands = load_stage1_pool(processed_dir=processed_dir)
        stage1 = _evaluate_policy("stage1", 1.0, query_batches, all_brands, slate_k=slate_k)

        sweep_results: list[dict[str, Any]] = []
        for policy in ("mmr", "exposure_fairness", "hybrid"):
            for lam in lambda_sweep:
                res = _evaluate_policy(
                    policy=policy,
                    lam=lam,
                    query_batches=query_batches,
                    all_brands=all_brands,
                    slate_k=slate_k,
                    alpha=0.5,
                )
                res["in_config_grid"] = bool(any(abs(lam - g) < 1e-9 for g in config_grid))
                res["delta_ndcg@10_vs_stage1"] = float(res["ndcg@10"] - stage1["ndcg@10"])
                denom = max(stage1["brand_exposure_gini"], 1e-12)
                res["gini_reduction_pct_vs_stage1"] = float(
                    100.0 * (stage1["brand_exposure_gini"] - res["brand_exposure_gini"]) / denom
                )
                res["ild_gain_vs_stage1"] = float(res["mean_ild"] - stage1["mean_ild"])
                sweep_results.append(res)

        pareto_frontier = _compute_pareto_frontier(sweep_results)

        # Pick recommended operating point: best Gini reduction within 0.02 NDCG@10 drop
        within_budget = [
            r for r in sweep_results if r["delta_ndcg@10_vs_stage1"] >= -0.02 and r["lambda"] < 1.0
        ]
        if not within_budget:
            within_budget = [
                r for r in sweep_results if r["delta_ndcg@10_vs_stage1"] >= -0.05 and r["lambda"] < 1.0
            ]
        recommended = (
            max(within_budget, key=lambda r: (r["gini_reduction_pct_vs_stage1"], r["ndcg@10"]))
            if within_budget
            else stage1
        )

        # Cold/warm latency profiling on real ESCI candidate pools
        exp_prof = StatefulExposureReranker(missing_brand_token=MISSING_BRAND_TOKEN)
        hyb_prof = StatefulHybridReranker(missing_brand_token=MISSING_BRAND_TOKEN)

        latency_profiles = {
            "mmr_precomputed_sim": profile_reranker_latency(
                lambda qb: mmr_rerank(qb["scores"], sim_matrix=qb["sim_matrix"], slate_k=slate_k, lam=0.75),
                query_batches,
                warmup_queries=warmup_q,
                eval_queries=eval_q,
            ),
            "mmr_with_sim_compute": profile_reranker_latency(
                lambda qb: mmr_rerank(qb["scores"], embeddings=qb["embeddings"], slate_k=slate_k, lam=0.75),
                query_batches,
                warmup_queries=warmup_q,
                eval_queries=eval_q,
            ),
            "exposure_fairness": profile_reranker_latency(
                lambda qb: exp_prof.rerank_query(qb["scores"], qb["brands"], slate_k=slate_k, lam=0.75, update_state=True),
                query_batches,
                warmup_queries=warmup_q,
                eval_queries=eval_q,
            ),
            "hybrid_with_sim_compute": profile_reranker_latency(
                lambda qb: hyb_prof.rerank_query(
                    qb["scores"],
                    embeddings=qb["embeddings"],
                    brands=qb["brands"],
                    slate_k=slate_k,
                    lam=0.75,
                    alpha=0.5,
                    update_state=True,
                ),
                query_batches,
                warmup_queries=warmup_q,
                eval_queries=eval_q,
            ),
        }

        payload: dict[str, Any] = {
            "n_test_queries": len(query_batches),
            "catalog_brands_in_pool": len(all_brands),
            "slate_k": slate_k,
            "config_lambda_grid": config_grid,
            "full_lambda_sweep": lambda_sweep,
            "stage1_baseline": stage1,
            "sweep_results": sweep_results,
            "pareto_frontier": pareto_frontier,
            "recommended_operating_point": recommended,
            "latency_profiles": latency_profiles,
            "lam1_identity_verified": bool(
                all(
                    abs(r["ndcg@10"] - stage1["ndcg@10"]) < 1e-9
                    for r in sweep_results
                    if abs(r["lambda"] - 1.0) < 1e-9
                )
            ),
        }

    # Save report first so _generate_all_figures can read all phase JSONs cleanly
    save_phase_report(
        phase=7,
        payload=payload,
        seed=seed,
        peak_ram_gb=tracker.peak_ram_gb,
        max_ram_gb=max_ram_gb,
    )

    if generate_plots:
        figs = _generate_all_figures(payload, PROJECT_ROOT / "reports", PROJECT_ROOT / "figures")
        rel_figs: list[str] = []
        for f in figs:
            fp = Path(f)
            try:
                rel_figs.append(fp.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix())
            except ValueError:
                rel_figs.append(fp.name)
        payload["figures_generated"] = rel_figs
        save_phase_report(
            phase=7,
            payload=payload,
            seed=seed,
            peak_ram_gb=tracker.peak_ram_gb,
            max_ram_gb=max_ram_gb,
        )

    gc.collect()
    return payload
