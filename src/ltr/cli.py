"""Unified CLI entry point for reproducing every phase of ltr-slate-diversity."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import ndcg_score

from ltr.metrics import assert_zero_query_leakage, evaluate_ranking_predictions, ndcg_at_k
from ltr.utils import (
    PeakMemoryTracker,
    load_config,
    save_phase_report,
    set_global_seed,
)


def run_phase1_verification(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify MSLR-WEB10K query-group hygiene and exact NDCG match vs scikit-learn."""
    from ltr.data_mslr import get_mslr_stats, load_mslr_split

    cfg = load_config() if config is None else config
    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    mslr_dir = cfg["datasets"]["mslr_dir"]
    proc_dir = cfg["datasets"]["processed_dir"]
    max_ram_gb = float(cfg.get("profiling", {}).get("max_ram_gb", 6.0))

    with PeakMemoryTracker(max_ram_gb=max_ram_gb, enforce_cap=False) as tracker:
        X_tr, y_tr, q_tr = load_mslr_split("train", mslr_dir=mslr_dir, processed_dir=proc_dir, seed=seed)
        X_va, y_va, q_va = load_mslr_split("validation", mslr_dir=mslr_dir, processed_dir=proc_dir, seed=seed)
        X_te, y_te, q_te = load_mslr_split("test", mslr_dir=mslr_dir, processed_dir=proc_dir, seed=seed)

        assert_zero_query_leakage(q_tr, q_va, q_te)

        # Spot-check exact floating-point equality vs sklearn on 100 real MSLR validation queries
        rng = np.random.default_rng(seed)
        uniq_q = np.unique(q_va)
        sample_q = rng.choice(uniq_q, size=min(100, len(uniq_q)), replace=False)
        max_abs_err_lin = 0.0
        max_abs_err_exp = 0.0
        for qid in sample_q:
            mask = q_va == qid
            yq = y_va[mask]
            if len(yq) <= 1:
                continue
            sq = rng.normal(size=len(yq))
            got_lin = ndcg_at_k(yq, sq, k=10, gain_type="linear", ignore_ties=False)
            ref_lin = float(ndcg_score([yq], [sq], k=10, ignore_ties=False))
            max_abs_err_lin = max(max_abs_err_lin, abs(got_lin - ref_lin))

            gains = np.expm1(yq * np.log(2.0))
            got_exp = ndcg_at_k(yq, sq, k=10, gain_type="exponential", ignore_ties=False)
            ref_exp = float(ndcg_score([gains], [sq], k=10, ignore_ties=False))
            max_abs_err_exp = max(max_abs_err_exp, abs(got_exp - ref_exp))

        if max_abs_err_lin > 1e-6 or max_abs_err_exp > 1e-6:
            raise AssertionError(
                f"NDCG mismatch vs sklearn: lin={max_abs_err_lin}, exp={max_abs_err_exp}"
            )

        payload = {
            "zero_query_leakage": True,
            "sklearn_ndcg_verification": {
                "n_queries_checked": int(len(sample_q)),
                "max_abs_error_linear": float(max_abs_err_lin),
                "max_abs_error_exponential": float(max_abs_err_exp),
                "tolerance": 1e-6,
            },
            "splits": {
                "train": get_mslr_stats(X_tr, y_tr, q_tr),
                "validation": get_mslr_stats(X_va, y_va, q_va),
                "test": get_mslr_stats(X_te, y_te, q_te),
            },
        }
        del X_tr, y_tr, q_tr, X_va, y_va, q_va, X_te, y_te, q_te
        gc.collect()

    save_phase_report(1, payload, seed=seed, peak_ram_gb=tracker.peak_ram_gb, max_ram_gb=max_ram_gb)
    return payload


def _print_summary(title: str, data: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(json.dumps(data, indent=2, default=str)[:2000])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ltr",
        description="Learning-to-Rank & Slate-Diversity Optimizer CLI",
    )
    parser.add_argument(
        "command",
        choices=[
            "download",
            "phase1",
            "phase2",
            "phase3",
            "phase4",
            "phase5",
            "phase7",
            "profile",
            "plots",
            "reproduce",
        ],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path.")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation in phase7.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cmd = args.command

    if cmd == "download":
        from ltr.data_esci import build_esci_sample, download_esci_raw
        from ltr.data_mslr import load_mslr_split

        print("Ensuring MSLR-WEB10K splits...")
        load_mslr_split("train", mslr_dir=cfg["datasets"]["mslr_dir"], processed_dir=cfg["datasets"]["processed_dir"])
        print("Ensuring Amazon ESCI raw + sample...")
        download_esci_raw(cfg["datasets"]["esci_dir"])
        out = build_esci_sample(
            esci_dir=cfg["datasets"]["esci_dir"],
            processed_dir=cfg["datasets"]["processed_dir"],
            locale=cfg["datasets"].get("esci_locale", "us"),
            max_queries=int(cfg["datasets"].get("esci_max_queries", 15000)),
            seed=int(cfg.get("seed", 42)),
        )
        print(f"ESCI sample ready: {out}")
        return 0

    if cmd == "phase1":
        res = run_phase1_verification(cfg)
        _print_summary("Phase 1 Verification", res)
        return 0

    if cmd == "phase2":
        from ltr.lambdamart import run_phase2_benchmark

        res = run_phase2_benchmark(cfg)
        _print_summary("Phase 2 LambdaMART Benchmark", res)
        return 0

    if cmd == "phase3":
        from ltr.click_sim import run_phase3_simulation

        res = run_phase3_simulation(cfg)
        _print_summary("Phase 3 Click Bias Simulation", res)
        return 0

    if cmd == "phase4":
        from ltr.unbiased import run_phase4_unbiased_benchmark

        res = run_phase4_unbiased_benchmark(cfg)
        _print_summary("Phase 4 Unbiased IPS LTR", res)
        return 0

    if cmd == "phase5":
        from ltr.esci_pipeline import run_phase5_esci_pipeline

        res = run_phase5_esci_pipeline(cfg)
        _print_summary("Phase 5 Amazon ESCI Stage-1", res)
        return 0

    if cmd in ("phase7", "profile"):
        from ltr.benchmark import run_phase7_benchmark

        res = run_phase7_benchmark(cfg, generate_plots=not args.no_plots)
        _print_summary("Phase 7 Pareto & Latency Benchmark", {
            "stage1_baseline": res.get("stage1_baseline"),
            "recommended_operating_point": res.get("recommended_operating_point"),
            "latency_profiles": res.get("latency_profiles"),
        })
        return 0

    if cmd == "plots":
        from ltr.benchmark import regenerate_figures

        figs = regenerate_figures()
        print("Generated figures:", figs)
        return 0

    if cmd == "reproduce":
        from ltr.benchmark import run_phase7_benchmark
        from ltr.click_sim import run_phase3_simulation
        from ltr.esci_pipeline import run_phase5_esci_pipeline
        from ltr.lambdamart import run_phase2_benchmark
        from ltr.unbiased import run_phase4_unbiased_benchmark

        max_ram_gb = float(cfg.get("profiling", {}).get("max_ram_gb", 6.0))
        with PeakMemoryTracker(max_ram_gb=max_ram_gb, enforce_cap=False) as tracker:
            print("[1/6] Running Phase 1 verification...")
            run_phase1_verification(cfg)
            gc.collect()
            print("[2/6] Running Phase 2 LambdaMART benchmark...")
            run_phase2_benchmark(cfg)
            gc.collect()
            print("[3/6] Running Phase 3 PBM click simulation...")
            run_phase3_simulation(cfg)
            gc.collect()
            print("[4/6] Running Phase 4 Unbiased IPS benchmark...")
            run_phase4_unbiased_benchmark(cfg)
            gc.collect()
            print("[5/6] Running Phase 5 Amazon ESCI Stage-1 pipeline...")
            run_phase5_esci_pipeline(cfg)
            gc.collect()
            print("[6/6] Running Phase 7 Pareto & latency benchmark...")
            p7 = run_phase7_benchmark(cfg, generate_plots=not args.no_plots)
        print(
            f"\nReproduce complete. Overall peak RSS: {tracker.peak_ram_gb:.3f} GiB "
            f"(cap: {max_ram_gb:.1f} GiB). Recommended point: "
            f"{p7.get('recommended_operating_point')}"
        )
        return 0 if tracker.peak_ram_gb <= max_ram_gb else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
