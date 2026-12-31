"""Shared configuration, seeding, hardware metadata, memory tracking, and reporting helpers."""

from __future__ import annotations

import datetime as dt
import importlib
import json
import math
import os
import platform
import random
import threading
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BYTES_PER_GIB = float(1024 ** 3)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a path relative to the current directory or project root."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (PROJECT_ROOT / candidate).resolve()


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration for the LTR pipeline."""
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml" if path is None else resolve_project_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in config file {cfg_path}, got {type(data).__name__}")
    return data


def set_global_seed(seed: int = 42) -> None:
    """Fix Python, hash, and NumPy random seeds for reproducible runs."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)


def get_memory_gb() -> float:
    """Return current process RSS memory usage in GiB."""
    return float(psutil.Process(os.getpid()).memory_info().rss / BYTES_PER_GIB)


def _safe_pkg_version(name: str) -> str:
    try:
        mod = importlib.import_module(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "missing"


def get_hardware_metadata() -> dict[str, Any]:
    """Capture hardware, OS, Python, and core package versions for benchmark JSONs."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "cpu_physical_cores": psutil.cpu_count(logical=False) or 0,
        "cpu_logical_cores": psutil.cpu_count(logical=True) or 0,
        "total_ram_gb": round(float(vm.total / BYTES_PER_GIB), 3),
        "available_ram_gb_at_report": round(float(vm.available / BYTES_PER_GIB), 3),
        "packages": {
            "numpy": _safe_pkg_version("numpy"),
            "scipy": _safe_pkg_version("scipy"),
            "polars": _safe_pkg_version("polars"),
            "pyarrow": _safe_pkg_version("pyarrow"),
            "sklearn": _safe_pkg_version("sklearn"),
            "lightgbm": _safe_pkg_version("lightgbm"),
            "rank_bm25": _safe_pkg_version("rank_bm25"),
            "psutil": _safe_pkg_version("psutil"),
            "streamlit": _safe_pkg_version("streamlit"),
            "plotly": _safe_pkg_version("plotly"),
            "matplotlib": _safe_pkg_version("matplotlib"),
        },
    }


class PeakMemoryTracker:
    """Tracks peak process RSS memory via a lightweight polling thread."""

    def __init__(
        self,
        interval_s: float = 0.05,
        max_ram_gb: float = 6.0,
        enforce_cap: bool = False,
    ) -> None:
        self.interval_s = float(interval_s)
        self.max_ram_gb = float(max_ram_gb)
        self.enforce_cap = bool(enforce_cap)
        self.start_ram_gb: float = 0.0
        self.end_ram_gb: float = 0.0
        self.peak_ram_gb: float = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._proc = psutil.Process(os.getpid())

    def sample(self) -> float:
        rss_gb = float(self._proc.memory_info().rss / BYTES_PER_GIB)
        with self._lock:
            if rss_gb > self.peak_ram_gb:
                self.peak_ram_gb = rss_gb
        return rss_gb

    @property
    def delta_ram_gb(self) -> float:
        return max(0.0, self.peak_ram_gb - self.start_ram_gb)

    def _poll(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.sample()

    def __enter__(self) -> PeakMemoryTracker:
        self._stop.clear()
        self.start_ram_gb = self.sample()
        self.peak_ram_gb = self.start_ram_gb
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.end_ram_gb = self.sample()
        if exc is None and self.enforce_cap and self.peak_ram_gb > self.max_ram_gb:
            raise MemoryError(
                f"Peak RSS {self.peak_ram_gb:.3f} GiB exceeded cap of {self.max_ram_gb:.3f} GiB"
            )


def sanitize_for_json(obj: Any, path: str = "$") -> Any:
    """Recursively normalize objects for strict RFC-8259 JSON, rejecting NaN/Inf."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numpy float at {path}: {obj!r}")
        return val
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(v, f"{path}[{i}]") for i, v in enumerate(obj.tolist())]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"Unsupported JSON type at {path}: {type(obj).__name__}")


def save_phase_report(
    phase: int,
    payload: dict[str, Any],
    reports_dir: str | Path | None = None,
    seed: int = 42,
    peak_ram_gb: float | None = None,
    max_ram_gb: float = 6.0,
) -> Path:
    """Persist a strict, metadata-enriched phase report JSON atomically."""
    out_dir = PROJECT_ROOT / "reports" if reports_dir is None else resolve_project_path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peak = get_memory_gb() if peak_ram_gb is None else float(peak_ram_gb)

    record = {
        "phase": int(phase),
        "seed": int(seed),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "peak_ram_gb": round(peak, 4),
        "max_ram_gb": float(max_ram_gb),
        "ram_within_cap": bool(peak <= float(max_ram_gb)),
        "hardware": get_hardware_metadata(),
    }
    for k, v in payload.items():
        record[k] = v

    clean_record = sanitize_for_json(record)
    out_path = out_dir / f"metrics_phase_{int(phase)}.json"
    tmp_path = out_dir / f".metrics_phase_{int(phase)}.json.tmp"
    text = json.dumps(clean_record, indent=2, allow_nan=False)
    tmp_path.write_text(text + "\n", encoding="utf-8")
    tmp_path.replace(out_path)
    return out_path


def load_phase_report(phase: int, reports_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a saved phase report JSON by phase number."""
    base = PROJECT_ROOT / "reports" if reports_dir is None else resolve_project_path(reports_dir)
    report_path = base / f"metrics_phase_{int(phase)}.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Phase report not found: {report_path}")
    with report_path.open("r", encoding="utf-8") as f:
        return json.load(f)
