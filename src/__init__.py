"""Gói mã nguồn cho đồ án HMNC_BCCD_N19_De1 (Học máy nâng cao — 004295)."""

from __future__ import annotations

from pathlib import Path

GROUP_ID = 19
DEFAULT_SEED = 2026 + GROUP_ID  # Quy định mục 2.1: SEED = 2026 + G = 2045

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_TABLES_DIR = RESULTS_DIR / "tables"


def ensure_result_dirs() -> None:
    """Tạo sẵn các thư mục kết quả figures và tables theo Phụ lục 2."""
    RESULTS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
