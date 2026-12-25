"""Các hàm dùng chung và đọc cấu hình từ configs/config.yaml."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def get_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án."""
    return Path(__file__).resolve().parents[1]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Đọc tệp cấu hình YAML của dự án."""
    path = Path(config_path) if config_path else get_project_root() / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Chuẩn hóa đường dẫn tương đối theo thư mục gốc dự án."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else get_project_root() / path


def ensure_dirs(config: dict[str, Any]) -> None:
    """Tạo các thư mục đầu ra/dữ liệu sạch nếu chưa tồn tại."""
    paths = config.get("paths", {})
    for key in ("clean_dir", "figures_dir", "tables_dir", "models_dir"):
        if key in paths:
            resolve_path(paths[key]).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Cố định random seed cho tính tái lập (reproducibility)."""
    random.seed(seed)
    np.random.seed(seed)
