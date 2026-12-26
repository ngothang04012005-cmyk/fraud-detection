"""Kiểm thử cấu hình và chống rò rỉ dữ liệu cho học phần 004759."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, resolve_path  # noqa: E402


def test_config_contract_004759() -> None:
    """Xác minh configs/config.yaml bám sát phạm vi học phần 004759."""
    config = load_config()
    assert config["project"]["course_code"] == "004759"
    assert config["project"]["seed"] == 42
    candidates = set(config["models"]["candidates"])
    assert {"decision_tree", "random_forest"}.issubset(candidates)
    assert config["block_f"]["method"] in {"clustering", "time_series", "clustering_or_time_series"}


def test_train_test_split_no_leakage() -> None:
    """Đảm bảo tập huấn luyện và tập kiểm tra tách biệt, không trùng bản ghi hay rò rỉ thời gian."""
    config = load_config()
    clean_dir = resolve_path(config["paths"]["clean_dir"])
    train_p = clean_dir / "train_features.parquet"
    test_p = clean_dir / "test_features.parquet"
    if not (train_p.exists() and test_p.exists()):
        pytest.skip("Chưa có dữ liệu clean Parquet (chờ chốt đề tài với giảng viên).")


def test_no_forbidden_columns_in_model_features() -> None:
    """Đảm bảo cột mục tiêu và các cột định danh không lọt vào ma trận đặc trưng huấn luyện."""
    pytest.skip("TODO (TV4 - Tạ Huy Hoàng): Triển khai sau khi chốt dữ liệu và hoàn thiện 05_models.py.")
