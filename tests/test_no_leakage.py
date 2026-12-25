"""Bộ kiểm thử chống rò rỉ dữ liệu (Anti-Leakage Tests)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config  # noqa: E402


def test_config_contract_exists() -> None:
    """Xác minh configs/config.yaml tồn tại và giữ các khóa chống rò rỉ cơ bản."""
    config = load_config()
    assert config["split"]["strategy"] == "temporal"
    assert config["graph"]["fit_on_train_only"] is True
    assert config["data"]["target_col"] == "is_fraud"


def test_temporal_split_no_overlap() -> None:
    """Đảm bảo max(train_time) < min(val_time) <= max(val_time) < min(test_time)."""
    # TODO (TV2 & Reviewer): Đọc các tệp .parquet trong data/clean/ khi đã sinh dữ liệu
    # và kiểm tra mốc thời gian giữa train, val, test không giao nhau.
    pytest.skip("TODO: Triển khai sau khi 01_clean.py và 02_features.py hoàn thiện.")


def test_no_forbidden_columns_in_features() -> None:
    """Đảm bảo nhãn is_fraud và cột định danh thô không lọt vào tập đặc trưng huấn luyện."""
    # TODO (TV2 & TV4): Gọi get_feature_columns() và kiểm tra không chứa target_col/tx_id_col.
    pytest.skip("TODO: Triển khai sau khi 05_models.py hoàn thiện get_feature_columns.")


def test_graph_features_fit_on_train_only() -> None:
    """Xác minh đặc trưng đồ thị không sử dụng thông tin nhãn hoặc cạnh từ tập val/test."""
    # TODO (TV1 & Reviewer): Kiểm tra với dữ liệu giả lập nhỏ rằng thay đổi nhãn val/test
    # không làm thay đổi đặc trưng đồ thị của tập train hay val.
    pytest.skip("TODO: Triển khai sau khi 07_graph.py hoàn thiện.")
