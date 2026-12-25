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
    """Xác minh configs/config.yaml giữ các khóa chống rò rỉ theo CLAUDE.md."""
    config = load_config()
    assert config["project"]["seed"] == 42
    assert config["split"]["strategy"] == "temporal"
    assert config["graph"]["fit_on_train_only"] is True
    assert config["data"]["target_col"] == "is_fraud"
    for col in ("trans_num", "first", "last", "street", "is_fraud"):
        assert col in config["data"]["forbidden_feature_cols"]


def test_temporal_split_no_overlap() -> None:
    """Đảm bảo fraudTrain (train + val phần cuối) và fraudTest không chồng lấn thời gian."""
    # TODO (TV2 - Đặng Trần Hà & TV4 - Tạ Huy Hoàng): Kiểm tra {train,val,test}_feat.parquet.
    pytest.skip("TODO: Triển khai sau khi 01_clean.py và 02_features.py hoàn thiện.")


def test_no_forbidden_columns_in_features() -> None:
    """Đảm bảo tên, địa chỉ, trans_num và is_fraud không lọt vào tập đặc trưng huấn luyện."""
    # TODO (TV4 - Tạ Huy Hoàng): Gọi get_feature_columns() và kiểm tra không chứa cột bị cấm.
    pytest.skip("TODO: Triển khai sau khi 05_models.py hoàn thiện get_feature_columns.")


def test_graph_features_past_only() -> None:
    """Xác minh đặc trưng đồ thị trong 07_graph.py chỉ tính từ dữ liệu quá khứ."""
    # TODO (TV1 - Ngô Văn Thắng): Kiểm tra thay đổi nhãn tương lai không làm thay đổi đặc trưng quá khứ.
    pytest.skip("TODO: Triển khai sau khi 07_graph.py hoàn thiện.")
