"""TV4 (Tạ Huy Hoàng) — Khối E: Mô hình phân lớp và dự đoán theo Chương 4 (004759).

Sản phẩm dự kiến:
    - src/05_models.py
    - outputs/models/
    - outputs/tables/predictions.parquet
    - outputs/tables/tuning.csv

Yêu cầu tối thiểu: Cài đặt ít nhất 2 mô hình Chương 4 (ví dụ: Cây quyết định, Random Forest, Logistic Regression),
chia tập huấn luyện/kiểm tra hợp lý, điều chỉnh ít nhất một tham số và so sánh kết quả.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path, set_seed


def get_feature_columns(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Lọc danh sách cột đặc trưng hợp lệ (loại cột mục tiêu và cột định danh)."""
    # TODO (Tạ Huy Hoàng): Cập nhật theo danh sách cột của đề tài đã chốt.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai get_feature_columns.")


def train_chapter4_models(
    train_df: pd.DataFrame, test_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Huấn luyện và tinh chỉnh tham số ít nhất 2 mô hình Chương 4 (Cây quyết định, Random Forest...)."""
    # TODO (Tạ Huy Hoàng): So sánh tối thiểu 2 mô hình Chương 4 và ghi lại bảng tuning.csv.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai train_chapter4_models.")


def main() -> None:
    """Thực thi huấn luyện mô hình Chương 4 và lưu kết quả dự đoán."""
    config = load_config()
    ensure_dirs(config)
    set_seed(int(config["project"]["seed"]))
    _ = resolve_path(config["paths"]["models_dir"])
    print("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện pipeline 05_models.py sau khi chốt dữ liệu.")


if __name__ == "__main__":
    main()
