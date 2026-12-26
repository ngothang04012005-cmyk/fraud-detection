"""TV2 (Đặng Trần Hà) — Khối B: Tích hợp, chuyển hóa, chuẩn hóa và chọn thuộc tính / giảm chiều (004759).

Sản phẩm dự kiến:
    - src/02_features.py
    - data/clean/train_features.parquet, data/clean/test_features.parquet
    - outputs/tables/feature_selection_summary.csv

Nguyên tắc: Mọi phép biến đổi cần học tham số (scaler, encoder, PCA/chọn thuộc tính) chỉ fit trên tập huấn luyện.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path, set_seed


def split_dataset(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập huấn luyện và kiểm tra hợp lý (theo thời gian hoặc phân tầng tùy đề tài)."""
    # TODO (Đặng Trần Hà): Tách theo config['split']['strategy'] và test_ratio.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai split_dataset.")


def transform_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thực hiện chuyển hóa (chuẩn hóa, mã hóa, rời rạc hóa) và giảm chiều / chọn thuộc tính."""
    # TODO (Đặng Trần Hà): Fit scaler/encoder/PCA chỉ trên train_df rồi transform sang test_df.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai transform_features.")


def main() -> None:
    """Chạy bước chuyển hóa và lưu dữ liệu đặc trưng dạng Parquet vào data/clean/."""
    config = load_config()
    ensure_dirs(config)
    set_seed(int(config["project"]["seed"]))
    _ = resolve_path(config["paths"]["clean_dir"])
    print("TODO (TV2 - Đặng Trần Hà): Hoàn thiện pipeline 02_features.py sau khi có dữ liệu sạch.")


if __name__ == "__main__":
    main()
