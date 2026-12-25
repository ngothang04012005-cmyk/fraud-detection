"""TV2 — Bước 2: Tạo đặc trưng hành vi, thời gian, vận tốc và khoảng cách địa lý.

Nguyên tắc: Tất cả phép tính theo chuỗi thời gian phải thuần nhân quả (chống rò rỉ).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def split_train_val_temporal(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập train và validation theo mốc thời gian (không shuffle)."""
    # TODO: Dùng config['split']['val_split_date'] hoặc val_ratio để tách theo thời gian.
    raise NotImplementedError("TODO (TV2): Triển khai split_train_val_temporal.")


def build_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Tạo đặc trưng thời gian, khoảng cách Haversine và velocity theo cc_num."""
    # TODO:
    # 1. Đặc trưng thời gian: giờ, ngày trong tuần, cuối tuần, sin/cos giờ.
    # 2. Khoảng cách Haversine giữa (lat, long) và (merch_lat, merch_long).
    # 3. Đặc trưng vận tốc/tần suất (1h, 24h, 168h) tính strictly past-only.
    # 4. Đảm bảo mọi encoder/scaler fit trên tập train.
    raise NotImplementedError("TODO (TV2): Triển khai build_features.")


def main() -> None:
    """Chạy pipeline tạo đặc trưng và lưu .parquet vào data/clean/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["clean_dir"])
    # TODO: Đọc train_clean.parquet, test_clean.parquet -> build_features -> lưu train/val/test_features.parquet.
    print("TODO (TV2): Hoàn thiện pipeline 02_features.py")


if __name__ == "__main__":
    main()
