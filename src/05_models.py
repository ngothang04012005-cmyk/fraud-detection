"""TV4 — Bước 5: Huấn luyện baseline và các mô hình Học máy nâng cao."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path, set_seed


def get_feature_columns(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Lọc danh sách cột đầu vào, loại bỏ cột nhãn và cột định danh rò rỉ."""
    # TODO: Loại target_col, time_col, tx_id_col, card_col và các cột chuỗi chưa mã hóa.
    raise NotImplementedError("TODO (TV4): Triển khai get_feature_columns.")


def train_models(
    train_df: pd.DataFrame, val_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Huấn luyện LogisticRegression, LightGBM, XGBoost và chọn theo PR-AUC trên val."""
    # TODO:
    # 1. Baseline LogisticRegression (SimpleImputer + StandardScaler fit trên train).
    # 2. LightGBM / XGBoost xử lý mất cân bằng (class_weight / scale_pos_weight).
    # 3. Hiệu chỉnh xác suất (calibration) nếu cần và lưu vào outputs/models/.
    raise NotImplementedError("TODO (TV4): Triển khai train_models.")


def main() -> None:
    """Thực thi quy trình huấn luyện và lưu model artifacts."""
    config = load_config()
    ensure_dirs(config)
    set_seed(config["project"]["seed"])
    _ = resolve_path(config["paths"]["models_dir"])
    # TODO: Đọc train/val features (kèm graph features nếu có) -> train_models -> lưu joblib.
    print("TODO (TV4): Hoàn thiện pipeline 05_models.py")


if __name__ == "__main__":
    main()
