"""TV4 (Tạ Huy Hoàng) — Agent `phan-lop`: Huấn luyện, xử lý mất cân bằng và tinh chỉnh mô hình.

Sản phẩm: src/05_models.py, outputs/models/, outputs/tables/predictions.parquet, outputs/tables/tuning.csv.
Nguyên tắc: Không dùng tập test để chọn mô hình hay chọn ngưỡng.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path, set_seed


def get_feature_columns(df: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Lọc cột đặc trưng hợp lệ, loại bỏ tên, địa chỉ, trans_num và nhãn is_fraud."""
    # TODO (Tạ Huy Hoàng): Kiểm tra đối chiếu config['data']['forbidden_feature_cols'].
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai get_feature_columns.")


def train_and_tune_models(
    train_df: pd.DataFrame, val_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, Any]:
    """Huấn luyện mốc cơ sở (ngưỡng tiền trên train), LR, Decision Tree, RF và phần nâng cao (XGBoost, IF/AE)."""
    # TODO (Tạ Huy Hoàng):
    # 1. So sánh có và không xử lý mất cân bằng; tinh chỉnh tham số theo thời gian.
    # 2. Chọn ngưỡng quyết định trên tập validation.
    # 3. Tính SHAP cho mô hình tốt nhất (phần Học máy nâng cao).
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai train_and_tune_models.")


def main() -> None:
    """Chạy huấn luyện, lưu model và xuất predictions.parquet, tuning.csv."""
    config = load_config()
    ensure_dirs(config)
    set_seed(config["project"]["seed"])
    _ = resolve_path(config["paths"]["models_dir"])
    # TODO (Tạ Huy Hoàng): Đọc *_feat.parquet -> train_and_tune_models -> lưu outputs/models/ & outputs/tables/.
    print("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện pipeline 05_models.py")


if __name__ == "__main__":
    main()
