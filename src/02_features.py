"""TV2 (Đặng Trần Hà) — Agent `dac-trung`: Tạo đặc trưng chống rò rỉ và xử lý mất cân bằng.

Sản phẩm: src/02_features.py, data/clean/{train,val,test}_feat.parquet.
Nguyên tắc: Đặc trưng chỉ dùng giao dịch TRƯỚC giao dịch đang xét; scaler/encoder/SMOTE chỉ fit trên train.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def split_train_val_temporal(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia fraudTrain thành train và validation (phần cuối theo thời gian)."""
    # TODO (Đặng Trần Hà): Tách theo val_split_date hoặc val_ratio trong configs/config.yaml.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai split_train_val_temporal.")


def build_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Tạo đặc trưng: giờ, thứ, tuổi chủ thẻ, log(amt), khoảng cách, thống kê quá khứ 1h/24h."""
    # TODO (Đặng Trần Hà):
    # 1. Giờ, thứ, tuổi chủ thẻ (từ dob và thời điểm giao dịch), log số tiền, khoảng cách thẻ - cửa hàng.
    # 2. Theo từng thẻ (cc_num): số giao dịch và tổng tiền trong 1h/24h trước, tỷ lệ so với trung bình quá khứ.
    # 3. Mã hóa, chuẩn hóa, chọn thuộc tính hoặc PCA (chỉ fit trên tập train).
    # 4. Không đưa tên, địa chỉ, trans_num vào tập đặc trưng.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai build_features.")


def resample_train_only(X_train: Any, y_train: Any, method: str = "class_weight", seed: int = 42) -> tuple[Any, Any]:
    """Cung cấp hàm class weight, undersampling, SMOTE chỉ áp dụng cho tập train."""
    # TODO (Đặng Trần Hà): Hỗ trợ random_state=42 và các phương pháp xử lý mất cân bằng trên train.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai resample_train_only.")


def main() -> None:
    """Tạo bộ đặc trưng và lưu data/clean/{train,val,test}_feat.parquet."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["clean_dir"])
    # TODO (Đặng Trần Hà): Đọc {train,test}.parquet -> split_train_val_temporal -> build_features -> lưu *_feat.parquet.
    print("TODO (TV2 - Đặng Trần Hà): Hoàn thiện pipeline 02_features.py")


if __name__ == "__main__":
    main()
