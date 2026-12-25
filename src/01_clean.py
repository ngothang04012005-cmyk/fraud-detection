"""TV2 — Bước 1: Làm sạch dữ liệu thô và xuất tệp .parquet sang data/clean/.

Lưu ý: Không chỉnh sửa bất kỳ tệp nào trong data/raw/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def load_raw_data(path: Path) -> pd.DataFrame:
    """Đọc dữ liệu CSV gốc ở chế độ chỉ đọc."""
    # TODO: Kiểm tra tệp tồn tại, đọc CSV và ghi log kích thước ban đầu.
    raise NotImplementedError("TODO (TV2): Triển khai load_raw_data.")


def clean_transactions(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Làm sạch bảng giao dịch: ép kiểu thời gian, bỏ cột thừa, xử lý trùng lặp."""
    # TODO:
    # 1. Loại bỏ các cột trong config['data']['drop_cols'] nếu tồn tại.
    # 2. Chuyển cột thời gian (trans_date_trans_time) sang datetime.
    # 3. Kiểm tra missing values, giá trị âm/bất thường của amt và tọa độ.
    # 4. Sắp xếp theo thời gian tăng dần và loại bỏ trùng lặp theo trans_num.
    raise NotImplementedError("TODO (TV2): Triển khai clean_transactions.")


def main() -> None:
    """Chạy pipeline làm sạch dữ liệu cho tập train và test."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["raw_train"])
    _ = resolve_path(config["paths"]["raw_test"])
    # TODO: Đọc -> clean_transactions -> lưu train_clean.parquet & test_clean.parquet.
    print("TODO (TV2): Hoàn thiện pipeline 01_clean.py")


if __name__ == "__main__":
    main()
