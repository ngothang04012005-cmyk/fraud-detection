"""TV2 (Đặng Trần Hà) — Agent `tien-xu-ly`: Làm sạch dữ liệu và lập từ điển dữ liệu.

Sản phẩm: src/01_clean.py, data/clean/{train,test}.parquet, outputs/tables/data_dictionary.csv.
Lưu ý: Không tự xóa ngoại lai số tiền (amt) vì có thể là giao dịch gian lận.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def load_raw_data(path: Path) -> pd.DataFrame:
    """Đọc dữ liệu CSV gốc ở chế độ chỉ đọc (không chỉnh sửa data/raw/)."""
    # TODO (Đặng Trần Hà): Kiểm tra tệp tồn tại, đọc CSV và ghi nhận số dòng/cột ban đầu.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai load_raw_data.")


def build_data_dictionary(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Lập từ điển dữ liệu, phân loại thang đo và thống kê mô tả ra CSV."""
    # TODO (Đặng Trần Hà): Tạo bảng mô tả cột, kiểu dữ liệu, thang đo, số lượng thiếu và lưu outputs/tables/data_dictionary.csv.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai build_data_dictionary.")


def clean_transactions(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Làm sạch giao dịch: kiểm tra thiếu, trùng lặp, ngoại lai (IQR), giá trị vô lý."""
    # TODO (Đặng Trần Hà):
    # 1. Loại bỏ cột thừa trong config['data']['drop_cols'] nếu có.
    # 2. Chuyển cột thời gian (trans_date_trans_time) sang datetime và sắp xếp tăng dần.
    # 3. Kiểm tra thiếu, trùng lặp theo trans_num, giá trị vô lý (tọa độ, amt <= 0).
    # 4. Không tự xóa ngoại lai số tiền vì có thể là gian lận; ghi log số liệu trước/sau.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai clean_transactions.")


def main() -> None:
    """Chạy tiền xử lý cho fraudTrain.csv và fraudTest.csv."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["raw_train"])
    _ = resolve_path(config["paths"]["raw_test"])
    # TODO (Đặng Trần Hà): Đọc -> build_data_dictionary -> clean_transactions -> lưu data/clean/{train,test}.parquet.
    print("TODO (TV2 - Đặng Trần Hà): Hoàn thiện pipeline 01_clean.py")


if __name__ == "__main__":
    main()
