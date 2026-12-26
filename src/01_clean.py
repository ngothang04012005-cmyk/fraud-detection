"""TV2 (Đặng Trần Hà) — Khối B: Thu thập, từ điển dữ liệu và làm sạch dữ liệu (004759).

Sản phẩm dự kiến:
    - src/01_clean.py
    - data/clean/data_clean.parquet (hoặc train_clean/test_clean theo đề tài)
    - outputs/tables/data_dictionary.csv
    - outputs/tables/cleaning_summary.csv

Lưu ý: Không chỉnh sửa trực tiếp dữ liệu gốc trong data/raw/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def load_raw_data(path: Path) -> pd.DataFrame:
    """Đọc tệp dữ liệu gốc từ data/raw/ ở chế độ chỉ đọc."""
    # TODO (Đặng Trần Hà): Kiểm tra tệp tồn tại, đọc CSV/Excel và ghi nhận số dòng/cột ban đầu.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai load_raw_data.")


def build_data_dictionary(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Lập từ điển dữ liệu, phân loại thang đo và thống kê mô tả ra CSV."""
    # TODO (Đặng Trần Hà): Phân loại thang đo (định danh, thứ bậc, khoảng, tỷ lệ) và lưu data_dictionary.csv.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai build_data_dictionary.")


def clean_dataset(df: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Làm sạch dữ liệu: kiểm tra giá trị thiếu, trùng lặp, ngoại lai, giá trị không nhất quán.

    Trả về bảng dữ liệu sạch và bảng thống kê trước/sau làm sạch.
    """
    # TODO (Đặng Trần Hà): Kiểm tra thiếu, trùng lặp, ngoại lai, không nhất quán và tổng hợp số liệu trước/sau.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai clean_dataset.")


def main() -> None:
    """Chạy bước làm sạch dữ liệu theo cấu hình trong configs/config.yaml."""
    config = load_config()
    ensure_dirs(config)
    raw_file = config["paths"].get("raw_file")
    if not raw_file:
        print("[01_clean] Chưa cấu hình `paths.raw_file` trong configs/config.yaml (chờ chốt đề tài với giảng viên).")
        return
    _ = resolve_path(config["paths"]["raw_dir"]) / str(raw_file)
    print("TODO (TV2 - Đặng Trần Hà): Hoàn thiện pipeline 01_clean.py cho dữ liệu đã chọn.")


if __name__ == "__main__":
    main()
