"""TV1 (Ngô Văn Thắng) — B1: Đọc, xử lý trùng lặp, EDA và chia dữ liệu theo thời gian (60/20/20).

Yêu cầu Đề 1:
    - Sắp xếp theo `Time` (không xáo trộn); 60% đầu = train, 20% tiếp = val, 20% cuối = test.
    - Kiểm tra và xử lý các dòng trùng lặp hoàn toàn, không để hai bản trùng nằm ở hai tập khác nhau.
    - Chuẩn hóa z-score cho `Time` và `Amount` CHỈ khớp (fit) trên tập train.
    - Dùng `SEED = 2045` cho mọi bước ngẫu nhiên.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import DEFAULT_SEED, ensure_result_dirs


def load_and_clean(data_path: Path) -> pd.DataFrame:
    """Đọc data/creditcard.csv, kiểm tra giá trị thiếu và xử lý bản ghi trùng lặp."""
    # TODO (Ngô Văn Thắng): Kiểm tra tệp tồn tại, thống kê mô tả, xử lý dòng trùng lặp hoàn toàn.
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai load_and_clean trong src/data_prep.py.")


def split_temporal_60_20_20(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sắp xếp theo `Time` và chia không xáo trộn theo tỉ lệ 60% train / 20% val / 20% test."""
    # TODO (Ngô Văn Thắng): Báo cáo số mẫu và số giao dịch gian lận (Class=1) của từng tập.
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai split_temporal_60_20_20.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy bước tiền xử lý & chia tập cho run_all.py."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Hoàn thiện src/data_prep.py (B1.3, B1.4).")


if __name__ == "__main__":
    run()
