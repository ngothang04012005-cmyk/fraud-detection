"""TV1 (Ngô Văn Thắng) — Khối F: Phân cụm hoặc Chuỗi thời gian (thay thế đồ thị, chờ giảng viên duyệt).

Sản phẩm dự kiến:
    - src/07_cluster_or_ts.py
    - outputs/tables/block_f_results.csv
    - outputs/figures/block_f_*.png

Yêu cầu tối thiểu Khối F (004759): Áp dụng ít nhất một kỹ thuật Chương 5 phù hợp với dữ liệu
(Phân cụm k-means / phân cấp hoặc Chuỗi thời gian), có giải thích rõ cách chọn tham số
(số cụm k, hệ số silhouette, hoặc cửa sổ thời gian).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path, set_seed


def run_clustering_analysis(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Chạy phân cụm (ví dụ k-means) và chọn số cụm bằng phương pháp khuỷu tay / silhouette."""
    # TODO (Ngô Văn Thắng): Triển khai nếu đề tài chọn hướng Phân cụm (Chương 5).
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai run_clustering_analysis.")


def run_time_series_analysis(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Chạy phân tích chuỗi thời gian (phân rã xu hướng/mùa vụ, trung bình trượt, dự báo)."""
    # TODO (Ngô Văn Thắng): Triển khai nếu đề tài chọn hướng Chuỗi thời gian (Chương 5).
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai run_time_series_analysis.")


def main() -> None:
    """Thực thi Khối F (Phân cụm hoặc Chuỗi thời gian) sau khi chốt đề tài với giảng viên."""
    config = load_config()
    ensure_dirs(config)
    set_seed(int(config["project"]["seed"]))
    _ = resolve_path(config["paths"]["tables_dir"])
    print("TODO (TV1 - Ngô Văn Thắng): Hoàn thiện 07_cluster_or_ts.py sau khi giảng viên duyệt đề tài/Khối F.")


if __name__ == "__main__":
    main()
