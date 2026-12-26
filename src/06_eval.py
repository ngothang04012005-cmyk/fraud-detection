"""TV4 (Tạ Huy Hoàng) — Khối G: Đánh giá mô hình, bảng ca kiểm thử và phân tích lỗi (004759).

Sản phẩm dự kiến:
    - src/06_eval.py
    - outputs/tables/metrics.csv
    - outputs/tables/test_cases.csv (mã ca, mục tiêu, dữ liệu kiểm thử, mong đợi, thực tế, nhận xét)
    - report/phan_tich_loi.md
"""

from __future__ import annotations

import numpy as np

from src.utils import ensure_dirs, load_config, resolve_path


def compute_evaluation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tính các độ đo đánh giá phù hợp cho kỹ thuật đã chọn."""
    # TODO (Tạ Huy Hoàng): Tính Accuracy/Precision/Recall/F1 hoặc MAE/RMSE/R2/Silhouette tùy bài toán.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai compute_evaluation_metrics.")


def build_test_cases_table() -> None:
    """Xây dựng bảng ca kiểm thử (outputs/tables/test_cases.csv) và phân tích lỗi để đề xuất điều chỉnh."""
    # TODO (Tạ Huy Hoàng): Lưu bảng ca kiểm thử theo mẫu Phụ lục D.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai build_test_cases_table.")


def main() -> None:
    """Tổng hợp độ đo, bảng ca kiểm thử và phân tích lỗi vào outputs/tables/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    print("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện pipeline 06_eval.py sau khi có mô hình.")


if __name__ == "__main__":
    main()
