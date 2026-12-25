"""TV4 (Tạ Huy Hoàng) — Agent `danh-gia-kiem-thu`: Đánh giá mô hình, kiểm thử và phân tích lỗi.

Sản phẩm: src/06_eval.py, outputs/tables/metrics.csv, outputs/tables/test_cases.csv, report/phan_tich_loi.md.
Nguyên tắc: Kết quả chạy lại phải tái lập (random_state=42); chỉ báo lỗi, không tự sửa mã người khác.
"""

from __future__ import annotations

import numpy as np

from src.utils import ensure_dirs, load_config, resolve_path


def compute_classification_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float
) -> dict[str, float]:
    """Tính Precision, Recall, F1, ROC-AUC, PR-AUC và thống kê ma trận nhầm lẫn."""
    # TODO (Tạ Huy Hoàng): Tính đầy đủ các chỉ số chuẩn cho dữ liệu mất cân bằng.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai compute_classification_metrics.")


def build_error_and_test_report() -> None:
    """Tạo bảng ca kiểm thử (test_cases.csv) và thống kê ca bỏ sót (FN) / cảnh báo nhầm (FP)."""
    # TODO (Tạ Huy Hoàng): Xuất outputs/tables/metrics.csv, test_cases.csv và dữ liệu cho report/phan_tich_loi.md.
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai build_error_and_test_report.")


def main() -> None:
    """Đọc predictions.parquet và xuất các bảng đánh giá vào outputs/tables/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    # TODO (Tạ Huy Hoàng): Đánh giá trên validation và kiểm thử cuối cùng trên test.
    print("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện pipeline 06_eval.py")


if __name__ == "__main__":
    main()
