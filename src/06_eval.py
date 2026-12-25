"""TV4 — Bước 6: Đánh giá mô hình cho dữ liệu mất cân bằng và tối ưu ngưỡng."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.utils import ensure_dirs, load_config, resolve_path


def compute_fraud_metrics(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Tính PR-AUC, ROC-AUC, F1, Precision, Recall và Recall@FPR thấp."""
    # TODO: Dùng average_precision_score, roc_auc_score, precision_recall_fscore_support...
    raise NotImplementedError("TODO (TV4): Triển khai compute_fraud_metrics.")


def find_optimal_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Tìm ngưỡng tối ưu trên tập validation (theo F1 hoặc hàm chi phí nghiệp vụ)."""
    # TODO: Quét precision_recall_curve để chọn ngưỡng tối ưu trên val.
    raise NotImplementedError("TODO (TV4): Triển khai find_optimal_threshold.")


def main() -> None:
    """Đánh giá toàn bộ mô hình và xuất bảng tổng hợp sang outputs/tables/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    # TODO: Load models từ outputs/models/ -> chọn ngưỡng trên val -> đánh giá test -> lưu bảng.
    print("TODO (TV4): Hoàn thiện pipeline 06_eval.py")


if __name__ == "__main__":
    main()
