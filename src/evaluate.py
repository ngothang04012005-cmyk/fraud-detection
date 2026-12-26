"""TV4 (Tạ Huy Hoàng) — B8 (R1, R2, R4) & B9: Đánh giá, Tối ưu chi phí, PCA Bất thường, Bootstrap 95% và Phân tích lỗi.

Yêu cầu B8–B9 & Đề 1 (phối hợp đầu ra R3 từ TV3 Nguyễn Ngọc Bình):
    - R1: Đường Precision–Recall & ROC của mọi mô hình; AP (chỉ số chính), ROC-AUC;
          Precision và Recall khi cảnh báo 0,1%, 0,5% và 1% giao dịch điểm cao nhất.
    - R2: Ngưỡng chi phí phụ thuộc Amount: Chi phí(tau) = sum(Amount_FN) + c * N_alert với c in {2, 5, 10};
          chọn tau tối ưu trên val, báo cáo trên test; so sánh với tau=0,5 và ngưỡng max-F1.
    - R3 (phối hợp TV3): Tổng hợp đối chiếu xác suất & điểm Brier của chiến lược trọng số lớp,
          undersampling (hiệu chỉnh Dal Pozzolo [4]) và SMOTE trước/sau hiệu chỉnh.
    - R4: Phát hiện bất thường bằng PCA (chỉ học trên hợp lệ của train; T^2 Hotelling & SPE Q);
          đường AP của MLP theo tỉ lệ nhãn gian lận (10%, 25%, 50%, 100%, >= 5 hạt giống).
    - B9: Tổng hợp trên tập test (dùng 1 lần), khoảng tin cậy 95% bootstrap (>= 1.000 lần),
          phân tích >= 10 mẫu sai và trả lời đủ 4 câu hỏi nghiên cứu của Đề 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


def calibrate_undersampling_prob(p_s: np.ndarray, beta: float) -> np.ndarray:
    """Hiệu chỉnh xác suất sau undersampling theo Dal Pozzolo et al. [4]."""
    p_arr = np.asarray(p_s, dtype=np.float64)
    denom = beta * p_arr - p_arr + 1.0
    return np.divide(beta * p_arr, denom, out=np.zeros_like(p_arr), where=denom > 0.0)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Tính ước lượng điểm và khoảng tin cậy 95% bằng bootstrap (>= 1.000 lần lặp)."""
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai bootstrap_metric_ci.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy toàn bộ đánh giá R1–R4, bootstrap 95% và phân tích lỗi."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện src/evaluate.py (B8–B9).")


if __name__ == "__main__":
    run()
