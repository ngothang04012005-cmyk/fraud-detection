"""TV1 (Ngô Văn Thắng) — B3: Tự cài đặt GD, SGD, mini-batch và momentum cho Hồi quy Logistic.

Yêu cầu B3 & Đề 1:
    - Tự cài đặt bằng NumPy (KHÔNG dùng autograd, KHÔNG gọi mô hình thư viện làm phần lõi).
    - Hồi quy logistic với hàm mất mát BCE có trọng số lớp + chính quy hóa L2; viết rõ gradient.
    - Hỗ trợ 4 chế độ tối ưu: Batch GD, SGD, Mini-batch GD, Momentum (khuyến khích Nesterov/Adam +0,25đ).
    - Thí nghiệm ít nhất 4 tốc độ học eta thang log (1e-3, 1e-2, 1e-1, 1) và ảnh hưởng chuẩn hóa z-score.
    - Kiểm tra gradient bằng sai phân hữu hạn (sai số tương đối <= 1e-6 trên float64).
    - Đối chứng với sklearn.linear_model.LogisticRegression cùng hệ số L2 (chênh AP trên val <= 0,005).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


def weighted_bce_loss_and_grad(
    X_aug: np.ndarray,
    y: np.ndarray,
    w_tilde: np.ndarray,
    l2_reg: float = 0.0,
    pos_weight: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Tính hàm mất mát BCE có trọng số lớp + L2 và gradient theo w_tilde (float64)."""
    # TODO (Ngô Văn Thắng): Tự cài đặt bằng NumPy, không chính quy hóa hệ số tự do (bias).
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai weighted_bce_loss_and_grad.")


def fit_logistic_gd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    optimizer: str = "momentum",
    lr: float = 0.05,
    l2_reg: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 50,
    beta: float = 0.9,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, list[float]]:
    """Huấn luyện hồi quy logistic theo GD / SGD / mini-batch / momentum / adam."""
    # TODO (Ngô Văn Thắng): Hỗ trợ 'gd', 'sgd', 'minibatch', 'momentum' (và 'adam'/'nesterov').
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai fit_logistic_gd.")


def check_logistic_gradient(
    X_sample: np.ndarray, y_sample: np.ndarray, w_tilde: np.ndarray, eps: float = 1e-7
) -> float:
    """Kiểm tra gradient giải tích bằng sai phân hữu hạn trên mẫu con (yêu cầu <= 1e-6)."""
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai check_logistic_gradient.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy thí nghiệm B3 (tốc độ học, bộ tối ưu, kiểm tra gradient, đối chứng sklearn)."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Hoàn thiện src/optim_linear.py (B3.1–B3.4).")


if __name__ == "__main__":
    run()
