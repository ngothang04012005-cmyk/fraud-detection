"""TV3 (Nguyễn Ngọc Bình) — B5 & R3: Mạng Neural Nhiều Lớp (MLP), Mất cân bằng & Hiệu chỉnh xác suất bằng NumPy.

Yêu cầu B5, R3 & Đề 1:
    - Tự cài đặt bằng NumPy (KHÔNG dùng autograd): lan truyền thuận dạng lô (ma trận),
      lan truyền ngược theo delta^(l) (BP1–BP4), cập nhật mini-batch phân tầng để mỗi lô đủ 2 lớp.
    - Tầng ra sigmoid + BCE có trọng số lớp; hỗ trợ ít nhất 2 hàm kích hoạt ẩn (sigmoid, tanh, ReLU).
    - Kiểm tra gradient bằng sai phân hữu hạn cho toàn bộ ma trận trọng số trên >= 2 kiến trúc
      (trong đó có ít nhất 1 kiến trúc >= 2 tầng ẩn), sai số tương đối <= 1e-6 (float64).
    - Thực nghiệm >= 3 cấu hình độ rộng/sâu, khởi tạo hằng số/0 vs Xavier/He, L2 & dừng sớm (early stopping).
    - Đối chứng với sklearn.neural_network.MLPClassifier (cùng kiến trúc & siêu tham số).
    - R3 (chỉ biến đổi trên train): so sánh trọng số lớp BCE vs undersampling (tỉ lệ beta) vs SMOTE;
      hiệu chỉnh xác suất Dal Pozzolo [4]: p = beta*p_s / (beta*p_s - p_s + 1); reliability diagram & Brier.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


class NumpyMLP:
    """Mạng neural nhiều lớp tự cài đặt bằng NumPy cho bài toán phân lớp nhị phân (Đề 1)."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        init_method: str = "he",
        l2_reg: float = 1e-4,
        pos_weight: float = 1.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.init_method = init_method
        self.l2_reg = l2_reg
        self.pos_weight = pos_weight
        self.seed = seed
        self.params: dict[str, np.ndarray] = {}

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Lan truyền thuận dạng lô và lưu cache phục vụ lan truyền ngược."""
        raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai NumpyMLP.forward.")

    def backward(
        self, y: np.ndarray, cache: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Lan truyền ngược sai số (BP1–BP4) tính gradient theo từng ma trận W^(l), b^(l)."""
        raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai NumpyMLP.backward.")


def check_mlp_gradient(
    model: NumpyMLP, X_sample: np.ndarray, y_sample: np.ndarray, eps: float = 1e-7
) -> dict[str, float]:
    """Kiểm tra sai số tương đối của gradient bằng sai phân hữu hạn (yêu cầu <= 1e-6)."""
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai check_mlp_gradient.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy toàn bộ thí nghiệm B5.1–B5.5."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Hoàn thiện src/mlp.py (B5.1–B5.5).")


if __name__ == "__main__":
    run()
