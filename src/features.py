"""TV1 (Ngô Văn Thắng) — B6: Đặc trưng mới, Fisher, PCA và LDA tự cài đặt bằng NumPy.

Yêu cầu B6 & Đề 1:
    - Phân tích thang đo, tiêu chí Fisher cho từng đặc trưng, ma trận tương quan và nhóm dư thừa.
    - Tạo >= 5 đặc trưng mới có cơ sở nghiệp vụ (giờ trong ngày sin/cos suy ra từ Time, log(1 + Amount),
      cờ giao dịch ban đêm, khoảng cách Mahalanobis của V1..V28 đến tâm lớp hợp lệ fit trên train,
      mật độ giao dịch toàn hệ thống trong cửa sổ thời gian quá khứ).
    - Kiểm chứng V1..V28 đúng là thành phần chính (trung bình ~0, tương quan gần đường chéo, phương sai giảm dần).
    - TỰ CÀI ĐẶT bằng NumPy (không gọi sklearn cho phần lõi): PCA (trị riêng/SVD, khớp sklearn <= 1e-6) và LDA (Fisher).
    - Chọn đặc trưng theo ít nhất 2 họ (lọc Fisher/tương quan, bọc SFS, nhúng L1) chỉ trên tập train/val.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


class NumpyPCA:
    """PCA tự cài đặt bằng NumPy thuần (qua ma trận hiệp phương sai hoặc SVD)."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "NumpyPCA":
        """Học trị riêng và véc tơ riêng CHỈ trên tập huấn luyện."""
        # TODO (Ngô Văn Thắng): Chuẩn hóa tâm theo mean_train, tính hiệp phương sai (n-1) hoặc SVD.
        raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai NumpyPCA.fit.")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu dữ liệu lên k thành phần chính."""
        raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai NumpyPCA.transform.")


class NumpyLDA:
    """LDA (Fisher) tự cài đặt bằng NumPy thuần cho bài toán hai lớp (tối đa 1 chiều)."""

    def __init__(self, reg: float = 1e-6) -> None:
        self.reg = reg
        self.w_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLDA":
        """Tính S_W, m_1 - m_0 và véc tơ chiếu w tỷ lệ với S_W^{-1}(m_1 - m_0)."""
        raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai NumpyLDA.fit.")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu dữ liệu lên hướng LDA (||w|| = 1)."""
        raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai NumpyLDA.transform.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy bước xây dựng đặc trưng, PCA/LDA và chọn lọc đặc trưng."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Hoàn thiện src/features.py (B6.1–B6.5).")


if __name__ == "__main__":
    run()
