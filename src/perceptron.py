"""TV2 (Đặng Trần Hà) — B4: Tự cài đặt Perceptron (PLA, Pocket) và kiểm tra khả tách tuyến tính.

Yêu cầu B4 & Đề 1:
    - Quy ước bắt buộc: nhãn y thuộc {+1 (gian lận), -1 (hợp lệ)}; véc tơ mở rộng x_tilde = (x, 1);
      khởi tạo w_tilde = 0; mẫu bị phân loại sai khi y * (w_tilde · x_tilde) <= 0 (kể cả bằng 0).
    - Tự cài đặt PLA và thuật toán Pocket lưu nghiệm có ít lỗi nhất.
    - Kiểm tra khả tách tuyến tính bằng quy hoạch tuyến tính (scipy.optimize.linprog) hoặc dấu hiệu PLA.
    - Thực nghiệm số lỗi theo epoch với ít nhất 5 hạt giống (gồm chuẩn hóa & thứ tự duyệt);
      kiểm chứng tính bất biến theo tốc độ học eta khi w_tilde_0 = 0.
    - So sánh với Hồi quy Logistic (B3) và MLP (B5), vẽ vùng quyết định 2D.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


def train_pla_pocket(
    X: np.ndarray,
    y_pm1: np.ndarray,
    max_epochs: int = 100,
    lr: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Tự cài đặt PLA và Pocket theo quy ước chuẩn (nhãn ±1, x_tilde=(x, 1), w0=0)."""
    # TODO (Đặng Trần Hà): Trả về w_pla, w_pocket, lịch sử số lỗi theo từng epoch.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai train_pla_pocket.")


def check_linear_separability(X: np.ndarray, y_pm1: np.ndarray) -> dict[str, object]:
    """Kiểm tra tính khả tách tuyến tính bằng bài toán quy hoạch tuyến tính (scipy.optimize.linprog)."""
    # TODO (Đặng Trần Hà): Nêu rõ trạng thái nghiệm LP hoặc không hội tụ của PLA.
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Triển khai check_linear_separability.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy các thực nghiệm B4.1–B4.4."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV2 - Đặng Trần Hà): Hoàn thiện src/perceptron.py (B4.1–B4.4).")


if __name__ == "__main__":
    run()
