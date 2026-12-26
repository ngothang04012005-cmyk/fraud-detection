"""TV4 (Tạ Huy Hoàng) — B7 (Phụ lục A): Chọn 6 mẫu theo SEED = 2045 và in kết quả đối chiếu tính tay.

Quy tắc bắt buộc Mục B7:
    - Bài toán hai lớp Đề 1: gian lận (+1) và hợp lệ (-1).
    - Dùng đoạn mã chọn mẫu cố định với SEED = 2026 + G (G = 19 -> SEED = 2045),
      lấy 3 mẫu lớp +1 và 3 mẫu lớp -1 theo thứ tự xen kẽ [+, -, +, -, +, -].
    - Dùng 2 đặc trưng có tiêu chí Fisher lớn nhất, đã chuẩn hóa z-score theo tập huấn luyện.
    - Làm tròn 4 chữ số thập phân; sai khác giữa tính tay (Phụ lục A) và mã nguồn <= 1e-4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src import DEFAULT_SEED, ensure_result_dirs


def select_hand_calc_indices(y_train: np.ndarray, seed: int = DEFAULT_SEED) -> list[int]:
    """Đoạn mã bắt buộc Mục B7 chọn đúng 6 chỉ số mẫu xen kẽ (+, -, +, -, +, -)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_train == 1)
    neg_idx = np.flatnonzero(y_train != 1)
    if len(pos_idx) < 3 or len(neg_idx) < 3:
        raise ValueError("Cần ít nhất 3 mẫu dương và 3 mẫu âm trong y_train để chọn 6 mẫu tính tay.")
    p = rng.choice(pos_idx, 3, replace=False)
    n = rng.choice(neg_idx, 3, replace=False)
    return [int(p[0]), int(n[0]), int(p[1]), int(n[1]), int(p[2]), int(n[2])]


def run_b7_1_linear_and_pla(X_6: np.ndarray, y_6: np.ndarray) -> dict[str, object]:
    """B7.1: 1 bước GD theo lô cho hồi quy logistic (eta=0.1, w0=0) và 1 epoch PLA trên 6 mẫu."""
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai đối chiếu B7.1.")


def run_b7_2_mlp_2_2_1(x_first: np.ndarray, y_first: int) -> dict[str, object]:
    """B7.2: 1 bước lan truyền thuận/ngược mạng 2-2-1 (sigmoid, BCE, eta=0.5) + sai phân hữu hạn."""
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai đối chiếu B7.2.")


def run_b7_3_pca_lda(X_6: np.ndarray, y_6: np.ndarray) -> dict[str, object]:
    """B7.3: PCA (trị riêng/véc tơ riêng dấu chuẩn) và LDA 2 lớp trên cùng 6 mẫu."""
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Triển khai đối chiếu B7.3.")


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """In toàn bộ kết quả B7.1–B7.3 (làm tròn 4 chữ số thập phân) để đối chiếu Phụ lục A."""
    ensure_result_dirs()
    _ = (seed, data_path)
    raise NotImplementedError("TODO (TV4 - Tạ Huy Hoàng): Hoàn thiện src/hand_calc.py (B7.1–B7.3).")


if __name__ == "__main__":
    run()
