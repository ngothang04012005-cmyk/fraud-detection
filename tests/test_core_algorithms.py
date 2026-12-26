"""Kiểm thử lõi cho đồ án HMNC_BCCD_N19_De1 (SEED=2045, tính tay B7, kiểm tra gradient)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import DEFAULT_SEED, GROUP_ID  # noqa: E402
from src.evaluate import calibrate_undersampling_prob  # noqa: E402
from src.hand_calc import select_hand_calc_indices  # noqa: E402


def test_group_seed_contract() -> None:
    """Xác minh đúng quy ước SEED = 2026 + G với nhóm G = 19."""
    assert GROUP_ID == 19
    assert DEFAULT_SEED == 2045


def test_hand_calc_6_samples_selection_order() -> None:
    """Xác minh B7 chọn đúng 6 mẫu xen kẽ (+1, -1, +1, -1, +1, -1) và tái lập theo SEED=2045."""
    y_train = np.array([0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0], dtype=int)
    idx_1 = select_hand_calc_indices(y_train, seed=DEFAULT_SEED)
    idx_2 = select_hand_calc_indices(y_train, seed=DEFAULT_SEED)
    assert idx_1 == idx_2
    assert len(idx_1) == 6
    assert len(set(idx_1)) == 6
    labels = [int(y_train[i]) for i in idx_1]
    assert labels == [1, 0, 1, 0, 1, 0]


def test_dal_pozzolo_calibration_formula() -> None:
    """Kiểm chứng công thức hiệu chỉnh xác suất sau undersampling [4] (Mục R3)."""
    p_s = np.array([0.5, 0.8])
    beta = 0.01
    p_cal = calibrate_undersampling_prob(p_s, beta=beta)
    assert p_cal[0] == pytest.approx(beta / (beta + 1.0))
    assert np.all((p_cal > 0.0) & (p_cal < p_s))


def test_gradient_checks_implemented() -> None:
    """Kiểm tra sai phân hữu hạn <= 1e-6 cho Logistic Regression (B3.4) và MLP (B5.2)."""
    pytest.skip("TODO (TV1 & TV3): Bật kiểm thử sai phân hữu hạn <= 1e-6 sau khi cài optim_linear.py và mlp.py.")
