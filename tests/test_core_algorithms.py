"""Kiểm thử lõi cho đồ án HMNC_BCCD_N19_De1 (SEED=2045, tính tay B7, kiểm tra gradient)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.metrics import average_precision_score  # noqa: E402

from src import DEFAULT_SEED, GROUP_ID  # noqa: E402
from src.data_prep import fit_transform_splits, split_temporal_60_20_20  # noqa: E402
from src.evaluate import calibrate_undersampling_prob  # noqa: E402
from src.hand_calc import select_hand_calc_indices  # noqa: E402
from src.optim_linear import (  # noqa: E402
    _augment_bias,
    check_logistic_gradient,
    fit_logistic_gd,
    predict_proba_logistic,
    weighted_bce_loss_and_grad,
)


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


def test_temporal_split_no_leakage(tmp_path: Path) -> None:
    """Xác minh chia 60/20/20 theo Time, không trùng bắc cầu và chuẩn hóa fit chỉ trên train (B1)."""
    rng = np.random.default_rng(DEFAULT_SEED)
    n = 100
    cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    import pandas as pd

    X = rng.normal(loc=10.0, scale=3.0, size=(n, len(cols)))
    X[:, 0] = np.arange(n, dtype=np.float64) * 10.0
    X[:, -1] = np.abs(rng.normal(loc=80.0, scale=25.0, size=n))
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = (rng.random(n) < 0.15).astype(int)

    train_df, val_df, test_df = split_temporal_60_20_20(df)
    assert len(train_df) == 60 and len(val_df) == 20 and len(test_df) == 20
    assert float(train_df["Time"].max()) <= float(val_df["Time"].min())
    assert float(val_df["Time"].max()) <= float(test_df["Time"].min())

    splits = fit_transform_splits(train_df, val_df, test_df, out_npz_path=tmp_path / "splits.npz")
    assert np.allclose(np.mean(splits["X_train_scaled"], axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.std(splits["X_train_scaled"], axis=0, ddof=0), 1.0, atol=1e-12)
    assert not np.allclose(np.mean(splits["X_val_scaled"], axis=0), 0.0, atol=1e-2)


def test_logistic_gradient_check_b3() -> None:
    """Xác minh B3.4: sai phân hữu hạn <= 1e-6 cho BCE không trọng số và có trọng số + L2."""
    rng = np.random.default_rng(DEFAULT_SEED)
    X_sub = rng.normal(0.0, 1.0, size=(40, 8)).astype(np.float64)
    y_sub = np.array(([1] * 10) + ([0] * 30), dtype=np.float64)
    w_init = rng.normal(0.0, 0.3, size=9).astype(np.float64)

    err_plain = check_logistic_gradient(X_sub, y_sub, w_init, eps=1e-7, l2_reg=0.0, pos_weight=1.0)
    err_weighted = check_logistic_gradient(X_sub, y_sub, w_init, eps=1e-7, l2_reg=1e-3, pos_weight=10.0)
    assert err_plain <= 1e-6
    assert err_weighted <= 1e-6


def test_logistic_optimizers_converge() -> None:
    """Xác minh B3.1-B3.3: 4 bộ tối ưu NumPy (gd, sgd, minibatch, momentum) đều hội tụ tốt."""
    rng = np.random.default_rng(DEFAULT_SEED)
    n, d = 300, 6
    X = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float64)
    true_w = np.array([2.0, -1.5, 1.2, 0.0, -0.8, 0.5], dtype=np.float64)
    logits = X @ true_w - 0.5
    y = (logits > 0.0).astype(np.float64)

    X_aug = _augment_bias(X)
    loss0, _ = weighted_bce_loss_and_grad(X_aug, y, np.zeros(d + 1, dtype=np.float64), l2_reg=1e-4)

    for opt, lr, ep in [("gd", 0.5, 40), ("sgd", 0.05, 15), ("minibatch", 0.3, 30), ("momentum", 0.1, 25)]:
        w, losses = fit_logistic_gd(
            X, y, optimizer=opt, lr=lr, l2_reg=1e-4, batch_size=64, epochs=ep, seed=DEFAULT_SEED
        )
        probs = predict_proba_logistic(X, w)
        assert losses[-1] < loss0 * 0.5
        assert average_precision_score(y, probs) > 0.95


def test_gradient_checks_implemented() -> None:
    """Kiểm tra sai phân hữu hạn <= 1e-6 cho MLP (B5.2) — Logistic B3.4 đã PASS ở test riêng."""
    pytest.skip("TODO (TV3 - Nguyễn Ngọc Bình): Bật kiểm thử sai phân hữu hạn <= 1e-6 cho mlp.py (B5.2).")
