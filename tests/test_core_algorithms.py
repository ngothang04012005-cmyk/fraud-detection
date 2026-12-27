"""Kiểm thử lõi cho đồ án HMNC_BCCD_N19_De1 (SEED=2045, dữ liệu B1, GD B3, MLP B5, tính tay B7, R1/R2/R4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import DEFAULT_SEED, GROUP_ID  # noqa: E402
from src.data_prep import fit_transform_splits, split_temporal_60_20_20  # noqa: E402
from src.evaluate import (  # noqa: E402
    NumpyPCAAnomaly,
    bootstrap_metric_ci,
    calibrate_undersampling_prob,
    compute_r1_ranking_metrics,
    compute_r2_cost,
    find_optimal_r2_threshold,
)
from src.hand_calc import (  # noqa: E402
    run_b7_1_linear_and_pla,
    run_b7_2_mlp_2_2_1,
    run_b7_3_pca_lda,
    select_hand_calc_indices,
)
from src.mlp import NumpyMLP, check_mlp_gradient  # noqa: E402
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
    """Kiểm tra sai phân hữu hạn <= 1e-6 cho cả Logistic Regression (B3.4) và MLP nhiều tầng (B5.2)."""
    rng = np.random.default_rng(DEFAULT_SEED)
    X_s = rng.normal(0.0, 1.0, size=(12, 6)).astype(np.float64)
    y_s = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0], dtype=np.int64)
    w_init = rng.normal(0.0, 0.2, size=X_s.shape[1] + 1).astype(np.float64)

    # 1. Logistic Regression (src/optim_linear.py)
    assert check_logistic_gradient(X_s, y_s, w_init, eps=1e-7, l2_reg=1e-3, pos_weight=5.0) <= 1e-6

    # 2. MLP nhiều tầng (src/mlp.py — >= 2 tầng ẩn)
    mlp_tanh = NumpyMLP([6, 8, 4, 1], activation="tanh", init_method="xavier", l2_reg=1e-3, pos_weight=5.0, seed=DEFAULT_SEED)
    assert check_mlp_gradient(mlp_tanh, X_s, y_s, eps=1e-6)["max_rel_error"] <= 1e-6

    mlp_sig = NumpyMLP([6, 5, 1], activation="sigmoid", init_method="xavier", l2_reg=1e-3, pos_weight=1.0, seed=DEFAULT_SEED)
    assert check_mlp_gradient(mlp_sig, X_s, y_s, eps=1e-6)["max_rel_error"] <= 1e-6


def test_hand_calc_b7_1_linear_and_pla() -> None:
    """Kiểm chứng B7.1: 1 bước Batch GD hồi quy logistic và 1 epoch PLA trên 6 mẫu."""
    X_6 = np.array([[2.0, 1.5], [-1.5, -1.0], [1.8, 1.2], [-1.2, -1.4], [2.2, 0.9], [-1.8, -0.8]])
    y_6 = np.array([1, 0, 1, 0, 1, 0])
    res = run_b7_1_linear_and_pla(X_6, y_6, eta_gd=0.1, lr_pla=1.0)
    assert res["gd"]["loss_before"] == pytest.approx(np.log(2.0), abs=1e-12)
    assert res["gd"]["loss_after"] < res["gd"]["loss_before"]
    assert res["gd"]["grad_rel_error"] <= 1e-6
    assert res["pla"]["n_updates"] >= 1
    assert res["pla"]["trace"][0]["updated"] is True


def test_hand_calc_b7_2_mlp_2_2_1() -> None:
    """Kiểm chứng B7.2: lan truyền thuận/ngược mạng 2-2-1 khớp sai phân hữu hạn <= 1e-6."""
    x_first = np.array([1.2, -0.7], dtype=np.float64)
    res = run_b7_2_mlp_2_2_1(x_first, y_first=1, eta=0.5)
    assert res["grad_check"]["max_rel_error"] <= 1e-6
    assert res["after_update"]["loss_after"] < res["forward"]["loss_before"]
    assert 0.0 < res["forward"]["y_hat"] < 1.0


def test_hand_calc_b7_3_pca_lda() -> None:
    """Kiểm chứng B7.3: trị riêng PCA khớp sklearn <= 1e-6 và LDA có hướng đúng chiều lớp +1."""
    X_6 = np.array([[2.1, 1.3], [-1.4, -0.8], [1.9, 1.7], [-1.1, -1.5], [2.5, 0.6], [-1.9, -1.1]])
    y_6 = np.array([1, 0, 1, 0, 1, 0])
    res = run_b7_3_pca_lda(X_6, y_6)
    sk_pca = PCA(n_components=2).fit(X_6)
    np.testing.assert_allclose(res["pca"]["eigenvalues"], sk_pca.explained_variance_, atol=1e-6)
    assert np.linalg.norm(res["pca"]["v1"]) == pytest.approx(1.0, abs=1e-12)
    assert float(np.dot(res["lda"]["w_lda_unit"], res["lda"]["m_diff"])) > 0.0


def test_r1_ranking_metrics_and_top_k() -> None:
    """Kiểm chứng chỉ số R1 (AP, ROC-AUC, Precision/Recall tại top 0.1%, 0.5%, 1.0%)."""
    y = np.zeros(1000, dtype=int)
    y[:5] = 1
    scores = np.linspace(1.0, 0.0, 1000)
    m = compute_r1_ranking_metrics(y, scores)
    assert m["ap"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["precision_at_0_5pct"] == pytest.approx(1.0)
    assert m["recall_at_0_5pct"] == pytest.approx(1.0)
    assert m["recall_at_1_0pct"] == pytest.approx(1.0)


def test_r2_cost_formula_and_threshold_selection() -> None:
    """Kiểm chứng công thức R2: sum(Amount_FN) + c * N_alert và tối ưu tau* trên val."""
    y = np.array([1, 1, 0, 0, 0], dtype=int)
    p = np.array([0.9, 0.3, 0.7, 0.2, 0.1], dtype=np.float64)
    amt = np.array([100.0, 400.0, 50.0, 20.0, 10.0], dtype=np.float64)

    assert compute_r2_cost(y, p, amt, threshold=0.5, alert_cost=5.0) == pytest.approx(410.0)
    for c in (2.0, 5.0, 10.0):
        tau_opt, cost_opt = find_optimal_r2_threshold(y, p, amt, alert_cost=c)
        assert cost_opt <= compute_r2_cost(y, p, amt, threshold=0.5, alert_cost=c) + 1e-9
        assert 0.0 <= tau_opt <= 1.0


def test_r4_pca_anomaly_normal_only() -> None:
    """Kiểm chứng R4: PCA bất thường chỉ học trên Class=0 và chấm điểm cao cho mẫu bất thường."""
    rng = np.random.default_rng(DEFAULT_SEED)
    X_norm = rng.normal(0.0, 1.0, size=(300, 6))
    X_anom = rng.normal(6.0, 1.0, size=(15, 6))
    X_tr = np.vstack([X_norm, X_anom])
    y_tr = np.array([0] * 300 + [1] * 15, dtype=int)

    det = NumpyPCAAnomaly(n_components=3).fit(X_tr, y_tr)
    np.testing.assert_allclose(det.mean_, np.mean(X_norm, axis=0), atol=1e-12)
    s_norm = det.score_probabilities(X_norm, mode="spe")
    s_anom = det.score_probabilities(X_anom, mode="spe")
    assert float(np.mean(s_anom)) > float(np.mean(s_norm))


def test_bootstrap_metric_ci_reproducible() -> None:
    """Kiểm chứng Bootstrap 95% (n_bootstrap=1000) tái lập theo SEED=2045."""
    rng = np.random.default_rng(DEFAULT_SEED)
    y = np.array([0] * 180 + [1] * 20, dtype=int)
    s = np.where(y == 1, rng.normal(0.75, 0.2, len(y)), rng.normal(0.25, 0.2, len(y)))
    c1 = bootstrap_metric_ci(y, s, average_precision_score, n_bootstrap=1000, seed=DEFAULT_SEED)
    c2 = bootstrap_metric_ci(y, s, average_precision_score, n_bootstrap=1000, seed=DEFAULT_SEED)
    assert c1 == c2
    assert c1[1] <= c1[0] <= c1[2]
