"""Kiểm thử lõi cho đồ án HMNC_BCCD_N19_De1 (SEED=2045, tính tay B7, R1/R2/R4, gradient <= 1e-6)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import DEFAULT_SEED, GROUP_ID  # noqa: E402
from src.evaluate import (  # noqa: E402
    NumpyPCAAnomaly,
    _logistic_loss_and_grad_np,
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
    """Kiểm tra sai phân hữu hạn <= 1e-6 cho cả Logistic Regression (NumPy) và MLP (BP1-BP4)."""
    rng = np.random.default_rng(DEFAULT_SEED)
    X_s = rng.normal(0.0, 1.0, size=(10, 5)).astype(np.float64)
    y_s = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 0], dtype=np.int64)

    # 1. Logistic Regression (NumPy thuần) — dùng src.optim_linear nếu đã triển khai
    X_aug = np.hstack([X_s, np.ones((X_s.shape[0], 1), dtype=np.float64)])
    w = rng.normal(0.0, 0.2, size=(X_aug.shape[1],)).astype(np.float64)
    try:
        from src.optim_linear import check_logistic_gradient

        rel_err_lr = check_logistic_gradient(X_aug, y_s, w)
    except NotImplementedError:
        _, g_ana = _logistic_loss_and_grad_np(X_aug, y_s.astype(np.float64), w, l2_reg=1e-3, pos_weight=5.0)
        eps = 1e-7
        g_num = np.zeros_like(w)
        for j in range(w.size):
            wp, wm = w.copy(), w.copy()
            wp[j] += eps
            wm[j] -= eps
            lp, _ = _logistic_loss_and_grad_np(X_aug, y_s.astype(np.float64), wp, l2_reg=1e-3, pos_weight=5.0)
            lm, _ = _logistic_loss_and_grad_np(X_aug, y_s.astype(np.float64), wm, l2_reg=1e-3, pos_weight=5.0)
            g_num[j] = (lp - lm) / (2.0 * eps)
        rel_err_lr = float(np.linalg.norm(g_ana - g_num) / max(np.linalg.norm(g_ana), np.linalg.norm(g_num), 1e-12))
    assert rel_err_lr <= 1e-6

    # 2. MLP nhiều tầng (NumPy thuần)
    mlp = NumpyMLP([5, 6, 3, 1], activation="tanh", init_method="xavier", l2_reg=1e-3, pos_weight=3.0, seed=DEFAULT_SEED)
    errs_mlp = check_mlp_gradient(mlp, X_s, y_s, eps=1e-6)
    assert errs_mlp["max_rel_error"] <= 1e-6


def test_hand_calc_b7_1_linear_and_pla() -> None:
    """Kiểm chứng B7.1: 1 bước Batch GD hồi quy logistic và 1 epoch PLA trên 6 mẫu."""
    X_6 = np.array([[2.0, 1.5], [-1.5, -1.0], [1.8, 1.2], [-1.2, -1.4], [2.2, 0.9], [-1.8, -0.8]])
    y_6 = np.array([1, 0, 1, 0, 1, 0])
    res = run_b7_1_linear_and_pla(X_6, y_6, eta_gd=0.1, lr_pla=1.0)
    assert res["gd"]["loss_before"] == pytest.approx(np.log(2.0), abs=1e-12)
    assert res["gd"]["loss_after"] < res["gd"]["loss_before"]
    assert res["gd"]["grad_rel_error"] <= 1e-6
    assert res["pla"]["n_updates"] >= 1
    assert res["pla"]["trace"][0]["updated"] is True  # mẫu đầu margin=0 bị tính sai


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

    # Tại tau = 0.5: dự báo [1, 0, 1, 0, 0] -> FN = index 1 (400), N_alert = 2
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
    # Mean phải khớp CHỈ với 300 mẫu hợp lệ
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
