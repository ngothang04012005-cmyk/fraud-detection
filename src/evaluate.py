"""Tạ Huy Hoàng — B8 (R1, R2, R4) & B9: Đánh giá, Tối ưu chi phí, PCA Bất thường, Bootstrap 95% và Phân tích lỗi.

Yêu cầu B8–B9 & Đề 1 (phối hợp đầu ra R3 từ Nguyễn Ngọc Bình):
    - R1: Đường Precision–Recall & ROC của mọi mô hình; AP (chỉ số chính), ROC-AUC;
          Precision và Recall khi cảnh báo 0,1%, 0,5% và 1,0% giao dịch điểm cao nhất.
    - R2: Ngưỡng chi phí phụ thuộc Amount: Chi phí(tau) = sum(Amount_FN) + c * N_alert với c in {2, 5, 10};
          chọn tau* tối ưu CHỈ trên val, báo cáo trên test; so sánh với tau=0,5 và ngưỡng max-F1 (val).
    - R3 (tích hợp kết quả từ src/mlp.py): Tổng hợp đối chiếu xác suất & điểm Brier của
          trọng số lớp, undersampling (hiệu chỉnh Dal Pozzolo [4]) và SMOTE trước/sau hiệu chỉnh.
    - R4: Phát hiện bất thường bằng PCA (tự cài bằng NumPy thuần, CHỈ học trên giao dịch hợp lệ
          Class = 0 của train; sai số tái tạo SPE/Q & Hotelling T^2);
          khảo sát giảm dần tỉ lệ nhãn gian lận trên train (100%, 50%, 25%, 10%, 5%, >= 5 hạt giống).
    - B9: Đánh giá tập test ĐÚNG 1 LẦN sau khi chốt mô hình & ngưỡng trên val;
          khoảng tin cậy Bootstrap 95% (>= 1.000 lần lặp, SEED = 2045);
          phân tích lỗi FN/FP và trả lời định lượng 4 câu hỏi nghiên cứu R1–R4.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src import (
    DEFAULT_SEED,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    ensure_result_dirs,
)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORT_DIR = PROJECT_ROOT / "report"
COST_LEVELS = (2.0, 5.0, 10.0)
TOP_K_FRACTIONS = (0.001, 0.005, 0.01)
LABEL_FRACTIONS = (1.0, 0.5, 0.25, 0.1, 0.05)


# =============================================================================
# 1. Hàm toán học & chỉ số R1, R2, R3, Bootstrap 95% (NumPy thuần)
# =============================================================================


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm sigmoid ổn định số trên float64."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + exp(x)) ổn định số."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.maximum(x_arr, 0.0) + np.log1p(np.exp(-np.abs(x_arr)))


def calibrate_undersampling_prob(p_s: np.ndarray, beta: float) -> np.ndarray:
    """Hiệu chỉnh xác suất sau undersampling theo Dal Pozzolo et al. [4]."""
    p_arr = np.asarray(p_s, dtype=np.float64)
    denom = beta * p_arr - p_arr + 1.0
    return np.divide(beta * p_arr, denom, out=np.zeros_like(p_arr), where=denom > 0.0)


def compute_r1_ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """R1: AP (chỉ số chính), ROC-AUC, Brier và Precision/Recall tại top 0,1%, 0,5%, 1,0%."""
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    n = len(y_bin)
    n_pos = int(np.sum(y_bin == 1))

    ap = float(average_precision_score(y_bin, scores)) if n_pos > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_bin, scores))
        if (0 < n_pos < n)
        else 0.5
    )
    scores_clip = np.clip(scores, 0.0, 1.0)
    brier = float(brier_score_loss(y_bin, scores_clip))

    out: dict[str, float] = {
        "ap": ap,
        "roc_auc": roc_auc,
        "brier": brier,
    }
    # Sắp xếp giảm dần theo điểm dự báo (tie-breaking ổn định bằng mergesort)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]

    for frac in TOP_K_FRACTIONS:
        tag = f"{frac * 100:.1f}pct".replace(".", "_")
        k = max(1, int(np.ceil(frac * n)))
        tp_k = int(np.sum(y_sorted[:k] == 1))
        out[f"precision_at_{tag}"] = float(tp_k / k)
        out[f"recall_at_{tag}"] = float(tp_k / n_pos) if n_pos > 0 else 0.0
        out[f"alerts_at_{tag}"] = float(k)
    return out


def compute_r2_cost(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    alert_cost: float,
) -> float:
    """R2: Chi phí(tau) = sum(Amount_FN) + c * N_alert."""
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    amt = np.asarray(amounts, dtype=np.float64).ravel()
    pred = scores >= float(threshold)
    fn_mask = (y_bin == 1) & (~pred)
    n_alert = int(np.sum(pred))
    return float(np.sum(amt[fn_mask]) + float(alert_cost) * n_alert)


def compute_r2_breakdown(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    alert_cost: float,
) -> dict[str, float]:
    """Chi tiết các thành phần của hàm chi phí R2 tại một ngưỡng cố định."""
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    amt = np.asarray(amounts, dtype=np.float64).ravel()
    pred = scores >= float(threshold)
    tp = int(np.sum((y_bin == 1) & pred))
    fp = int(np.sum((y_bin == 0) & pred))
    fn_mask = (y_bin == 1) & (~pred)
    fn = int(np.sum(fn_mask))
    n_alert = tp + fp
    amt_fn = float(np.sum(amt[fn_mask]))
    total_cost = amt_fn + float(alert_cost) * n_alert
    return {
        "threshold": float(threshold),
        "total_cost": float(total_cost),
        "amount_fn": amt_fn,
        "alert_cost_total": float(alert_cost) * n_alert,
        "n_alert": float(n_alert),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
    }


def _candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Sinh lưới ngưỡng ứng viên phong phú trên phân phối điểm của tập val."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    s_min, s_max = float(np.min(s)), float(np.max(s))
    cands = [
        np.quantile(s, np.linspace(0.0, 1.0, 501)),
        np.geomspace(1e-6, 1.0, 150),
        np.array([0.0, 0.5, 1.0, s_min, s_max]),
    ]
    return np.unique(np.concatenate(cands))


def find_optimal_r2_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    amounts_val: np.ndarray,
    alert_cost: float,
) -> tuple[float, float]:
    """Tìm ngưỡng tau* tối thiểu hóa chi phí R2 CHỈ trên tập val."""
    cands = _candidate_thresholds(p_val)
    best_tau = 0.5
    best_cost = float("inf")
    for tau in cands:
        cost = compute_r2_cost(y_val, p_val, amounts_val, float(tau), alert_cost)
        if cost < best_cost:
            best_cost = cost
            best_tau = float(tau)
    return best_tau, best_cost


def find_max_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float]:
    """Tìm ngưỡng tau_maxF1 tối đa hóa F1 CHỈ trên tập val."""
    y_bin = np.asarray(y_val, dtype=np.int64).ravel()
    scores = np.asarray(p_val, dtype=np.float64).ravel()
    if int(np.sum(y_bin == 1)) == 0:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(y_bin, scores)
    if len(thresholds) == 0:
        return 0.5, 0.0
    p_t = precision[:-1]
    r_t = recall[:-1]
    denom = p_t + r_t
    f1 = np.divide(2.0 * p_t * r_t, denom, out=np.zeros_like(denom), where=denom > 0.0)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Tính ước lượng điểm và khoảng tin cậy 95% bằng bootstrap phân tầng (>= 1.000 lần lặp)."""
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap cần >= 100 để ước lượng khoảng tin cậy ổn định.")
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    point = float(metric_fn(y_bin, scores))

    pos_idx = np.flatnonzero(y_bin == 1)
    neg_idx = np.flatnonzero(y_bin != 1)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    samples = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        p_draw = rng.choice(pos_idx, size=n_pos, replace=True)
        n_draw = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([p_draw, n_draw])
        samples[b] = float(metric_fn(y_bin[idx], scores[idx]))

    ci_low, ci_high = np.percentile(samples, [2.5, 97.5])
    return point, float(ci_low), float(ci_high)


# =============================================================================
# 2. Mô hình nền thuần NumPy (dùng cho R4 & đồng bộ khi module khác chưa hoàn thiện)
# =============================================================================


def _logistic_loss_and_grad_np(
    X_aug: np.ndarray,
    y: np.ndarray,
    w_tilde: np.ndarray,
    l2_reg: float = 1e-4,
    pos_weight: float = 1.0,
) -> tuple[float, np.ndarray]:
    """BCE có trọng số lớp + L2 (không phạt bias) và gradient giải tích trên float64."""
    z = X_aug @ w_tilde
    p = _sigmoid(z)
    weights = np.where(y == 1.0, float(pos_weight), 1.0)
    w_sum = float(np.sum(weights))
    bce = np.sum(weights * (_softplus(z) - y * z)) / max(w_sum, 1e-12)
    reg = 0.5 * float(l2_reg) * float(np.dot(w_tilde[:-1], w_tilde[:-1]))
    loss = float(bce + reg)

    grad = (X_aug.T @ (weights * (p - y))) / max(w_sum, 1e-12)
    grad[:-1] += float(l2_reg) * w_tilde[:-1]
    return loss, grad


def _fit_logistic_momentum_np(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lr: float = 0.15,
    l2_reg: float = 1e-4,
    pos_weight: float = 1.0,
    batch_size: int = 1024,
    epochs: int = 12,
    beta: float = 0.9,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Huấn luyện Hồi quy Logistic thuần NumPy bằng Mini-batch Momentum."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64).ravel()
    n, d = X_arr.shape
    X_aug = np.hstack([X_arr, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    v = np.zeros(d + 1, dtype=np.float64)

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y_arr == 1.0)
    neg_idx = np.flatnonzero(y_arr != 1.0)
    use_strat = len(pos_idx) > 0 and len(neg_idx) > 0

    for _ in range(epochs):
        if use_strat:
            perm_neg = rng.permutation(neg_idx)
            n_batches = max(1, int(np.ceil(len(perm_neg) / max(1, batch_size - 4))))
            neg_splits = np.array_split(perm_neg, n_batches)
            for neg_b in neg_splits:
                k_pos = min(len(pos_idx), max(2, int(round(0.02 * len(neg_b)))))
                pos_b = rng.choice(pos_idx, size=k_pos, replace=len(pos_idx) < k_pos)
                idx = np.concatenate([neg_b, pos_b])
                _, grad = _logistic_loss_and_grad_np(X_aug[idx], y_arr[idx], w, l2_reg=l2_reg, pos_weight=pos_weight)
                v = beta * v + grad
                w -= lr * v
        else:
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                _, grad = _logistic_loss_and_grad_np(X_aug[idx], y_arr[idx], w, l2_reg=l2_reg, pos_weight=1.0)
                v = beta * v + grad
                w -= lr * v
    return w


def _predict_logistic_np(X: np.ndarray, w_tilde: np.ndarray) -> np.ndarray:
    """Dự báo xác suất từ hồi quy logistic thuần NumPy."""
    X_arr = np.asarray(X, dtype=np.float64)
    X_aug = np.hstack([X_arr, np.ones((X_arr.shape[0], 1), dtype=np.float64)])
    return _sigmoid(X_aug @ w_tilde)


def _fit_pocket_np(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_epochs: int = 8,
    max_samples: int = 4000,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, float]:
    """Pocket Perceptron thuần NumPy (nhãn ±1, x_tilde=(x,1), w0=0) cho so sánh B9."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_pm1 = np.where(np.asarray(y_train, dtype=np.int64).ravel() == 1, 1, -1)
    rng = np.random.default_rng(seed)

    # Giữ toàn bộ mẫu gian lận và lấy mẫu ngẫu nhiên hợp lệ để huấn luyện Pocket cân đối, nhanh gọn
    pos_idx = np.flatnonzero(y_pm1 == 1)
    neg_idx = np.flatnonzero(y_pm1 == -1)
    n_neg_keep = min(len(neg_idx), max(len(pos_idx) * 10, max_samples - len(pos_idx)))
    chosen_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False) if n_neg_keep < len(neg_idx) else neg_idx
    idx = np.concatenate([pos_idx, chosen_neg])
    X_sub = np.hstack([X_arr[idx], np.ones((len(idx), 1), dtype=np.float64)])
    y_sub = y_pm1[idx]

    w = np.zeros(X_sub.shape[1], dtype=np.float64)
    w_pocket = w.copy()
    best_err = len(y_sub) + 1

    for _ in range(max_epochs):
        perm = rng.permutation(len(y_sub))
        for i in perm:
            if y_sub[i] * np.dot(w, X_sub[i]) <= 0.0:
                w = w + y_sub[i] * X_sub[i]
                margins = y_sub * (X_sub @ w)
                err = int(np.sum(margins <= 0.0))
                if err < best_err:
                    best_err = err
                    w_pocket = w.copy()
        if best_err == 0:
            break

    margins_all = X_sub @ w_pocket
    scale = max(float(np.std(margins_all)), 1e-6)
    return w_pocket, scale


class NumpyPCAAnomaly:
    """R4: Bộ phát hiện bất thường PCA thuần NumPy, CHỈ học trên giao dịch hợp lệ (Class = 0)."""

    def __init__(self, variance_ratio: float = 0.95, n_components: int | None = None) -> None:
        self.variance_ratio = float(variance_ratio)
        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.k_: int = 0
        self.spe_scale_: float = 1.0
        self.t2_scale_: float = 1.0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray | None = None) -> "NumpyPCAAnomaly":
        """Học PCA CHỈ từ giao dịch hợp lệ (Class = 0) của tập train."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        if y_train is not None:
            mask_norm = np.asarray(y_train, dtype=np.int64).ravel() == 0
            X_norm = X_arr[mask_norm]
        else:
            X_norm = X_arr
        if X_norm.shape[0] < 2:
            raise ValueError("Cần ít nhất 2 mẫu hợp lệ (Class = 0) để khớp PCA bất thường.")

        self.mean_ = np.mean(X_norm, axis=0)
        Xc = X_norm - self.mean_
        cov = (Xc.T @ Xc) / float(X_norm.shape[0] - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        if self.n_components is not None:
            k = max(1, min(int(self.n_components), X_norm.shape[1]))
        else:
            total = max(float(np.sum(eigvals)), 1e-12)
            cum_ratio = np.cumsum(eigvals) / total
            k = int(np.searchsorted(cum_ratio, self.variance_ratio) + 1)
            k = max(1, min(k, X_norm.shape[1] - 1 if X_norm.shape[1] > 1 else 1))

        self.k_ = k
        self.eigenvalues_ = np.maximum(eigvals[:k], 1e-9)
        self.components_ = eigvecs[:, :k]

        # Chuẩn hóa thang điểm chỉ dựa trên phân vị 99% của chính mẫu hợp lệ train
        spe_norm, t2_norm = self.raw_scores(X_norm)
        self.spe_scale_ = max(float(np.quantile(spe_norm, 0.99)), 1e-6)
        self.t2_scale_ = max(float(np.quantile(t2_norm, 0.99)), 1e-6)
        return self

    def raw_scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Trả về cặp điểm bất thường thô (SPE Q, Hotelling T^2)."""
        assert self.mean_ is not None and self.components_ is not None and self.eigenvalues_ is not None
        Xc = np.asarray(X, dtype=np.float64) - self.mean_
        Z = Xc @ self.components_
        X_recon = Z @ self.components_.T
        spe_q = np.sum((Xc - X_recon) ** 2, axis=1)
        t2 = np.sum((Z ** 2) / self.eigenvalues_, axis=1)
        return spe_q, t2

    def score_probabilities(self, X: np.ndarray, mode: str = "spe") -> np.ndarray:
        """Ánh xạ đơn điệu điểm bất thường về [0, 1] dùng thang đo fit trên train[Class=0]."""
        spe_q, t2 = self.raw_scores(X)
        if mode == "spe":
            norm_s = spe_q / self.spe_scale_
        elif mode == "t2":
            norm_s = t2 / self.t2_scale_
        else:
            norm_s = 0.5 * (spe_q / self.spe_scale_ + t2 / self.t2_scale_)
        # Ánh xạ đơn điệu: norm_s = 1 (phân vị 99% mẫu hợp lệ) -> 0.5
        return _sigmoid(1.5 * (norm_s - 1.0))


# =============================================================================
# 3. Thực nghiệm R1, R2, R4, Bootstrap 95% và Phân tích lỗi (B8–B9)
# =============================================================================


def _load_or_train_mlp_predictions(splits, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Tải xác suất MLP từ outputs/task3_mlp_predictions.npz (nếu có) hoặc huấn luyện lại bằng src/mlp.py."""
    handoff_npz = OUTPUTS_DIR / "task3_mlp_predictions.npz"
    if handoff_npz.exists():
        data = np.load(handoff_npz)
        p_val = np.asarray(data["best_mlp_val_prob"], dtype=np.float64)
        p_test = np.asarray(data["best_mlp_test_prob"], dtype=np.float64)
        if len(p_val) == len(splits.y_val) and len(p_test) == len(splits.y_test):
            return p_val, p_test, "outputs/task3_mlp_predictions.npz"

    from src.mlp import NumpyMLP

    d_in = splits.X_train.shape[1]
    mlp_model = NumpyMLP(
        layer_sizes=[d_in, 64, 32, 1],
        activation="relu",
        init_method="he",
        l2_reg=1e-4,
        pos_weight=1.0,
        seed=seed,
    )
    mlp_model.fit(
        splits.X_train,
        splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        lr=1e-3,
        optimizer="adam",
        batch_size=1024,
        epochs=18,
        patience=5,
    )
    return (
        mlp_model.predict_proba(splits.X_val),
        mlp_model.predict_proba(splits.X_test),
        "NumpyMLP (huấn luyện trực tiếp)",
    )


def _run_r4_label_scarcity(
    splits,
    pca_spe_ap_val: float,
    pca_spe_ap_test: float,
    seed: int,
    n_seeds: int = 5,
    is_fast: bool = False,
) -> pd.DataFrame:
    """R4: Khảo sát suy giảm AP khi giảm tỉ lệ nhãn gian lận (100%, 50%, 25%, 10%, 5%; >= 5 seeds)."""
    from src.mlp import NumpyMLP

    y_tr = splits.y_train
    pos_idx = np.flatnonzero(y_tr == 1)
    neg_idx = np.flatnonzero(y_tr == 0)
    d_in = splits.X_train.shape[1]

    rows: list[dict[str, Any]] = []
    epochs_mlp = 5 if is_fast else 8
    epochs_lr = 6 if is_fast else 10

    for frac in LABEL_FRACTIONS:
        k_pos = max(2, int(round(frac * len(pos_idx))))
        aps_lr_val: list[float] = []
        aps_mlp_val: list[float] = []

        for s_off in range(n_seeds):
            cur_seed = seed + s_off
            rng = np.random.default_rng(cur_seed)
            keep_pos = rng.choice(pos_idx, size=k_pos, replace=False) if k_pos < len(pos_idx) else pos_idx
            # Giữ toàn bộ mẫu hợp lệ + phần nhãn gian lận được phép quan sát
            sub_idx = np.concatenate([neg_idx, keep_pos])
            X_sub = splits.X_train[sub_idx]
            y_sub = y_tr[sub_idx]

            w_lr = _fit_logistic_momentum_np(
                X_sub, y_sub, lr=0.15, l2_reg=1e-4, pos_weight=1.0, batch_size=1024, epochs=epochs_lr, seed=cur_seed
            )
            p_lr_val = _predict_logistic_np(splits.X_val, w_lr)
            aps_lr_val.append(float(average_precision_score(splits.y_val, p_lr_val)))

            mlp = NumpyMLP(
                layer_sizes=[d_in, 32, 16, 1],
                activation="relu",
                init_method="he",
                l2_reg=1e-4,
                pos_weight=1.0,
                seed=cur_seed,
            )
            mlp.fit(
                X_sub,
                y_sub,
                X_val=splits.X_val,
                y_val=splits.y_val,
                lr=1e-3,
                optimizer="adam",
                batch_size=1024,
                epochs=epochs_mlp,
                patience=3,
            )
            p_mlp_val = mlp.predict_proba(splits.X_val)
            aps_mlp_val.append(float(average_precision_score(splits.y_val, p_mlp_val)))

        rows.append(
            {
                "fraud_label_fraction": float(frac),
                "fraud_label_pct": f"{int(round(frac * 100))}%",
                "n_fraud_train_used": int(k_pos),
                "n_seeds": int(n_seeds),
                "logistic_val_ap_mean": float(np.mean(aps_lr_val)),
                "logistic_val_ap_std": float(np.std(aps_lr_val)),
                "mlp_val_ap_mean": float(np.mean(aps_mlp_val)),
                "mlp_val_ap_std": float(np.std(aps_mlp_val)),
                "pca_spe_val_ap_ref": float(pca_spe_ap_val),
                "pca_spe_test_ap_ref": float(pca_spe_ap_test),
            }
        )

    return pd.DataFrame(rows)


def _plot_r1_pr_roc(y_test: np.ndarray, test_scores: dict[str, np.ndarray]) -> Path:
    """Hình 6.1: Đường cong Precision–Recall và ROC của mọi mô hình trên tập test."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    prevalence = float(np.mean(y_test))

    for name, scores in test_scores.items():
        if name == "Random Baseline":
            continue
        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        axes[0].plot(rec, prec, linewidth=2.0, label=f"{name} (AP={ap:.4f})")
        axes[1].plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC={auc:.4f})")

    axes[0].axhline(prevalence, color="gray", linestyle="--", linewidth=1.2, label=f"Random (AP={prevalence:.4f})")
    axes[0].set_title("R1 — Đường cong Precision–Recall (Tập test)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")

    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Random (AUC=0.5000)")
    axes[1].set_title("R1 — Đường cong ROC (Tập test)")
    axes[1].set_xlabel("False Positive Rate (FPR)")
    axes[1].set_ylabel("True Positive Rate (TPR / Recall)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out_path = RESULTS_FIGURES_DIR / "fig_6_1_r1_pr_roc_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_r2_cost_curves(
    best_name: str,
    y_val: np.ndarray,
    p_val: np.ndarray,
    amount_val: np.ndarray,
    df_r2_best: pd.DataFrame,
) -> Path:
    """Hình 6.2: Đường cong chi phí R2 trên val và so sánh chi phí trên test."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    taus = np.linspace(0.005, 0.995, 199)
    colors = {2.0: "#2b6cb0", 5.0: "#d69e2e", 10.0: "#e53e3e"}

    for c in COST_LEVELS:
        costs = [compute_r2_cost(y_val, p_val, amount_val, float(t), c) for t in taus]
        row = df_r2_best[df_r2_best["c"] == c].iloc[0]
        axes[0].plot(taus, costs, color=colors[c], linewidth=2.0, label=f"c = {int(c)} (τ*={row['tau_opt_val']:.3f})")
        axes[0].axvline(float(row["tau_opt_val"]), color=colors[c], linestyle=":", linewidth=1.2)

    axes[0].set_title(f"R2 — Chi phí theo ngưỡng τ trên tập val ({best_name})")
    axes[0].set_xlabel("Ngưỡng xác suất τ")
    axes[0].set_ylabel("Chi phí = Σ Amount_FN + c × N_alert")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    x = np.arange(len(COST_LEVELS))
    w = 0.26
    c_05 = [float(df_r2_best[df_r2_best["c"] == c].iloc[0]["test_cost_tau05"]) for c in COST_LEVELS]
    c_f1 = [float(df_r2_best[df_r2_best["c"] == c].iloc[0]["test_cost_maxf1"]) for c in COST_LEVELS]
    c_opt = [float(df_r2_best[df_r2_best["c"] == c].iloc[0]["test_cost_tau_opt"]) for c in COST_LEVELS]
    axes[1].bar(x - w, c_05, width=w, label="τ = 0.5", color="#e53e3e", alpha=0.88)
    axes[1].bar(x, c_f1, width=w, label="τ_maxF1 (val)", color="#ed8936", alpha=0.88)
    axes[1].bar(x + w, c_opt, width=w, label="τ* tối ưu (val)", color="#38a169", alpha=0.92)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"c = {int(c)}" for c in COST_LEVELS])
    axes[1].set_ylabel("Tổng chi phí trên tập test")
    axes[1].set_title("R2 — So sánh tổng chi phí trên tập test")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = RESULTS_FIGURES_DIR / "fig_6_2_r2_cost_curves.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_r4_scarcity(df_scarcity: pd.DataFrame) -> Path:
    """Hình 6.3: Tác động của thiếu nhãn gian lận đến AP của Logistic/MLP so với PCA bất thường."""
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    pct = df_scarcity["fraud_label_fraction"].to_numpy() * 100.0

    ax.errorbar(
        pct,
        df_scarcity["mlp_val_ap_mean"],
        yerr=df_scarcity["mlp_val_ap_std"],
        marker="o",
        linewidth=2.2,
        capsize=4,
        color="#2b6cb0",
        label="MLP (NumPy) — Mean ± Std",
    )
    ax.errorbar(
        pct,
        df_scarcity["logistic_val_ap_mean"],
        yerr=df_scarcity["logistic_val_ap_std"],
        marker="s",
        linewidth=2.0,
        capsize=4,
        color="#ed8936",
        label="Logistic (NumPy) — Mean ± Std",
    )
    pca_ref = float(df_scarcity["pca_spe_val_ap_ref"].iloc[0])
    ax.axhline(pca_ref, color="#38a169", linestyle="--", linewidth=2.0, label=f"PCA Anomaly SPE (0 nhãn, AP={pca_ref:.4f})")

    ax.set_xlabel("Tỉ lệ nhãn gian lận giữ lại trong train (%)")
    ax.set_ylabel("Validation AP (PR-AUC)")
    ax.set_title("R4 — Ảnh hưởng của thiếu nhãn gian lận (trung bình trên nhiều hạt giống)")
    ax.set_xticks(pct)
    ax.set_xticklabels([f"{int(round(x))}%" for x in pct])
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="best")

    fig.tight_layout()
    out_path = RESULTS_FIGURES_DIR / "fig_6_3_r4_label_scarcity.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_bootstrap_and_errors(
    df_boot: pd.DataFrame,
    y_test: np.ndarray,
    p_best_test: np.ndarray,
    amount_test: np.ndarray,
    tau_opt_c5: float,
    best_name: str,
) -> Path:
    """Hình 6.4: Khoảng tin cậy Bootstrap 95% (AP) và phân bố số tiền các nhóm lỗi TP/FN/FP."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    df_p = df_boot.sort_values("ap", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_p))
    ap_val = df_p["ap"].to_numpy()
    err_lo = np.maximum(0.0, ap_val - df_p["ap_ci95_low"].to_numpy())
    err_hi = np.maximum(0.0, df_p["ap_ci95_high"].to_numpy() - ap_val)
    axes[0].errorbar(ap_val, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#2b6cb0", ecolor="#2b6cb0", capsize=4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_p["model"], fontsize=8.5)
    axes[0].set_xlabel("Average Precision (AP) trên test ± Bootstrap 95% CI")
    axes[0].set_title("B9 — So sánh AP trên test (Bootstrap 95% CI)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].grid(axis="x", alpha=0.3)

    pred = p_best_test >= tau_opt_c5
    tp_amt = np.log1p(np.maximum(0.0, amount_test[(y_test == 1) & pred]))
    fn_amt = np.log1p(np.maximum(0.0, amount_test[(y_test == 1) & (~pred)]))
    fp_amt = np.log1p(np.maximum(0.0, amount_test[(y_test == 0) & pred]))

    bins = np.linspace(0.0, float(np.log1p(np.max(amount_test) + 1.0)), 28)
    if len(tp_amt) > 0:
        axes[1].hist(tp_amt, bins=bins, alpha=0.55, color="#38a169", label=f"TP (n={len(tp_amt)})", density=True)
    if len(fn_amt) > 0:
        axes[1].hist(fn_amt, bins=bins, alpha=0.6, color="#e53e3e", label=f"FN (n={len(fn_amt)})", density=True)
    if len(fp_amt) > 0:
        axes[1].hist(fp_amt, bins=bins, alpha=0.55, color="#ed8936", label=f"FP (n={len(fp_amt)})", density=True)
    axes[1].set_title(f"Phân bố log(1+Amount) của TP/FN/FP ({best_name}, c=5)")
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].set_ylabel("Mật độ")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    out_path = RESULTS_FIGURES_DIR / "fig_6_4_error_analysis.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_error_analysis(
    y_test: np.ndarray,
    p_best_test: np.ndarray,
    amount_test: np.ndarray,
    tau_opt_c5: float,
    best_name: str,
    top_k: int = 10,
) -> pd.DataFrame:
    """Trích xuất top False Negative (Amount cao nhất) và False Positive điển hình."""
    pred = p_best_test >= tau_opt_c5
    fn_idx = np.flatnonzero((y_test == 1) & (~pred))
    fp_idx = np.flatnonzero((y_test == 0) & pred)

    rows: list[dict[str, Any]] = []
    if len(fn_idx) > 0:
        fn_order = fn_idx[np.argsort(-amount_test[fn_idx])[:top_k]]
        for idx in fn_order:
            rows.append(
                {
                    "model": best_name,
                    "error_type": "False Negative (Bỏ sót)",
                    "test_index": int(idx),
                    "y_true": 1,
                    "y_prob": round(float(p_best_test[idx]), 6),
                    "tau_opt_c5": round(float(tau_opt_c5), 6),
                    "amount": round(float(amount_test[idx]), 2),
                    "note": "Thiệt hại trực tiếp bằng toàn bộ Amount do không cảnh báo.",
                }
            )
    if len(fp_idx) > 0:
        fp_order = fp_idx[np.argsort(-p_best_test[fp_idx])[:top_k]]
        for idx in fp_order:
            rows.append(
                {
                    "model": best_name,
                    "error_type": "False Positive (Cảnh báo nhầm)",
                    "test_index": int(idx),
                    "y_true": 0,
                    "y_prob": round(float(p_best_test[idx]), 6),
                    "tau_opt_c5": round(float(tau_opt_c5), 6),
                    "amount": round(float(amount_test[idx]), 2),
                    "note": "Xác suất cao nhưng nhãn thực tế hợp lệ; phát sinh chi phí xử lý c.",
                }
            )
    return pd.DataFrame(rows)


def _write_markdown_report(
    best_name: str,
    df_boot: pd.DataFrame,
    df_r2_best: pd.DataFrame,
    df_scarcity: pd.DataFrame,
    df_pca: pd.DataFrame,
    r3_note: str,
    df_errors: pd.DataFrame,
    seed: int,
) -> Path:
    """Sinh báo cáo phân tích lỗi & tổng kết định lượng R1–R4 từ số liệu thực chạy."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORT_DIR / "phan_tich_loi_va_ket_luan.md"

    best_row = df_boot[df_boot["model"] == best_name].iloc[0]
    rand_row = df_boot[df_boot["model"] == "Random Baseline"].iloc[0]
    pca_spe_row = df_pca[df_pca["model"] == "PCA Anomaly (SPE Q)"].iloc[0]
    s_100 = df_scarcity[df_scarcity["fraud_label_fraction"] == 1.0].iloc[0]
    s_5 = df_scarcity[df_scarcity["fraud_label_fraction"] == 0.05].iloc[0]

    r2_lines = []
    for _, r in df_r2_best.iterrows():
        s05 = f"giảm {r['pct_save_vs_tau05']:.2f}%" if r["pct_save_vs_tau05"] >= 0 else f"tăng nhẹ {-r['pct_save_vs_tau05']:.2f}%"
        sf1 = f"giảm {r['pct_save_vs_maxf1']:.2f}%" if r["pct_save_vs_maxf1"] >= 0 else f"tăng nhẹ {-r['pct_save_vs_maxf1']:.2f}%"
        r2_lines.append(
            f"- `c = {int(r['c'])}`: `τ* = {r['tau_opt_val']:.4f}` (tìm trên `val`) cho chi phí `test` = "
            f"**{r['test_cost_tau_opt']:.2f}** vs `τ=0.5` (**{r['test_cost_tau05']:.2f}**, {s05}) vs "
            f"`τ_maxF1` (**{r['test_cost_maxf1']:.2f}**, {sf1})."
        )

    n_fn = int(np.sum(df_errors["error_type"].str.startswith("False Negative"))) if not df_errors.empty else 0
    n_fp = int(np.sum(df_errors["error_type"].str.startswith("False Positive"))) if not df_errors.empty else 0

    content = f"""# Phân tích lỗi & Tổng kết định lượng R1–R4 (Tạ Huy Hoàng)

- **Dự án:** `HMNC_BCCD_N19_De1` — Phát hiện giao dịch gian lận thẻ tín dụng
- **Hạt giống tái lập:** `SEED = {seed}`
- **Mô hình tốt nhất trên `val`:** `{best_name}`
- **Nguyên tắc:** Tập `test` chỉ được đánh giá **đúng 1 lần** sau khi chốt mô hình và ngưỡng trên `val`.

## 1. Trả lời định lượng 4 câu hỏi nghiên cứu

### R1 — Hệ thống chỉ số xếp hạng cho dữ liệu cực lệch
- Mô hình tốt nhất `{best_name}` đạt trên `test`:
  - `AP (PR-AUC)` = **{best_row['ap']:.4f}** (Bootstrap 95% CI: `[{best_row['ap_ci95_low']:.4f}, {best_row['ap_ci95_high']:.4f}]`)
  - `ROC-AUC` = **{best_row['roc_auc']:.4f}** (Bootstrap 95% CI: `[{best_row['roc_auc_ci95_low']:.4f}, {best_row['roc_auc_ci95_high']:.4f}]`)
- So với đường cơ sở ngẫu nhiên (`Random Baseline`): `AP` = **{rand_row['ap']:.4f}**, `ROC-AUC` = **{rand_row['roc_auc']:.4f}**.
- Bảng đầy đủ `Precision`/`Recall` tại top `0,1%`, `0,5%`, `1,0%` xem tại `results/tables/table_6_1_r1_ranking_metrics.csv`.

### R2 — Ngưỡng quyết định tối ưu theo chi phí phụ thuộc `Amount`
{chr(10).join(r2_lines)}

### R3 — Xử lý mất cân bằng và hiệu chỉnh xác suất
{r3_note}

### R4 — Phát hiện bất thường bằng PCA & thiếu nhãn gian lận
- `PCA Anomaly (SPE Q)` (khớp **chỉ trên `train[Class == 0]`**) đạt `test AP` = **{pca_spe_row['test_ap']:.4f}**, `test ROC-AUC` = **{pca_spe_row['test_roc_auc']:.4f}**.
- Khi giảm nhãn gian lận trong `train` từ `100%` xuống `5%` (trung bình `{int(s_100['n_seeds'])}` hạt giống):
  - `MLP (NumPy)`: `val AP` từ **{s_100['mlp_val_ap_mean']:.4f}** ± {s_100['mlp_val_ap_std']:.4f} xuống **{s_5['mlp_val_ap_mean']:.4f}** ± {s_5['mlp_val_ap_std']:.4f}.
  - `Logistic (NumPy)`: `val AP` từ **{s_100['logistic_val_ap_mean']:.4f}** ± {s_100['logistic_val_ap_std']:.4f} xuống **{s_5['logistic_val_ap_mean']:.4f}** ± {s_5['logistic_val_ap_std']:.4f}.

## 2. Phân tích lỗi (`FN` / `FP`) & Hạn chế
- Đã trích xuất **{n_fn}** ca `False Negative` thiệt hại lớn nhất và **{n_fp}** ca `False Positive` điển hình tại `results/tables/table_6_6_error_analysis_fn_fp.csv`.
- **Hạn chế kỹ thuật của bộ dữ liệu ULB:** Không có mã thẻ (`cc_num`), mã cửa hàng (`merchant`) hay chuỗi lịch sử giao dịch theo từng khách hàng, nên mô hình không thể khai thác đặc trưng hành vi cá nhân hóa hay tần suất trượt theo chủ thẻ.
- **Khuyến nghị vận hành:** Dùng ngưỡng `τ*` tối ưu theo đúng chi phí xử lý cảnh báo `c` của đơn vị (ưu tiên `τ*` tìm trên `val` và hiệu chỉnh xác suất nếu dùng undersampling/class weight).
"""
    out_path.write_text(content, encoding="utf-8")
    return out_path


def run(
    seed: int = DEFAULT_SEED,
    data_path: Path | None = None,
    n_bootstrap: int = 1000,
    n_scarcity_seeds: int = 5,
    fast: bool = False,
) -> dict[str, Any]:
    """Điểm vào chạy toàn bộ đánh giá R1–R4, bootstrap 95% và phân tích lỗi (Tạ Huy Hoàng)."""
    t0 = time.perf_counter()
    ensure_result_dirs()
    from src.mlp import load_prepared_splits

    print(f"[evaluate] === Bắt đầu Đánh giá R1–R4 & B9 (Tạ Huy Hoàng) | SEED = {seed} ===")
    splits = load_prepared_splits(data_path=data_path, seed=seed)
    print(
        f"[evaluate] Dữ liệu ({splits.source}): Train={splits.X_train.shape} | "
        f"Val={splits.X_val.shape} | Test={splits.X_test.shape}"
    )

    # ------------------------------------------------------------------
    # Bước 1: Huấn luyện / nạp mọi mô hình (chỉ dùng train & val!)
    # ------------------------------------------------------------------
    val_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}

    prev_train = float(np.mean(splits.y_train))
    val_scores["Random Baseline"] = np.full(len(splits.y_val), prev_train, dtype=np.float64)
    test_scores["Random Baseline"] = np.full(len(splits.y_test), prev_train, dtype=np.float64)

    # Logistic Regression (NumPy thuần - Mini-batch Momentum)
    w_lr = _fit_logistic_momentum_np(
        splits.X_train,
        splits.y_train,
        lr=0.15,
        l2_reg=1e-4,
        pos_weight=1.0,
        batch_size=1024,
        epochs=6 if fast else 12,
        seed=seed,
    )
    val_scores["Logistic (NumPy)"] = _predict_logistic_np(splits.X_val, w_lr)
    test_scores["Logistic (NumPy)"] = _predict_logistic_np(splits.X_test, w_lr)

    # Pocket Perceptron (NumPy thuần)
    w_pocket, scale_pocket = _fit_pocket_np(
        splits.X_train, splits.y_train, max_epochs=5 if fast else 8, seed=seed
    )
    X_val_aug = np.hstack([splits.X_val, np.ones((len(splits.X_val), 1), dtype=np.float64)])
    X_test_aug = np.hstack([splits.X_test, np.ones((len(splits.X_test), 1), dtype=np.float64)])
    val_scores["Pocket (NumPy)"] = _sigmoid((X_val_aug @ w_pocket) / scale_pocket)
    test_scores["Pocket (NumPy)"] = _sigmoid((X_test_aug @ w_pocket) / scale_pocket)

    # MLP (NumPy thuần — ưu tiên nạp bàn giao từ src/mlp.py)
    p_mlp_val, p_mlp_test, mlp_src = _load_or_train_mlp_predictions(splits, seed=seed)
    print(f"[evaluate] Nguồn dự đoán MLP: {mlp_src}")
    val_scores["MLP (NumPy)"] = p_mlp_val
    test_scores["MLP (NumPy)"] = p_mlp_test

    # PCA Anomaly (NumPy thuần — CHỈ học trên train[Class == 0])
    pca_anom = NumpyPCAAnomaly(variance_ratio=0.95).fit(splits.X_train, splits.y_train)
    val_scores["PCA Anomaly (SPE Q)"] = pca_anom.score_probabilities(splits.X_val, mode="spe")
    test_scores["PCA Anomaly (SPE Q)"] = pca_anom.score_probabilities(splits.X_test, mode="spe")
    val_scores["PCA Anomaly (Hotelling T2)"] = pca_anom.score_probabilities(splits.X_val, mode="t2")
    test_scores["PCA Anomaly (Hotelling T2)"] = pca_anom.score_probabilities(splits.X_test, mode="t2")

    # ------------------------------------------------------------------
    # Bước 2: CHỐT mô hình tốt nhất và mọi ngưỡng CHỈ trên tập val
    # ------------------------------------------------------------------
    model_names = list(val_scores.keys())
    val_r1_by_model = {m: compute_r1_ranking_metrics(splits.y_val, val_scores[m]) for m in model_names}
    supervised_candidates = [m for m in model_names if m != "Random Baseline"]
    best_model_name = max(supervised_candidates, key=lambda m: val_r1_by_model[m]["ap"])
    print(
        f"[evaluate] Chốt mô hình tốt nhất trên val: {best_model_name} "
        f"(val AP={val_r1_by_model[best_model_name]['ap']:.4f})"
    )

    locked_thresholds: dict[str, dict[str, Any]] = {}
    for m in model_names:
        tau_f1, _ = find_max_f1_threshold(splits.y_val, val_scores[m])
        tau_opts = {}
        val_costs_opt = {}
        for c in COST_LEVELS:
            t_opt, c_opt = find_optimal_r2_threshold(splits.y_val, val_scores[m], splits.amount_val, c)
            tau_opts[c] = t_opt
            val_costs_opt[c] = c_opt
        locked_thresholds[m] = {
            "tau_maxf1": tau_f1,
            "tau_opt": tau_opts,
            "val_costs_opt": val_costs_opt,
        }

    # ------------------------------------------------------------------
    # Bước 3: Đánh giá tập TEST ĐÚNG 1 LẦN (R1, R2, R4, Bootstrap 95%)
    # ------------------------------------------------------------------
    r1_rows: list[dict[str, Any]] = []
    r2_rows: list[dict[str, Any]] = []
    boot_rows: list[dict[str, Any]] = []
    pca_rows: list[dict[str, Any]] = []

    for m in model_names:
        vm = val_r1_by_model[m]
        tm = compute_r1_ranking_metrics(splits.y_test, test_scores[m])
        r1_rows.append(
            {
                "model": m,
                "val_ap": vm["ap"],
                "val_roc_auc": vm["roc_auc"],
                "val_brier": vm["brier"],
                "test_ap": tm["ap"],
                "test_roc_auc": tm["roc_auc"],
                "test_brier": tm["brier"],
                "test_precision_at_0_1pct": tm["precision_at_0_1pct"],
                "test_recall_at_0_1pct": tm["recall_at_0_1pct"],
                "test_precision_at_0_5pct": tm["precision_at_0_5pct"],
                "test_recall_at_0_5pct": tm["recall_at_0_5pct"],
                "test_precision_at_1_0pct": tm["precision_at_1_0pct"],
                "test_recall_at_1_0pct": tm["recall_at_1_0pct"],
            }
        )

        # Bootstrap 95% trên test (AP & ROC-AUC)
        ap_pt, ap_lo, ap_hi = bootstrap_metric_ci(
            splits.y_test, test_scores[m], average_precision_score, n_bootstrap=n_bootstrap, seed=seed
        )
        auc_pt, auc_lo, auc_hi = bootstrap_metric_ci(
            splits.y_test, test_scores[m], roc_auc_score, n_bootstrap=n_bootstrap, seed=seed
        )
        b_row: dict[str, Any] = {
            "model": m,
            "n_bootstrap": int(n_bootstrap),
            "ap": ap_pt,
            "ap_ci95_low": ap_lo,
            "ap_ci95_high": ap_hi,
            "roc_auc": auc_pt,
            "roc_auc_ci95_low": auc_lo,
            "roc_auc_ci95_high": auc_hi,
            "brier": tm["brier"],
        }

        tau_f1 = locked_thresholds[m]["tau_maxf1"]
        for c in COST_LEVELS:
            t_opt = locked_thresholds[m]["tau_opt"][c]
            v_c05 = compute_r2_cost(splits.y_val, val_scores[m], splits.amount_val, 0.5, c)
            v_cf1 = compute_r2_cost(splits.y_val, val_scores[m], splits.amount_val, tau_f1, c)
            v_copt = locked_thresholds[m]["val_costs_opt"][c]

            b05 = compute_r2_breakdown(splits.y_test, test_scores[m], splits.amount_test, 0.5, c)
            bf1 = compute_r2_breakdown(splits.y_test, test_scores[m], splits.amount_test, tau_f1, c)
            bopt = compute_r2_breakdown(splits.y_test, test_scores[m], splits.amount_test, t_opt, c)

            pct_save_05 = 100.0 * (b05["total_cost"] - bopt["total_cost"]) / max(b05["total_cost"], 1e-12)
            pct_save_f1 = 100.0 * (bf1["total_cost"] - bopt["total_cost"]) / max(bf1["total_cost"], 1e-12)
            r2_rows.append(
                {
                    "model": m,
                    "c": float(c),
                    "tau_opt_val": t_opt,
                    "tau_maxf1_val": tau_f1,
                    "val_cost_tau05": v_c05,
                    "val_cost_maxf1": v_cf1,
                    "val_cost_tau_opt": v_copt,
                    "test_cost_tau05": b05["total_cost"],
                    "test_cost_maxf1": bf1["total_cost"],
                    "test_cost_tau_opt": bopt["total_cost"],
                    "test_amount_fn_opt": bopt["amount_fn"],
                    "test_n_alert_opt": bopt["n_alert"],
                    "pct_save_vs_tau05": pct_save_05,
                    "pct_save_vs_maxf1": pct_save_f1,
                }
            )
            b_row[f"r2_cost_opt_c{int(c)}"] = bopt["total_cost"]

        boot_rows.append(b_row)
        if m.startswith("PCA Anomaly"):
            pca_rows.append(
                {
                    "model": m,
                    "n_components_kept": int(pca_anom.k_),
                    "variance_ratio_target": float(pca_anom.variance_ratio),
                    "val_ap": vm["ap"],
                    "val_roc_auc": vm["roc_auc"],
                    "test_ap": tm["ap"],
                    "test_roc_auc": tm["roc_auc"],
                    "test_cost_opt_c5": b_row["r2_cost_opt_c5"],
                }
            )

    df_r1 = pd.DataFrame(r1_rows).sort_values("test_ap", ascending=False).reset_index(drop=True)
    df_r2 = pd.DataFrame(r2_rows)
    df_boot = pd.DataFrame(boot_rows).sort_values("ap", ascending=False).reset_index(drop=True)
    df_pca = pd.DataFrame(pca_rows)

    # ------------------------------------------------------------------
    # Bước 4: R4 — Khảo sát giảm tỉ lệ nhãn gian lận
    # ------------------------------------------------------------------
    df_scarcity = _run_r4_label_scarcity(
        splits=splits,
        pca_spe_ap_val=val_r1_by_model["PCA Anomaly (SPE Q)"]["ap"],
        pca_spe_ap_test=float(df_pca[df_pca["model"] == "PCA Anomaly (SPE Q)"]["test_ap"].iloc[0]),
        seed=seed,
        n_seeds=n_scarcity_seeds,
        is_fast=fast,
    )

    # ------------------------------------------------------------------
    # Bước 5: Phân tích lỗi FN/FP & Tổng hợp R1–R4 (kèm R3 từ Nguyễn Ngọc Bình)
    # ------------------------------------------------------------------
    df_r2_best = df_r2[df_r2["model"] == best_model_name].reset_index(drop=True)
    tau_opt_c5 = float(df_r2_best[df_r2_best["c"] == 5.0]["tau_opt_val"].iloc[0])
    df_errors = _extract_error_analysis(
        y_test=splits.y_test,
        p_best_test=test_scores[best_model_name],
        amount_test=splits.amount_test,
        tau_opt_c5=tau_opt_c5,
        best_name=best_model_name,
        top_k=10,
    )

    r3_csv = RESULTS_TABLES_DIR / "table_5_4_r3_imbalance_calibration.csv"
    if r3_csv.exists():
        df_r3 = pd.read_csv(r3_csv)
        raw_us = df_r3[df_r3["calibration"].str.startswith("Raw") & df_r3["strategy"].str.contains("Undersampling")]
        cal_us = df_r3[df_r3["calibration"].str.contains("Dal Pozzolo")]
        if not raw_us.empty and not cal_us.empty:
            r3_note = (
                f"- Theo `table_5_4_r3_imbalance_calibration.csv` (Nguyễn Ngọc Bình): "
                f"hiệu chỉnh **Dal Pozzolo** cho `Undersampling` giảm `Brier Score` trên `val` từ "
                f"**{float(raw_us['val_brier'].iloc[0]):.6f}** xuống **{float(cal_us['val_brier'].iloc[0]):.6f}**; "
                f"chi phí `R2 (τ* tối ưu, c=5)` thay đổi từ **{float(raw_us['r2_cost_opt_c5'].iloc[0]):.2f}** "
                f"sang **{float(cal_us['r2_cost_opt_c5'].iloc[0]):.2f}** "
                f"*(tại `τ=0.5`: **{float(raw_us['r2_cost_tau05_c5'].iloc[0]):.2f}** → **{float(cal_us['r2_cost_tau05_c5'].iloc[0]):.2f}**)*."
            )
        else:
            r3_note = "- Đã có `table_5_4_r3_imbalance_calibration.csv` từ `src/mlp.py`."
    else:
        r3_note = "- Chưa tìm thấy `table_5_4_r3_imbalance_calibration.csv`; chạy `src/mlp.py` để bổ sung đầy đủ R3."

    best_boot = df_boot[df_boot["model"] == best_model_name].iloc[0]
    r2_c5 = df_r2_best[df_r2_best["c"] == 5.0].iloc[0]
    s_100 = df_scarcity[df_scarcity["fraud_label_fraction"] == 1.0].iloc[0]
    s_5 = df_scarcity[df_scarcity["fraud_label_fraction"] == 0.05].iloc[0]
    summary_rows = [
        {
            "research_question": "R1",
            "key_metric": f"{best_model_name} test AP (95% CI)",
            "value": f"{best_boot['ap']:.4f} [{best_boot['ap_ci95_low']:.4f}, {best_boot['ap_ci95_high']:.4f}]",
            "conclusion": "Ưu tiên AP & Precision/Recall top-k thay cho Accuracy trên dữ liệu cực lệch.",
        },
        {
            "research_question": "R2",
            "key_metric": "Chi phí R2 (c=5) tại tau* vs tau=0.5",
            "value": f"{r2_c5['test_cost_tau_opt']:.2f} vs {r2_c5['test_cost_tau05']:.2f}",
            "conclusion": f"Ngưỡng tau*={r2_c5['tau_opt_val']:.4f} (chọn trên val) tiết kiệm {r2_c5['pct_save_vs_tau05']:.2f}% chi phí trên test.",
        },
        {
            "research_question": "R3",
            "key_metric": "Hiệu chỉnh xác suất Dal Pozzolo",
            "value": "Xem table_5_4_r3_imbalance_calibration.csv",
            "conclusion": r3_note.replace("- ", ""),
        },
        {
            "research_question": "R4",
            "key_metric": "MLP val AP (100% -> 5% nhãn)",
            "value": f"{s_100['mlp_val_ap_mean']:.4f} -> {s_5['mlp_val_ap_mean']:.4f}",
            "conclusion": "PCA chỉ học trên hợp lệ cung cấp mốc bất thường không cần nhãn gian lận.",
        },
    ]
    df_summary = pd.DataFrame(summary_rows)

    # Xuất bảng CSV & biểu đồ PNG
    df_r1.to_csv(RESULTS_TABLES_DIR / "table_6_1_r1_ranking_metrics.csv", index=False)
    df_r2.to_csv(RESULTS_TABLES_DIR / "table_6_2_r2_cost_comparison.csv", index=False)
    df_pca.to_csv(RESULTS_TABLES_DIR / "table_6_3_r4_pca_anomaly.csv", index=False)
    df_scarcity.to_csv(RESULTS_TABLES_DIR / "table_6_4_r4_label_scarcity.csv", index=False)
    df_boot.to_csv(RESULTS_TABLES_DIR / "table_6_5_test_final_bootstrap.csv", index=False)
    df_errors.to_csv(RESULTS_TABLES_DIR / "table_6_6_error_analysis_fn_fp.csv", index=False)
    df_summary.to_csv(RESULTS_TABLES_DIR / "table_6_7_r1_r4_summary.csv", index=False)

    _plot_r1_pr_roc(splits.y_test, test_scores)
    _plot_r2_cost_curves(best_model_name, splits.y_val, val_scores[best_model_name], splits.amount_val, df_r2_best)
    _plot_r4_scarcity(df_scarcity)
    _plot_bootstrap_and_errors(
        df_boot, splits.y_test, test_scores[best_model_name], splits.amount_test, tau_opt_c5, best_model_name
    )
    report_path = _write_markdown_report(
        best_name=best_model_name,
        df_boot=df_boot,
        df_r2_best=df_r2_best,
        df_scarcity=df_scarcity,
        df_pca=df_pca,
        r3_note=r3_note,
        df_errors=df_errors,
        seed=seed,
    )

    elapsed = time.perf_counter() - t0
    print("\n--- Bảng 6.1: Chỉ số R1 trên val & test ---")
    print(df_r1[["model", "val_ap", "test_ap", "test_roc_auc", "test_brier"]].to_string(index=False))
    print("\n--- Bảng 6.5: Tổng hợp test cuối kèm Bootstrap 95% ---")
    print(df_boot[["model", "ap", "ap_ci95_low", "ap_ci95_high", "roc_auc"]].to_string(index=False))
    print(f"\n[evaluate] Hoàn tất trong {elapsed:.2f} giây | Báo cáo lỗi: {report_path}")

    return {
        "best_model": best_model_name,
        "r1": df_r1,
        "r2": df_r2,
        "pca_anomaly": df_pca,
        "label_scarcity": df_scarcity,
        "bootstrap": df_boot,
        "errors": df_errors,
        "summary": df_summary,
        "report_path": report_path,
    }


if __name__ == "__main__":
    run()
