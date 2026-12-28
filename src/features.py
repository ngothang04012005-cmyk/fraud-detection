"""TV2 (Đặng Trần Hà) — B6: Đặc trưng mới, Fisher, PCA và LDA tự cài đặt bằng NumPy.

Yêu cầu B6 & Đề 1 (tasks/TASK_2_DangTranHa.md):
    - Phân tích thang đo, tiêu chí Fisher cho 30 đặc trưng gốc trên tập `train` (nhất quán top-2 Fisher
      z-score với `src/hand_calc.py`), tương quan với `Class`, và kiểm chứng tính trực giao của `V1`–`V28`
      (kỳ vọng gần 0, độ lệch ngoài đường chéo ma trận tương quan so với ma trận đơn vị, phương sai giảm dần).
    - Tạo >= 5 đặc trưng mới hợp lệ có cơ sở nghiệp vụ fintech (chỉ khớp tham số/phân vị trên `train`,
      tuyệt đối không rò rỉ `val`/`test`, không NaN/Inf): `log1p(Amount)`, `hour_sin`/`hour_cos`,
      `is_night`, `amount_robust_ratio` (median/IQR train), `v_mahalanobis_legit` (tâm lớp hợp lệ train),
      `v_top5_l2_norm`, và `tx_density_past_10m` (cửa sổ nhân quả quá khứ 600 giây).
    - TỰ CÀI ĐẶT hoàn toàn bằng NumPy thuần (không gọi sklearn cho phần lõi):
      + `NumpyPCA` (căn tâm theo `mean_train`, hiệp phương sai `(n-1)` / SVD, dấu vector riêng chuẩn;
        đối chứng sai số trị riêng với `sklearn.decomposition.PCA` <= 1e-6).
      + `NumpyLDA` (Fisher hai lớp: S_W chính quy hóa nhẹ + S_B, tối đa C - 1 = 1 chiều).
    - Chọn lọc đặc trưng theo >= 2 họ (Lọc Fisher, Nhúng L1, Bọc SFS) chỉ trên `train`/`val`
      và so sánh định lượng >= 4 bộ đặc trưng (`AP`, `ROC-AUC`, `Chi phí R2` trên `val`),
      bàn giao bộ đặc trưng tối ưu cho Task 4 (`evaluate.py`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from src import (
    DATA_DIR,
    DEFAULT_SEED,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    ensure_result_dirs,
)
from src import data_prep, optim_linear

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
COST_LEVELS = (2.0, 5.0, 10.0)


# =============================================================================
# 1. Tự cài đặt PCA và LDA hoàn toàn bằng NumPy thuần (B6.3 & B6.4)
# =============================================================================


class NumpyPCA:
    """PCA tự cài đặt bằng NumPy thuần qua SVD trên dữ liệu đã căn tâm (mẫu số hiệp phương sai n - 1)."""

    def __init__(self, n_components: int) -> None:
        if n_components < 1:
            raise ValueError("n_components phải >= 1.")
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.total_variance_: float = 0.0

    def fit(self, X: np.ndarray) -> "NumpyPCA":
        """Học trung bình, trị riêng và vector riêng CHỈ trên tập huấn luyện."""
        X64 = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X64.shape
        if n_samples < 2:
            raise ValueError("Cần ít nhất 2 mẫu để tính ma trận hiệp phương sai mẫu (n - 1).")
        k = min(self.n_components, n_samples, n_features)

        self.mean_ = np.mean(X64, axis=0)
        X_centered = X64 - self.mean_

        # SVD ổn định số: X_centered = U @ diag(S) @ Vt -> trị riêng C = S^2 / (n - 1)
        _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
        all_eigvals = (singular_values**2) / float(n_samples - 1)

        # Chuẩn hóa dấu vector riêng xác định (phần tử trị tuyệt đối lớn nhất có dấu dương)
        components = vt[:k].copy()
        max_abs_cols = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(k), max_abs_cols])
        signs[signs == 0.0] = 1.0
        components *= signs[:, np.newaxis]

        total_var = float(np.sum(all_eigvals))
        self.components_ = components
        self.explained_variance_ = all_eigvals[:k].copy()
        self.total_variance_ = total_var
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_var if total_var > 0.0 else np.zeros(k, dtype=np.float64)
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu dữ liệu lên k thành phần chính đã học từ tập train."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Cần gọi fit() trước khi transform().")
        X64 = np.asarray(X, dtype=np.float64)
        return (X64 - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        """Tái tạo xấp xỉ dữ liệu từ tọa độ chiếu Z."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("Cần gọi fit() trước khi inverse_transform().")
        Z64 = np.asarray(Z, dtype=np.float64)
        return Z64 @ self.components_ + self.mean_


class NumpyLDA:
    """LDA (Fisher) tự cài đặt bằng NumPy thuần cho bài toán hai lớp (tối đa C - 1 = 1 chiều)."""

    def __init__(self, reg: float = 1e-6) -> None:
        self.reg = float(reg)
        self.w_: np.ndarray | None = None
        self.m0_: np.ndarray | None = None
        self.m1_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.fisher_criterion_: float = 0.0
        self.max_components_: int = 1

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLDA":
        """Tính S_W, S_B, m_1 - m_0 và hướng chiếu w tỷ lệ với (S_W + reg*I)^{-1}(m_1 - m_0)."""
        X64 = np.asarray(X, dtype=np.float64)
        y_bin = np.asarray(y, dtype=np.int64).ravel()
        X0 = X64[y_bin == 0]
        X1 = X64[y_bin == 1]
        if len(X0) < 2 or len(X1) < 2:
            raise ValueError("Cần ít nhất 2 mẫu mỗi lớp để khớp NumpyLDA.")

        d = X64.shape[1]
        m0 = np.mean(X0, axis=0)
        m1 = np.mean(X1, axis=0)
        diff = m1 - m0

        # Ma trận phân tán nội lớp S_W (chuẩn hóa theo số mẫu để hệ số reg ổn định thang đo)
        D0 = X0 - m0
        D1 = X1 - m1
        S_W = (D0.T @ D0 + D1.T @ D1) / float(len(X64) - 2)
        S_W_reg = S_W + self.reg * np.eye(d, dtype=np.float64)

        w_raw = np.linalg.solve(S_W_reg, diff)
        norm_w = float(np.linalg.norm(w_raw))
        if norm_w < 1e-15:
            raise RuntimeError("Vector chiếu LDA suy biến (||w|| ~ 0).")
        w = w_raw / norm_w
        # Định hướng sao cho lớp gian lận (1) có giá trị chiếu trung bình lớn hơn lớp hợp lệ (0)
        if float(np.dot(w, diff)) < 0.0:
            w = -w

        # Tiêu chí Fisher cực đại J(w) = (w^T (m1 - m0))^2 / (w^T S_W w)
        num = float(np.dot(w, diff)) ** 2
        den = float(w @ S_W @ w) + 1e-15
        self.w_ = w
        self.m0_ = m0
        self.m1_ = m1
        self.mean_ = np.mean(X64, axis=0)
        self.fisher_criterion_ = num / den
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chiếu dữ liệu lên 1 hướng LDA (||w|| = 1), trả về ma trận kích thước (n, 1)."""
        if self.w_ is None:
            raise RuntimeError("Cần gọi fit() trước khi transform().")
        X64 = np.asarray(X, dtype=np.float64)
        return (X64 @ self.w_).reshape(-1, 1)


# =============================================================================
# 2. Tiện ích nạp splits chuẩn từ Task 1 & Tính chỉ số Fisher / Chi phí R2
# =============================================================================


def load_task1_splits(data_path: Path | None = None) -> dict[str, np.ndarray]:
    """Nạp bộ chia 60/20/20 và chuẩn hóa từ `src/data_prep.py` (tạo mới nếu chưa có .npz)."""
    if data_prep.PROCESSED_SPLITS_PATH.exists():
        loaded = np.load(data_prep.PROCESSED_SPLITS_PATH, allow_pickle=False)
        return {k: loaded[k] for k in loaded.files}

    csv_path = Path(data_path) if data_path is not None else (DATA_DIR / "creditcard.csv")
    df_clean = data_prep.load_and_clean(csv_path)
    train_df, val_df, test_df = data_prep.split_temporal_60_20_20(df_clean)
    return data_prep.fit_transform_splits(
        train_df, val_df, test_df, out_npz_path=data_prep.PROCESSED_SPLITS_PATH
    )


def compute_fisher_scores(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Tính tiêu chí Fisher J_j = (mu1 - mu0)^2 / (var1 + var0) và tương quan với Class trên train."""
    X64 = np.asarray(X_train, dtype=np.float64)
    y_bin = np.asarray(y_train, dtype=np.int64).ravel()
    pos_mask = y_bin == 1
    neg_mask = ~pos_mask
    y_f = y_bin.astype(np.float64)
    y_c = y_f - np.mean(y_f)
    y_norm = float(np.linalg.norm(y_c)) + 1e-15

    rows: list[dict[str, Any]] = []
    for j, name in enumerate(feature_names):
        col = X64[:, j]
        mu1 = float(np.mean(col[pos_mask]))
        mu0 = float(np.mean(col[neg_mask]))
        var1 = float(np.var(col[pos_mask], ddof=0))
        var0 = float(np.var(col[neg_mask], ddof=0))
        fisher = ((mu1 - mu0) ** 2) / (var1 + var0 + 1e-12)

        col_c = col - np.mean(col)
        corr_y = float(np.dot(col_c, y_c) / ((float(np.linalg.norm(col_c)) + 1e-15) * y_norm))
        rows.append(
            {
                "feature": name,
                "feature_idx": j,
                "fisher_score": fisher,
                "corr_with_class": corr_y,
                "abs_corr_with_class": abs(corr_y),
                "mean_legit_train": mu0,
                "mean_fraud_train": mu1,
                "std_legit_train": float(np.sqrt(var0)),
                "std_fraud_train": float(np.sqrt(var1)),
            }
        )

    df = pd.DataFrame(rows).sort_values("fisher_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def verify_v1_v28_orthogonality(
    X_train_raw: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Kiểm chứng tính chất PCA của V1–V28 trên tập train (mean ~ 0, tương quan gần I, phương sai giảm dần)."""
    v_indices = [feature_names.index(f"V{i}") for i in range(1, 29)]
    V_tr = np.asarray(X_train_raw[:, v_indices], dtype=np.float64)

    means = np.mean(V_tr, axis=0)
    variances = np.var(V_tr, axis=0, ddof=1)
    corr_mat = np.corrcoef(V_tr, rowvar=False)
    off_diag_mask = ~np.eye(28, dtype=bool)
    off_diag_abs = np.abs(corr_mat[off_diag_mask])

    # Cặp biến có tương quan ngoài đường chéo lớn nhất trên train
    corr_no_diag = np.abs(corr_mat) * off_diag_mask
    flat_max = int(np.argmax(corr_no_diag))
    i_max, j_max = divmod(flat_max, 28)

    # Kiểm tra phương sai có giảm dần theo chỉ số V1..V28 không
    n_monotonic_pairs = int(np.sum(variances[:-1] >= variances[1:]))
    summary = {
        "v_max_abs_mean_train": float(np.max(np.abs(means))),
        "v_mean_abs_mean_train": float(np.mean(np.abs(means))),
        "v_max_abs_offdiag_corr": float(np.max(off_diag_abs)),
        "v_mean_abs_offdiag_corr": float(np.mean(off_diag_abs)),
        "v_max_corr_pair": f"V{i_max + 1}-V{j_max + 1}",
        "v_var_first_V1": float(variances[0]),
        "v_var_last_V28": float(variances[-1]),
        "v_var_monotonic_pairs_of_27": n_monotonic_pairs,
    }
    return summary, corr_mat, variances


# =============================================================================
# 3. Kỹ thuật tạo >= 5 đặc trưng mới không rò rỉ (B6.2)
# =============================================================================


def _causal_past_density(
    times_split: np.ndarray,
    times_history: np.ndarray,
    window_sec: float = 600.0,
) -> np.ndarray:
    """Đếm số giao dịch toàn hệ thống trong cửa sổ quá khứ nhân quả [t - window_sec, t].

    Sử dụng `np.searchsorted` trên mảng `times_history` đã sắp xếp tăng dần -> O(N log N),
    tuyệt đối KHÔNG nhìn sang tương lai (> t).
    """
    t_s = np.asarray(times_split, dtype=np.float64)
    t_h = np.asarray(times_history, dtype=np.float64)
    right = np.searchsorted(t_h, t_s, side="right")
    left = np.searchsorted(t_h, t_s - window_sec, side="left")
    return (right - left).astype(np.float64)


def engineer_new_features(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    X_test_raw: np.ndarray,
    feature_names: list[str],
    top5_v_names: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Tạo 8 đặc trưng mới có cơ sở nghiệp vụ; MỌI tham số thống kê chỉ khớp trên `train`."""
    idx_time = feature_names.index("Time")
    idx_amt = feature_names.index("Amount")
    v_indices = [feature_names.index(f"V{i}") for i in range(1, 29)]
    top5_indices = [feature_names.index(name) for name in top5_v_names]

    # Khớp mọi tham số thống kê CHỈ trên train
    amt_tr = X_train_raw[:, idx_amt]
    amt_median = float(np.median(amt_tr))
    amt_q25, amt_q75 = np.percentile(amt_tr, [25.0, 75.0])
    amt_iqr = max(float(amt_q75 - amt_q25), 1e-6)

    # Tâm & ma trận hiệp phương sai V1..V28 CHỈ của lớp hợp lệ trên train (Mahalanobis)
    V_tr_legit = X_train_raw[y_train == 0][:, v_indices]
    mu_legit = np.mean(V_tr_legit, axis=0)
    cov_legit = np.cov(V_tr_legit, rowvar=False, ddof=1)
    cov_legit_reg = cov_legit + 1e-4 * np.eye(len(v_indices), dtype=np.float64)
    inv_cov_legit = np.linalg.inv(cov_legit_reg)

    # Z-score cho top-5 V chỉ khớp trên train
    V_top5_tr = X_train_raw[:, top5_indices]
    top5_mu = np.mean(V_top5_tr, axis=0)
    top5_std = np.where(np.std(V_top5_tr, axis=0) > 1e-12, np.std(V_top5_tr, axis=0), 1.0)

    # Cửa sổ lịch sử nhân quả theo thời gian:
    # - train chỉ nhìn lịch sử trong train
    # - val nhìn lịch sử train + val tại thời điểm <= t
    # - test nhìn lịch sử train + val + test tại thời điểm <= t (hoàn toàn nhân quả quá khứ)
    t_tr = X_train_raw[:, idx_time]
    t_va = X_val_raw[:, idx_time]
    t_te = X_test_raw[:, idx_time]
    t_tr_va = np.concatenate([t_tr, t_va])
    t_all = np.concatenate([t_tr, t_va, t_te])

    def _build_raw_new(X_raw: np.ndarray, t_history: np.ndarray) -> np.ndarray:
        t = X_raw[:, idx_time]
        amt = X_raw[:, idx_amt]
        V = X_raw[:, v_indices]

        sec_in_day = np.mod(t, 86400.0)
        angle = 2.0 * np.pi * sec_in_day / 86400.0
        hour_sin = np.sin(angle)
        hour_cos = np.cos(angle)
        hour_of_day = sec_in_day / 3600.0
        is_night = ((hour_of_day >= 0.0) & (hour_of_day < 6.0)).astype(np.float64)

        log1p_amt = np.log1p(np.maximum(amt, 0.0))
        amt_robust = (amt - amt_median) / amt_iqr

        diff_v = V - mu_legit
        maha_sq = np.einsum("ij,jk,ik->i", diff_v, inv_cov_legit, diff_v)
        maha_dist = np.sqrt(np.maximum(maha_sq, 0.0))

        top5_z = (X_raw[:, top5_indices] - top5_mu) / top5_std
        top5_l2 = np.linalg.norm(top5_z, axis=1)

        density_10m = np.log1p(_causal_past_density(t, t_history, window_sec=600.0))

        return np.column_stack(
            [
                log1p_amt,
                hour_sin,
                hour_cos,
                is_night,
                amt_robust,
                maha_dist,
                top5_l2,
                density_10m,
            ]
        )

    new_names = [
        "log1p_amount",
        "hour_sin",
        "hour_cos",
        "is_night",
        "amount_robust_ratio",
        "v_mahalanobis_legit",
        "v_top5_l2_norm",
        "log1p_tx_density_10m",
    ]

    F_tr_raw = _build_raw_new(X_train_raw, t_tr)
    F_va_raw = _build_raw_new(X_val_raw, t_tr_va)
    F_te_raw = _build_raw_new(X_test_raw, t_all)

    # Chuẩn hóa Z-score cho các đặc trưng mới CHỈ fit trên train
    new_mu = np.mean(F_tr_raw, axis=0)
    new_std = np.std(F_tr_raw, axis=0, ddof=0)
    new_std = np.where(new_std > 1e-12, new_std, 1.0)

    F_tr = (F_tr_raw - new_mu) / new_std
    F_va = (F_va_raw - new_mu) / new_std
    F_te = (F_te_raw - new_mu) / new_std

    # Khẳng định nghiêm ngặt: không NaN / Inf trên mọi tập
    assert np.all(np.isfinite(F_tr)), "Đặc trưng mới tập train chứa NaN/Inf!"
    assert np.all(np.isfinite(F_va)), "Đặc trưng mới tập val chứa NaN/Inf!"
    assert np.all(np.isfinite(F_te)), "Đặc trưng mới tập test chứa NaN/Inf!"

    params = {
        "new_feature_names": new_names,
        "amount_median_train": amt_median,
        "amount_iqr_train": amt_iqr,
        "top5_v_names": top5_v_names,
    }
    return F_tr, F_va, F_te, new_names, params


# =============================================================================
# 4. Đánh giá chọn lọc đặc trưng & so sánh các bộ đặc trưng (B6.5)
# =============================================================================


def _compute_r2_cost_opt_val(
    y_val: np.ndarray,
    p_val: np.ndarray,
    amount_val: np.ndarray,
    alert_cost: float,
) -> tuple[float, float]:
    """Tìm ngưỡng tối ưu tau* trên val cho hàm chi phí R2 = sum(Amount_FN) + c * N_alert."""
    probs = np.asarray(p_val, dtype=np.float64).ravel()
    y_b = np.asarray(y_val, dtype=np.int64).ravel()
    amt = np.asarray(amount_val, dtype=np.float64).ravel()
    cands = np.unique(
        np.concatenate([np.quantile(probs, np.linspace(0.0, 1.0, 201)), np.geomspace(1e-5, 1.0, 80), [0.5]])
    )
    best_tau, best_cost = 0.5, float("inf")
    for tau in cands:
        pred = probs >= tau
        cost = float(np.sum(amt[(y_b == 1) & (~pred)]) + alert_cost * int(np.sum(pred)))
        if cost < best_cost:
            best_cost = cost
            best_tau = float(tau)
    return best_tau, best_cost


def _eval_feature_set_on_val(
    set_name: str,
    family: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    amount_va: np.ndarray,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Đánh giá thống nhất một bộ đặc trưng bằng Hồi quy Logistic NumPy (từ B3) trên val."""
    t0 = time.perf_counter()
    w, _ = optim_linear.fit_logistic_gd(
        X_tr,
        y_tr,
        optimizer="adam",
        lr=0.05,
        l2_reg=1e-4,
        batch_size=1024,
        epochs=25,
        seed=seed,
    )
    dt = time.perf_counter() - t0
    p_va = optim_linear.predict_proba_logistic(X_va, w)
    ap = float(average_precision_score(y_va, p_va))
    auc = float(roc_auc_score(y_va, p_va))

    row: dict[str, Any] = {
        "feature_set": set_name,
        "selection_family": family,
        "n_features": int(X_tr.shape[1]),
        "val_ap": ap,
        "val_roc_auc": auc,
        "train_time_sec": round(dt, 2),
    }
    for c in COST_LEVELS:
        c_int = int(c)
        _, c_opt = _compute_r2_cost_opt_val(y_va, p_va, amount_va, c)
        row[f"r2_cost_opt_c{c_int}"] = round(c_opt, 2)
    return row, w


def _run_wrapper_sfs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    candidate_indices: list[int],
    max_k: int = 10,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Chọn lọc bọc (Sequential Forward Selection — SFS) tối ưu val AP trên nhóm ứng viên Fisher."""
    selected: list[int] = []
    remaining = list(candidate_indices)
    for _ in range(min(max_k, len(remaining))):
        best_cand = -1
        best_ap = -1.0
        for cand in remaining:
            cols = selected + [cand]
            w, _ = optim_linear.fit_logistic_gd(
                X_tr[:, cols],
                y_tr,
                optimizer="adam",
                lr=0.08,
                l2_reg=1e-4,
                batch_size=2048,
                epochs=10,
                seed=seed,
            )
            p_va = optim_linear.predict_proba_logistic(X_va[:, cols], w)
            ap = float(average_precision_score(y_va, p_va))
            if ap > best_ap:
                best_ap = ap
                best_cand = cand
        selected.append(best_cand)
        remaining.remove(best_cand)
    return selected


# =============================================================================
# 5. Xuất biểu đồ B6 vào results/figures/
# =============================================================================


def _plot_fisher_and_v_orthogonality(
    df_fisher: pd.DataFrame,
    corr_mat: np.ndarray,
    v_variances: np.ndarray,
    ortho_summary: dict[str, Any],
) -> None:
    """Hình 3.1: Xếp hạng Fisher score Top-15 và kiểm chứng tính trực giao & phương sai V1–V28."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)

    top15 = df_fisher.head(15).iloc[::-1]
    axes[0].barh(top15["feature"], top15["fisher_score"], color="#2b6cb0", alpha=0.88)
    axes[0].set_title("Top-15 đặc trưng gốc theo tiêu chí Fisher (Train)")
    axes[0].set_xlabel("Fisher score J = (μ₁ - μ₀)² / (σ₁² + σ₀²)")
    axes[0].grid(axis="x", alpha=0.3)
    for idx, val in enumerate(top15["fisher_score"]):
        axes[0].text(val + 0.01, idx, f"{val:.3f}", va="center", fontsize=7.5)

    im = axes[1].imshow(np.abs(corr_mat), cmap="YlOrRd", vmin=0.0, vmax=1.0)
    axes[1].set_title(
        f"|Tương quan| V1–V28 (Train)\nmax ngoài đường chéo = {ortho_summary['v_max_abs_offdiag_corr']:.4f} "
        f"({ortho_summary['v_max_corr_pair']})",
        fontsize=9.5,
    )
    axes[1].set_xlabel("Thành phần V1–V28")
    axes[1].set_ylabel("Thành phần V1–V28")
    axes[1].set_xticks([0, 6, 13, 20, 27])
    axes[1].set_xticklabels(["V1", "V7", "V14", "V21", "V28"])
    axes[1].set_yticks([0, 6, 13, 20, 27])
    axes[1].set_yticklabels(["V1", "V7", "V14", "V21", "V28"])
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].bar(np.arange(1, 29), v_variances, color="#319795", alpha=0.88)
    axes[2].set_title(
        f"Phương sai V1–V28 trên tập Train\n(giảm dần ở {ortho_summary['v_var_monotonic_pairs_of_27']}/27 cặp kề)",
        fontsize=9.5,
    )
    axes[2].set_xlabel("Chỉ số thành phần chính V_k")
    axes[2].set_ylabel("Phương sai mẫu (ddof=1)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_3_1_fisher_and_v_orthogonality.png", bbox_inches="tight")
    plt.close(fig)


def _plot_pca_and_lda(
    pca: NumpyPCA,
    z_lda_val: np.ndarray,
    y_val: np.ndarray,
    lda_fisher: float,
    k90: int,
    k95: int,
) -> None:
    """Hình 3.2: Đường cong phương sai tích lũy NumpyPCA và phân bố chiếu 1D của NumpyLDA."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=150)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    ks = np.arange(1, len(cum_var) + 1)
    axes[0].plot(ks, cum_var * 100.0, marker="o", markersize=4, linewidth=2, color="#2b6cb0")
    axes[0].axhline(90.0, color="#dd6b20", linestyle="--", linewidth=1.2, label=f"90% phương sai (k = {k90})")
    axes[0].axhline(95.0, color="#c53030", linestyle="-.", linewidth=1.2, label=f"95% phương sai (k = {k95})")
    axes[0].axvline(k90, color="#dd6b20", linestyle=":", alpha=0.7)
    axes[0].axvline(k95, color="#c53030", linestyle=":", alpha=0.7)
    axes[0].set_title("Đường cong phương sai tích lũy — NumpyPCA (30 đặc trưng chuẩn hóa)")
    axes[0].set_xlabel("Số thành phần chính k")
    axes[0].set_ylabel("Phương sai giải thích tích lũy (%)")
    axes[0].set_ylim(0.0, 103.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    z_flat = z_lda_val.ravel()
    z0 = z_flat[y_val == 0]
    z1 = z_flat[y_val == 1]
    q_lo, q_hi = np.percentile(z_flat, [0.5, 99.9])
    bins = np.linspace(min(q_lo, float(np.min(z1))), max(q_hi, float(np.max(z1))), 45)
    axes[1].hist(z0, bins=bins, density=True, alpha=0.55, color="#2b6cb0", label="Hợp lệ (Class = 0)")
    axes[1].hist(z1, bins=bins, density=True, alpha=0.70, color="#c53030", label="Gian lận (Class = 1)")
    axes[1].set_title(f"Phân bố chiếu 1 chiều NumpyLDA trên tập Val (C - 1 = 1, J(w)={lda_fisher:.2f})")
    axes[1].set_xlabel("Tọa độ chiếu z = w^T x (||w|| = 1)")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_3_2_pca_variance_and_lda.png", bbox_inches="tight")
    plt.close(fig)


def _plot_feature_set_comparison(df_cmp: pd.DataFrame) -> None:
    """Hình 3.3: So sánh AP và Chi phí R2 (c=5) giữa các bộ đặc trưng trên tập Val."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=150)

    df_s = df_cmp.sort_values("val_ap", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_s))
    labels = [f"{r['feature_set']} ({int(r['n_features'])}d)" for _, r in df_s.iterrows()]

    axes[0].barh(y_pos, df_s["val_ap"], color="#2b6cb0", alpha=0.88)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlim(0.0, 0.92)
    axes[0].set_xlabel("Validation AP (PR-AUC)")
    axes[0].set_title("So sánh Average Precision (AP) giữa các bộ đặc trưng")
    axes[0].grid(axis="x", alpha=0.3)
    for i, val in enumerate(df_s["val_ap"]):
        axes[0].text(val + 0.01, i, f"{val:.4f}", va="center", fontsize=8)

    axes[1].barh(y_pos, df_s["r2_cost_opt_c5"], color="#38a169", alpha=0.86)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=8.5)
    max_c = float(df_s["r2_cost_opt_c5"].max())
    axes[1].set_xlim(0.0, max_c * 1.18)
    axes[1].set_xlabel("Chi phí R2 tối ưu trên Val (c = 5 EUR, thấp hơn là tốt hơn)")
    axes[1].set_title("Chi phí R2 tại ngưỡng tối ưu τ* giữa các bộ đặc trưng")
    axes[1].grid(axis="x", alpha=0.3)
    for i, val in enumerate(df_s["r2_cost_opt_c5"]):
        axes[1].text(val + max_c * 0.012, i, f"{val:,.0f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_3_3_feature_set_comparison.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. Điểm vào chạy toàn bộ B6 (src/features.py)
# =============================================================================


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> dict[str, Any]:
    """Điểm vào chạy bước B6: phân tích Fisher/V1–V28, đặc trưng mới, NumpyPCA/LDA & chọn đặc trưng."""
    t0 = time.perf_counter()
    ensure_result_dirs()
    print(f"[features] === Bắt đầu Task 2 — B6 (Đặc trưng, Fisher, PCA & LDA) | SEED = {seed} ===")

    splits = load_task1_splits(data_path=data_path)
    X_tr_s = splits["X_train_scaled"]
    X_va_s = splits["X_val_scaled"]
    X_te_s = splits["X_test_scaled"]
    X_tr_r = splits["X_train_raw"]
    X_va_r = splits["X_val_raw"]
    X_te_r = splits["X_test_raw"]
    y_tr = splits["y_train"]
    y_va = splits["y_val"]
    y_te = splits["y_test"]
    feat_names = [str(x) for x in splits["feature_names"].tolist()]
    idx_amt = feat_names.index("Amount")
    amount_va = X_va_r[:, idx_amt]

    # 1. B6.1: Fisher score cho 30 đặc trưng gốc & kiểm chứng trực giao V1–V28
    print("[features] 1/5 Tính Fisher score 30 đặc trưng gốc & kiểm chứng tính trực giao V1–V28...")
    df_fisher = compute_fisher_scores(X_tr_s, y_tr, feat_names)
    ortho_summary, v_corr_mat, v_vars = verify_v1_v28_orthogonality(X_tr_r, feat_names)

    top2_fisher = df_fisher["feature"].head(2).tolist()
    top5_v = [f for f in df_fisher["feature"].tolist() if f.startswith("V")][:5]
    print(f"  Top-2 Fisher (khớp B7 hand_calc): {top2_fisher}")
    print(
        f"  Kiểm chứng V1–V28 (Train): max|mean|={ortho_summary['v_max_abs_mean_train']:.4f}, "
        f"max|off-diag corr|={ortho_summary['v_max_abs_offdiag_corr']:.4f} ({ortho_summary['v_max_corr_pair']}), "
        f"phương sai giảm dần {ortho_summary['v_var_monotonic_pairs_of_27']}/27 cặp."
    )

    df_fisher["v_max_abs_offdiag_corr"] = ortho_summary["v_max_abs_offdiag_corr"]
    df_fisher["v_max_abs_mean_train"] = ortho_summary["v_max_abs_mean_train"]
    df_fisher.to_csv(RESULTS_TABLES_DIR / "table_3_1_fisher_and_v_orthogonality.csv", index=False, encoding="utf-8-sig")

    # 2. B6.2: Sinh 8 đặc trưng mới không rò rỉ
    print("[features] 2/5 Sinh 8 đặc trưng mới có cơ sở nghiệp vụ (chỉ fit trên train)...")
    F_tr, F_va, F_te, new_names, new_params = engineer_new_features(
        X_tr_r, y_tr, X_va_r, X_te_r, feat_names, top5_v
    )
    X_tr_ext = np.hstack([X_tr_s, F_tr])
    X_va_ext = np.hstack([X_va_s, F_va])
    X_te_ext = np.hstack([X_te_s, F_te])
    ext_names = feat_names + new_names
    print(f"  Đặc trưng mới ({len(new_names)} chiều): {new_names}")

    # 3. B6.3 & B6.4: Tự cài NumpyPCA (đối chứng sklearn <= 1e-6) & NumpyLDA
    print("[features] 3/5 Khớp NumpyPCA (đối chứng sklearn <= 1e-6) và NumpyLDA (Fisher 2 lớp)...")
    n_orig = X_tr_s.shape[1]
    np_pca = NumpyPCA(n_components=n_orig).fit(X_tr_s)
    sk_pca = SklearnPCA(n_components=n_orig, svd_solver="full").fit(X_tr_s)

    eigval_max_diff = float(np.max(np.abs(np_pca.explained_variance_ - sk_pca.explained_variance_)))
    evr_max_diff = float(np.max(np.abs(np_pca.explained_variance_ratio_ - sk_pca.explained_variance_ratio_)))
    comp_cos = np.abs(np.sum(np_pca.components_ * sk_pca.components_, axis=1))
    min_comp_cos = float(np.min(comp_cos))
    assert eigval_max_diff <= 1e-6, f"Sai số trị riêng NumpyPCA vs sklearn vượt 1e-6: {eigval_max_diff:.3e}"

    cum_evr = np.cumsum(np_pca.explained_variance_ratio_)
    k90 = int(np.searchsorted(cum_evr, 0.90) + 1)
    k95 = int(np.searchsorted(cum_evr, 0.95) + 1)

    np_lda = NumpyLDA(reg=1e-6).fit(X_tr_s, y_tr)
    Z_lda_tr = np_lda.transform(X_tr_s)
    Z_lda_va = np_lda.transform(X_va_s)
    Z_lda_te = np_lda.transform(X_te_s)
    lda_raw_ap = float(average_precision_score(y_va, Z_lda_va.ravel()))
    lda_raw_auc = float(roc_auc_score(y_va, Z_lda_va.ravel()))

    print(
        f"  NumpyPCA vs sklearn: max|Δλ|={eigval_max_diff:.2e} (PASS <= 1e-6), "
        f"min|cos(v)|={min_comp_cos:.12f}, k90={k90}, k95={k95}."
    )
    print(
        f"  NumpyLDA (C-1=1 chiều): Fisher J(w)={np_lda.fisher_criterion_:.4f}, "
        f"Val AP={lda_raw_ap:.4f}, ROC-AUC={lda_raw_auc:.4f}."
    )

    pca_lda_rows: list[dict[str, Any]] = []
    for k in range(n_orig):
        pca_lda_rows.append(
            {
                "component": f"PC{k + 1}",
                "numpy_eigenvalue": float(np_pca.explained_variance_[k]),
                "sklearn_eigenvalue": float(sk_pca.explained_variance_[k]),
                "abs_eigval_diff": float(abs(np_pca.explained_variance_[k] - sk_pca.explained_variance_[k])),
                "explained_var_ratio": float(np_pca.explained_variance_ratio_[k]),
                "cumulative_var_ratio": float(cum_evr[k]),
                "abs_component_cosine": float(comp_cos[k]),
                "pass_1e_6": float(abs(np_pca.explained_variance_[k] - sk_pca.explained_variance_[k])) <= 1e-6,
            }
        )
    df_pca_verify = pd.DataFrame(pca_lda_rows)
    df_pca_verify.to_csv(RESULTS_TABLES_DIR / "table_3_2_pca_lda_verification.csv", index=False, encoding="utf-8-sig")

    # 4. B6.5: Chọn lọc đặc trưng theo 3 họ (Filter Fisher, Embedded L1, Wrapper SFS) & so sánh bộ đặc trưng
    print("[features] 4/5 Chọn lọc đặc trưng (Filter Fisher, Embedded L1, Wrapper SFS) & so sánh 7 bộ đặc trưng...")
    df_fisher_ext = compute_fisher_scores(X_tr_ext, y_tr, ext_names)
    fisher_top15_idx = df_fisher_ext["feature_idx"].head(15).astype(int).tolist()

    # Họ nhúng (Embedded L1 Logistic chỉ khớp trên train — tương thích sklearn >= 1.8)
    try:
        l1_model = LogisticRegression(
            l1_ratio=1.0,
            C=0.05,
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
            max_iter=500,
        ).fit(X_tr_ext, y_tr)
    except TypeError:
        l1_model = LogisticRegression(
            penalty="l1",
            C=0.05,
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
            max_iter=500,
        ).fit(X_tr_ext, y_tr)
    l1_abs_coef = np.abs(l1_model.coef_.ravel())
    l1_selected_idx = [int(i) for i in np.argsort(l1_abs_coef)[::-1] if l1_abs_coef[i] > 1e-3][:18]
    if len(l1_selected_idx) < 5:
        l1_selected_idx = np.argsort(l1_abs_coef)[::-1][:15].astype(int).tolist()

    # Họ bọc (Wrapper SFS trên nhóm 16 ứng viên Fisher hàng đầu)
    sfs_pool = df_fisher_ext["feature_idx"].head(16).astype(int).tolist()
    sfs_selected_idx = _run_wrapper_sfs(X_tr_ext, y_tr, X_va_ext, y_va, sfs_pool, max_k=10, seed=seed)

    # Giảm chiều PCA (95% phương sai) trên tập mở rộng
    pca_ext = NumpyPCA(n_components=X_tr_ext.shape[1]).fit(X_tr_ext)
    k95_ext = int(np.searchsorted(np.cumsum(pca_ext.explained_variance_ratio_), 0.95) + 1)
    X_tr_pca95 = pca_ext.transform(X_tr_ext)[:, :k95_ext]
    X_va_pca95 = pca_ext.transform(X_va_ext)[:, :k95_ext]
    X_te_pca95 = pca_ext.transform(X_te_ext)[:, :k95_ext]

    # Chuẩn hóa Z-score cho chiếu LDA 1D (fit trên train)
    lda_mu = float(np.mean(Z_lda_tr))
    lda_sd = max(float(np.std(Z_lda_tr)), 1e-12)
    Z_lda_tr_s = (Z_lda_tr - lda_mu) / lda_sd
    Z_lda_va_s = (Z_lda_va - lda_mu) / lda_sd
    Z_lda_te_s = (Z_lda_te - lda_mu) / lda_sd

    feature_sets: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, list[str]]] = [
        ("1_Original_30", "Baseline (Gốc)", X_tr_s, X_va_s, X_te_s, feat_names),
        ("2_Original_plus_New_38", "Feature Engineering", X_tr_ext, X_va_ext, X_te_ext, ext_names),
        (
            "3_Filter_Fisher_Top15",
            "Filter (Fisher Score)",
            X_tr_ext[:, fisher_top15_idx],
            X_va_ext[:, fisher_top15_idx],
            X_te_ext[:, fisher_top15_idx],
            [ext_names[i] for i in fisher_top15_idx],
        ),
        (
            "4_Embedded_L1_Selected",
            "Embedded (L1 Logistic)",
            X_tr_ext[:, l1_selected_idx],
            X_va_ext[:, l1_selected_idx],
            X_te_ext[:, l1_selected_idx],
            [ext_names[i] for i in l1_selected_idx],
        ),
        (
            "5_Wrapper_SFS_Top10",
            "Wrapper (Forward SFS)",
            X_tr_ext[:, sfs_selected_idx],
            X_va_ext[:, sfs_selected_idx],
            X_te_ext[:, sfs_selected_idx],
            [ext_names[i] for i in sfs_selected_idx],
        ),
        (
            f"6_NumpyPCA_95pct_{k95_ext}d",
            "Dimensionality Reduction (PCA)",
            X_tr_pca95,
            X_va_pca95,
            X_te_pca95,
            [f"PC{i + 1}" for i in range(k95_ext)],
        ),
        (
            "7_NumpyLDA_1D",
            "Dimensionality Reduction (LDA)",
            Z_lda_tr_s,
            Z_lda_va_s,
            Z_lda_te_s,
            ["LDA_1"],
        ),
    ]

    cmp_rows: list[dict[str, Any]] = []
    set_arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}
    for set_name, fam, Xtr, Xva, Xte, cols in feature_sets:
        row, _ = _eval_feature_set_on_val(set_name, fam, Xtr, y_tr, Xva, y_va, amount_va, seed=seed)
        cmp_rows.append(row)
        set_arrays[set_name] = (Xtr, Xva, Xte, cols)

    df_cmp = pd.DataFrame(cmp_rows)
    df_cmp.to_csv(RESULTS_TABLES_DIR / "table_3_3_feature_set_comparison.csv", index=False, encoding="utf-8-sig")
    best_row = df_cmp.sort_values("val_ap", ascending=False).iloc[0]
    best_set_name = str(best_row["feature_set"])
    print("\n--- Bảng 3.3: So sánh các bộ đặc trưng trên tập Val ---")
    print(df_cmp[["feature_set", "n_features", "val_ap", "val_roc_auc", "r2_cost_opt_c5"]].to_string(index=False))
    print(f"  => Bộ đặc trưng tối ưu trên Val bàn giao Task 4: {best_set_name} (AP={best_row['val_ap']:.4f})")

    # 5. Xuất biểu đồ & bàn giao artifacts cho Task 4 (outputs/, gitignored)
    print("[features] 5/5 Xuất 3 biểu đồ B6 và lưu bộ đặc trưng bàn giao vào outputs/...")
    _plot_fisher_and_v_orthogonality(df_fisher, v_corr_mat, v_vars, ortho_summary)
    _plot_pca_and_lda(np_pca, Z_lda_va, y_va, np_lda.fisher_criterion_, k90, k95)
    _plot_feature_set_comparison(df_cmp)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    b_tr, b_va, b_te, b_cols = set_arrays[best_set_name]
    handoff_npz = OUTPUTS_DIR / "task2_features_handoff.npz"
    np.savez_compressed(
        handoff_npz,
        X_train_ext=X_tr_ext,
        X_val_ext=X_va_ext,
        X_test_ext=X_te_ext,
        X_train_best=b_tr,
        X_val_best=b_va,
        X_test_best=b_te,
        X_train_lda=Z_lda_tr_s,
        X_val_lda=Z_lda_va_s,
        X_test_lda=Z_lda_te_s,
        pca_components=np_pca.components_,
        pca_mean=np_pca.mean_,
        pca_eigenvalues=np_pca.explained_variance_,
        lda_w=np_lda.w_,
        top2_fisher_indices=np.array([feat_names.index(c) for c in top2_fisher], dtype=np.int64),
    )
    meta = {
        "seed": seed,
        "top2_fisher_features": top2_fisher,
        "orthogonality_v1_v28": ortho_summary,
        "new_features": new_params,
        "pca_max_eigval_diff_vs_sklearn": eigval_max_diff,
        "pca_k90": k90,
        "pca_k95": k95,
        "lda_max_components": 1,
        "lda_fisher_criterion": np_lda.fisher_criterion_,
        "lda_val_ap": lda_raw_ap,
        "lda_val_roc_auc": lda_raw_auc,
        "best_feature_set": best_set_name,
        "best_feature_columns": b_cols,
        "best_val_ap": float(best_row["val_ap"]),
        "sfs_selected_features": [ext_names[i] for i in sfs_selected_idx],
        "l1_selected_features": [ext_names[i] for i in l1_selected_idx],
    }
    (OUTPUTS_DIR / "task2_features_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(f"[features] Hoàn tất B6 trong {elapsed:.2f} giây. Bàn giao: {handoff_npz}")
    return {
        "fisher": df_fisher,
        "pca_verify": df_pca_verify,
        "comparison": df_cmp,
        "meta": meta,
    }


if __name__ == "__main__":
    run()
