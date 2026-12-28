"""TV2 (Đặng Trần Hà) — B4: Tự cài đặt Perceptron (PLA, Pocket) và kiểm tra khả tách tuyến tính.

Yêu cầu B4 & Đề 1 (tasks/TASK_2_DangTranHa.md):
    - Quy ước bắt buộc: nhãn y thuộc {+1 (gian lận), -1 (hợp lệ)}; véc tơ mở rộng x_tilde = (x, 1);
      khởi tạo w_tilde = 0; mẫu bị phân loại sai khi y * (w_tilde · x_tilde) <= 0 (kể cả bằng 0).
    - Tự cài đặt PLA và thuật toán Pocket bằng NumPy thuần (lưu nghiệm có ít lỗi nhất /
      tổn thất có trọng số tốt nhất sau mỗi epoch; hỗ trợ tái lập theo seed).
    - Theo dõi và vẽ số lỗi phân loại theo epoch trên >= 5 hạt giống ngẫu nhiên (xuất phát từ SEED=2045),
      so sánh có chuẩn hóa vs không chuẩn hóa, và chứng minh định lượng tính bất biến của PLA theo
      tốc độ học eta (eta in {0.01, 0.1, 1.0, 10.0}) khi khởi tạo w_tilde_0 = 0.
    - Kiểm tra tính khả tách tuyến tính bằng quy hoạch tuyến tính (`scipy.optimize.linprog`,
      phương pháp HiGHS kết hợp cắt mặt phẳng active-set) trên không gian 30D chuẩn hóa và 2D Top-2 Fisher.
    - So sánh định lượng PLA / Pocket / Weighted Pocket với Hồi quy Logistic (B3) và MLP (B5) trên tập `val`,
      vẽ biểu đồ vùng quyết định 2D (decision boundary) trên cặp đặc trưng mạnh nhất (Top-2 Fisher).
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
from scipy.optimize import linprog
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from src import (
    DEFAULT_SEED,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    ensure_result_dirs,
)
from src import features as features_mod
from src import mlp as mlp_mod
from src import optim_linear

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


# =============================================================================
# 1. Lõi PLA & Pocket thuần NumPy (đúng quy ước y in {+1, -1}, x_tilde=(x, 1), w0=0)
# =============================================================================


def _augment_ones(X: np.ndarray) -> np.ndarray:
    """Nối cột 1 vào cuối tạo x_tilde = (x, 1) trên float64."""
    X64 = np.asarray(X, dtype=np.float64)
    return np.hstack([X64, np.ones((X64.shape[0], 1), dtype=np.float64)])


def _sigmoid_stable(z: np.ndarray) -> np.ndarray:
    """Ánh xạ điểm biên (margin) về (0, 1) ổn định số để trực quan hóa hoặc tính ngưỡng."""
    z_c = np.clip(np.asarray(z, dtype=np.float64), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def train_pla_pocket(
    X: np.ndarray,
    y_pm1: np.ndarray,
    max_epochs: int = 50,
    lr: float = 1.0,
    seed: int = DEFAULT_SEED,
    pos_weight: float = 1.0,
) -> dict[str, object]:
    """Tự cài đặt PLA và Pocket bằng NumPy thuần theo quy ước chuẩn (nhãn ±1, x_tilde=(x, 1), w0=0).

    Kỹ thuật tăng tốc tương đương toán học tuyệt đối (bit-for-bit):
        Khi duyệt theo khối 512 mẫu, nếu toàn bộ khối đều thỏa `y_i (w · x_tilde_i) > 0`
        thì không có mẫu nào vi phạm -> bỏ qua khối bằng 1 phép nhân ma trận; chỉ duyệt tuần tự
        từng mẫu trên các khối có ít nhất 1 mẫu vi phạm (`<= 0`). Kết quả cập nhật trùng khớp 100%
        với vòng lặp tuần tự từng mẫu.
    """
    X_aug = _augment_ones(X)
    y_arr = np.asarray(y_pm1, dtype=np.float64).ravel()
    unique_y = set(np.unique(y_arr).tolist())
    if not unique_y.issubset({-1.0, 1.0}):
        raise ValueError(f"Nhãn y_pm1 phải thuộc {{-1, +1}}, nhận được: {sorted(unique_y)}")

    n_samples, d_aug = X_aug.shape
    w = np.zeros(d_aug, dtype=np.float64)  # Khởi tạo bắt buộc w_tilde_0 = 0
    w_pocket = w.copy()

    sample_w = np.where(y_arr > 0.0, float(pos_weight), 1.0)
    yx = X_aug * y_arr[:, np.newaxis]
    yx_weighted = yx * sample_w[:, np.newaxis]

    best_errors = n_samples + 1
    best_weighted_errors = float("inf")
    best_epoch = 0

    errors_per_epoch: list[int] = []
    weighted_errors_per_epoch: list[float] = []
    pocket_errors_per_epoch: list[int] = []
    updates_per_epoch: list[int] = []

    rng = np.random.default_rng(int(seed))
    block_size = 512
    converged = False
    epochs_run = 0

    for epoch in range(1, int(max_epochs) + 1):
        epochs_run = epoch
        perm = rng.permutation(n_samples)
        n_updates = 0

        for start in range(0, n_samples, block_size):
            idx_blk = perm[start : start + block_size]
            # Kiểm tra nhanh cả khối: nếu mọi mẫu đều có y*(w·x) > 0 thì không có cập nhật nào
            if np.all((yx[idx_blk] @ w) > 0.0):
                continue
            for idx in idx_blk:
                if float(np.dot(w, yx[idx])) <= 0.0:
                    w += lr * yx_weighted[idx]
                    n_updates += 1

        margins = yx @ w
        mis_mask = margins <= 0.0
        n_err = int(np.sum(mis_mask))
        w_err = float(np.sum(sample_w[mis_mask]))

        if w_err < best_weighted_errors:
            best_weighted_errors = w_err
            best_errors = n_err
            best_epoch = epoch
            w_pocket = w.copy()

        errors_per_epoch.append(n_err)
        weighted_errors_per_epoch.append(w_err)
        pocket_errors_per_epoch.append(best_errors)
        updates_per_epoch.append(n_updates)

        if n_err == 0:
            converged = True
            break

    return {
        "w_pla": w,
        "w_pocket": w_pocket,
        "errors_per_epoch": errors_per_epoch,
        "weighted_errors_per_epoch": weighted_errors_per_epoch,
        "pocket_errors_per_epoch": pocket_errors_per_epoch,
        "updates_per_epoch": updates_per_epoch,
        "converged": converged,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_errors": best_errors,
        "best_weighted_errors": best_weighted_errors,
    }


def predict_margin(X: np.ndarray, w_tilde: np.ndarray) -> np.ndarray:
    """Tính điểm biên có dấu w_tilde · x_tilde (dương -> dự báo gian lận +1)."""
    return _augment_ones(X) @ np.asarray(w_tilde, dtype=np.float64)


# =============================================================================
# 2. Kiểm tra tính khả tách tuyến tính bằng LP (scipy.optimize.linprog — HiGHS)
# =============================================================================


def check_linear_separability(
    X: np.ndarray,
    y_pm1: np.ndarray,
    max_neg_init: int = 3500,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Kiểm tra khả tách tuyến tính bằng quy hoạch tuyến tính biên mềm (active-set LP).

    Bài toán LP:
        min_{w_tilde, xi >= 0}  xi
        s.t.  y_i * (w_tilde · x_tilde_i) + xi >= 1  với mọi i trong tập ràng buộc S.

    Định lý toán học:
        - Nếu tồn tại tập con S mà nghiệm tối ưu xi* > 0 -> tập con không khả tách tuyến tính
          => tập dữ liệu đầy đủ CHẮC CHẮN KHÔNG khả tách tuyến tính (chứng chỉ toán học chặt chẽ).
        - Nếu xi* == 0 trên S, kiểm tra toàn bộ tập dữ liệu: nếu có mẫu vi phạm thì bổ sung vào S
          (cutting-plane) và giải lại cho tới khi hội tụ hoặc chứng minh vô nghiệm.
    """
    X_aug = _augment_ones(X)
    y_arr = np.asarray(y_pm1, dtype=np.float64).ravel()
    n_total, d_aug = X_aug.shape

    pos_idx = np.flatnonzero(y_arr > 0.0)
    neg_idx = np.flatnonzero(y_arr < 0.0)
    rng = np.random.default_rng(int(seed))

    # Chọn tập con khởi tạo giàu thông tin: toàn bộ lớp dương + các mẫu âm gần tâm dương nhất + ngẫu nhiên
    if len(neg_idx) > max_neg_init:
        mu_pos = np.mean(X[pos_idx], axis=0)
        dists = np.linalg.norm(X[neg_idx] - mu_pos, axis=1)
        n_hard = max_neg_init // 2
        hard_local = np.argpartition(dists, n_hard)[:n_hard]
        hard_neg = neg_idx[hard_local]
        rem_mask = np.ones(len(neg_idx), dtype=bool)
        rem_mask[hard_local] = False
        rand_neg = rng.choice(neg_idx[rem_mask], size=max_neg_init - n_hard, replace=False)
        active_idx = np.concatenate([pos_idx, hard_neg, rand_neg])
    else:
        active_idx = np.arange(n_total, dtype=np.int64)

    active_set = np.unique(active_idx)
    c_feas = np.zeros(d_aug, dtype=np.float64)
    bounds_feas = [(None, None)] * d_aug

    res = None
    w_sol = np.zeros(d_aug, dtype=np.float64)
    n_viol_full = n_total

    # Bước 1: Kiểm tra khả thi chặt (Strict Feasibility LP): y_i (w · x_i) >= 1
    for _round in range(6):
        yx_sub = X_aug[active_set] * y_arr[active_set, np.newaxis]
        res = linprog(c_feas, A_ub=-yx_sub, b_ub=-np.ones(len(active_set), dtype=np.float64), bounds=bounds_feas, method="highs")
        if res.status == 2 or not res.success:
            # Chứng chỉ vô nghiệm chặt (infeasible) trên tập con -> tập lớn CHẮC CHẮN không khả tách
            break
        w_sol = res.x
        full_margins = (X_aug @ w_sol) * y_arr
        viol_idx = np.flatnonzero(full_margins <= 0.0)
        n_viol_full = int(len(viol_idx))
        if n_viol_full == 0:
            break
        add_idx = viol_idx[: min(1000, len(viol_idx))]
        active_set = np.unique(np.concatenate([active_set, add_idx]))

    is_separable = bool(res is not None and res.success and n_viol_full == 0)

    # Bước 2: Nếu không khả tách, giải thêm L1 soft-margin LP (tối thiểu tổng độ lệch biên sum(xi_i))
    mean_hinge_slack = 0.0
    if not is_separable:
        yx_sub = X_aug[active_set] * y_arr[active_set, np.newaxis]
        m_sub = len(active_set)
        # Biến: [w_tilde (d_aug), xi_1..xi_m >= 0]; cực tiểu hóa mean(xi_i) s.t. -yx_sub @ w - xi <= -1
        from scipy.sparse import csc_matrix, hstack as sp_hstack, identity as sp_eye

        c_soft = np.concatenate([np.zeros(d_aug, dtype=np.float64), np.full(m_sub, 1.0 / m_sub, dtype=np.float64)])
        A_soft = sp_hstack([csc_matrix(-yx_sub), -sp_eye(m_sub, format="csc")], format="csc")
        b_soft = -np.ones(m_sub, dtype=np.float64)
        bounds_soft = [(-10.0, 10.0)] * d_aug + [(0.0, None)] * m_sub
        res_soft = linprog(c_soft, A_ub=A_soft, b_ub=b_soft, bounds=bounds_soft, method="highs")
        if res_soft.success:
            w_sol = res_soft.x[:d_aug]
            mean_hinge_slack = float(res_soft.fun)
            n_viol_full = int(np.sum(((X_aug @ w_sol) * y_arr) <= 0.0))
        else:
            mean_hinge_slack = float("nan")

    return {
        "linearly_separable": is_separable,
        "lp_status": int(res.status) if res is not None else -1,
        "lp_message": str(res.message) if res is not None else "LP failed",
        "min_slack_xi": mean_hinge_slack,
        "strict_feasibility": "Feasible (Separable)" if is_separable else "Infeasible (Non-separable)",
        "n_constraints_checked": int(len(active_set)),
        "n_total_samples": int(n_total),
        "full_dataset_violations": int(n_viol_full),
        "w_lp": w_sol,
    }


# =============================================================================
# 3. Đánh giá so sánh mô hình (B4.4) & Vẽ biểu đồ B4
# =============================================================================


def _compute_r2_cost_opt(
    y_val: np.ndarray,
    scores: np.ndarray,
    amount_val: np.ndarray,
    alert_cost: float = 5.0,
) -> float:
    """Chi phí R2 tối ưu trên tập val theo điểm xếp hạng scores."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y_b = np.asarray(y_val, dtype=np.int64).ravel()
    amt = np.asarray(amount_val, dtype=np.float64).ravel()
    cands = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 251)))
    best_cost = float("inf")
    for tau in cands:
        pred = s >= tau
        cost = float(np.sum(amt[(y_b == 1) & (~pred)]) + alert_cost * int(np.sum(pred)))
        if cost < best_cost:
            best_cost = cost
    return best_cost


def _eval_binary_model_on_val(
    name: str,
    y_val: np.ndarray,
    scores_val: np.ndarray,
    pred_bin_val: np.ndarray,
    amount_val: np.ndarray,
) -> dict[str, Any]:
    """Tổng hợp đầy đủ chỉ số đánh giá trên tập val."""
    ap = float(average_precision_score(y_val, scores_val))
    auc = float(roc_auc_score(y_val, scores_val))
    prec = float(precision_score(y_val, pred_bin_val, zero_division=0))
    rec = float(recall_score(y_val, pred_bin_val, zero_division=0))
    f1 = float(f1_score(y_val, pred_bin_val, zero_division=0))
    n_alerts = int(np.sum(pred_bin_val == 1))
    cost_default = float(np.sum(amount_val[(y_val == 1) & (pred_bin_val == 0)]) + 5.0 * n_alerts)
    cost_opt = _compute_r2_cost_opt(y_val, scores_val, amount_val, alert_cost=5.0)
    return {
        "model": name,
        "val_ap": ap,
        "val_roc_auc": auc,
        "val_precision": prec,
        "val_recall": rec,
        "val_f1": f1,
        "val_n_alerts": n_alerts,
        "val_r2_cost_default_c5": round(cost_default, 2),
        "val_r2_cost_opt_c5": round(cost_opt, 2),
    }


def _plot_pla_errors_and_eta(
    seed_histories: dict[int, dict[str, object]],
    unscaled_hist: dict[str, object],
    eta_results: list[dict[str, Any]],
) -> None:
    """Hình 4.4: Đường cong số lỗi PLA & Pocket trên 5 hạt giống + Chứng minh bất biến theo eta."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=150)

    # Panel 1: 5 hạt giống (chuẩn hóa Z-score) + Pocket tốt nhất + So sánh không chuẩn hóa
    colors = ["#2b6cb0", "#38a169", "#805ad5", "#dd6b20", "#319795"]
    for idx, (sd, res) in enumerate(seed_histories.items()):
        ep = np.arange(1, len(res["errors_per_epoch"]) + 1)
        axes[0].plot(
            ep,
            res["errors_per_epoch"],
            color=colors[idx % len(colors)],
            alpha=0.72,
            linewidth=1.5,
            label=f"PLA chuẩn hóa (seed={sd})",
        )
        if idx == 0:
            axes[0].plot(
                ep,
                res["pocket_errors_per_epoch"],
                color="#1a202c",
                linewidth=2.3,
                linestyle="--",
                label=f"Pocket tốt nhất (seed={sd}, min={res['best_errors']})",
            )

    ep_raw = np.arange(1, len(unscaled_hist["errors_per_epoch"]) + 1)
    axes[0].plot(
        ep_raw,
        unscaled_hist["errors_per_epoch"],
        color="#c53030",
        linewidth=1.8,
        linestyle=":",
        label=f"PLA KHÔNG chuẩn hóa (min={unscaled_hist['best_errors']})",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Số mẫu phân loại sai trên Train (thang log)")
    axes[0].set_title("Số lỗi PLA/Pocket qua 5 hạt giống & ảnh hưởng chuẩn hóa")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="upper right")

    # Panel 2: Chứng minh bất biến theo tốc độ học eta khi w_0 = 0
    etas = [r["eta"] for r in eta_results]
    norm_ratios = [r["norm_ratio_vs_eta1"] for r in eta_results]
    cos_sims = [r["unit_dir_cosine_vs_eta1"] for r in eta_results]

    ax_left = axes[1]
    ax_left.loglog(etas, norm_ratios, marker="o", linewidth=2.2, color="#2b6cb0", label="||w(η)|| / ||w(1)|| = η")
    ax_left.loglog(etas, etas, linestyle="--", color="gray", linewidth=1.2, label="Đường lý thuyết y = η")
    ax_left.set_xlabel("Tốc độ học η (thang log)")
    ax_left.set_ylabel("Tỉ số chuẩn ||w(η)|| / ||w(1)|| (thang log)", color="#2b6cb0")
    ax_left.set_title("Chứng minh bất biến PLA theo η khi khởi tạo w₀ = 0")
    ax_left.grid(True, alpha=0.3)

    ax_right = ax_left.twinx()
    ax_right.plot(etas, cos_sims, marker="s", linestyle="-.", linewidth=2.0, color="#38a169", label="cos(ŵ(η), ŵ(1)) = 1,0")
    ax_right.set_ylim(0.95, 1.05)
    ax_right.ticklabel_format(axis="y", useOffset=False)
    ax_right.set_ylabel("Độ tương đồng cosin hướng siêu phẳng", color="#38a169")

    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    ax_left.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_4_4_pla_pocket_errors_and_eta.png", bbox_inches="tight")
    plt.close(fig)


def _plot_2d_decision_boundaries(
    X_tr_2d: np.ndarray,
    y_tr: np.ndarray,
    X_va_2d: np.ndarray,
    y_va: np.ndarray,
    top2_names: list[str],
    seed: int,
) -> None:
    """Hình 4.5: So sánh vùng quyết định 2D trên cặp Top-2 Fisher (Pocket, Weighted Pocket, Logistic, MLP)."""
    y_tr_pm1 = np.where(y_tr == 1, 1.0, -1.0)
    pw_bal = float(np.sum(y_tr == 0) / max(1, int(np.sum(y_tr == 1))))

    # 1. Pocket (0-1 error chuẩn)
    res_p0 = train_pla_pocket(X_tr_2d, y_tr_pm1, max_epochs=25, lr=1.0, seed=seed, pos_weight=1.0)
    w_p0 = np.asarray(res_p0["w_pocket"], dtype=np.float64)

    # 2. Pocket có trọng số lớp
    res_pw = train_pla_pocket(X_tr_2d, y_tr_pm1, max_epochs=25, lr=1.0, seed=seed, pos_weight=25.0)
    w_pw = np.asarray(res_pw["w_pocket"], dtype=np.float64)

    # 3. Hồi quy Logistic 2D (NumPy B3)
    w_log2d, _ = optim_linear.fit_logistic_gd(
        X_tr_2d, y_tr, optimizer="adam", lr=0.05, l2_reg=1e-4, batch_size=1024, epochs=25, seed=seed
    )

    # 4. Mạng MLP 2D (NumPy B5: kiến trúc [2, 16, 8, 1])
    mlp_2d = mlp_mod.NumpyMLP(
        [2, 16, 8, 1], activation="relu", init_method="he", l2_reg=1e-4, pos_weight=1.0, seed=seed
    ).fit(
        X_tr_2d, y_tr, X_val=X_va_2d, y_val=y_va, epochs=20, batch_size=1024, lr=2e-3, patience=5
    )

    # Lưới 2D bao phủ vùng dữ liệu tập val (tập trung vùng có gian lận & hợp lệ)
    x_min = min(float(np.percentile(X_va_2d[:, 0], 0.05)), float(X_va_2d[y_va == 1, 0].min()) - 1.0)
    x_max = max(float(np.percentile(X_va_2d[:, 0], 99.95)), float(X_va_2d[y_va == 1, 0].max()) + 1.0)
    y_min = min(float(np.percentile(X_va_2d[:, 1], 0.05)), float(X_va_2d[y_va == 1, 1].min()) - 1.0)
    y_max = max(float(np.percentile(X_va_2d[:, 1], 99.95)), float(X_va_2d[y_va == 1, 1].max()) + 1.0)

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 220), np.linspace(y_min, y_max, 220))
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    # Lấy mẫu con hợp lệ của val để vẽ scatter mượt và thấy rõ toàn bộ điểm gian lận
    rng_plot = np.random.default_rng(seed)
    legit_idx = np.flatnonzero(y_va == 0)
    fraud_idx = np.flatnonzero(y_va == 1)
    sample_legit = rng_plot.choice(legit_idx, size=min(4000, len(legit_idx)), replace=False)

    models_2d = [
        (
            "Pocket chuẩn (0-1 error, w+=1)",
            lambda Xg: _sigmoid_stable(predict_margin(Xg, w_p0)),
            average_precision_score(y_va, predict_margin(X_va_2d, w_p0)),
        ),
        (
            "Pocket có trọng số (w+=25)",
            lambda Xg: _sigmoid_stable(predict_margin(Xg, w_pw)),
            average_precision_score(y_va, predict_margin(X_va_2d, w_pw)),
        ),
        (
            "Hồi quy Logistic (NumPy B3)",
            lambda Xg: optim_linear.predict_proba_logistic(Xg, w_log2d),
            average_precision_score(y_va, optim_linear.predict_proba_logistic(X_va_2d, w_log2d)),
        ),
        (
            "MLP phi tuyến [2-16-8-1] (NumPy B5)",
            lambda Xg: mlp_2d.predict_proba(Xg),
            average_precision_score(y_va, mlp_2d.predict_proba(X_va_2d)),
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 10.2), dpi=150)
    for ax, (title, score_fn, ap_2d) in zip(axes.ravel(), models_2d):
        Z = score_fn(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=np.linspace(0.0, 1.0, 21), cmap="RdBu_r", alpha=0.55)
        ax.contour(xx, yy, Z, levels=[0.5], colors=["black"], linewidths=1.8, linestyles=["--"])
        ax.scatter(
            X_va_2d[sample_legit, 0],
            X_va_2d[sample_legit, 1],
            s=8,
            c="#1a365d",
            alpha=0.22,
            label="Hợp lệ (Val mẫu con)",
        )
        ax.scatter(
            X_va_2d[fraud_idx, 0],
            X_va_2d[fraud_idx, 1],
            s=26,
            c="#e53e3e",
            edgecolors="white",
            linewidths=0.4,
            alpha=0.92,
            label="Gian lận (Val — 100%)",
        )
        ax.set_title(f"{title}\n2D Val AP = {ap_2d:.4f} (đường đứt: ranh quyết định 0,5)", fontsize=10)
        ax.set_xlabel(f"{top2_names[0]} (Z-score)")
        ax.set_ylabel(f"{top2_names[1]} (Z-score)")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.legend(fontsize=7.5, loc="lower left")
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Hình 4.5 — So sánh vùng quyết định 2D trên cặp Top-2 Fisher ({top2_names[0]}, {top2_names[1]}) "
        f"[tỉ lệ mất cân bằng train ≈ 1:{pw_bal:.0f}]",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_4_5_decision_boundaries_2d.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. Điểm vào chạy toàn bộ B4 (src/perceptron.py)
# =============================================================================


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> dict[str, Any]:
    """Điểm vào chạy toàn bộ thực nghiệm B4.1–B4.4 (PLA, Pocket, LP khả tách, vùng quyết định 2D)."""
    t0 = time.perf_counter()
    ensure_result_dirs()
    print(f"[perceptron] === Bắt đầu Task 2 — B4 (PLA, Pocket & Khả tách tuyến tính) | SEED = {seed} ===")

    splits = features_mod.load_task1_splits(data_path=data_path)
    X_tr_s = splits["X_train_scaled"]
    X_va_s = splits["X_val_scaled"]
    X_te_s = splits["X_test_scaled"]
    X_tr_r = splits["X_train_raw"]
    X_va_r = splits["X_val_raw"]
    y_tr = splits["y_train"]
    y_va = splits["y_val"]
    y_te = splits["y_test"]
    feat_names = [str(x) for x in splits["feature_names"].tolist()]
    amount_va = X_va_r[:, feat_names.index("Amount")]

    y_tr_pm1 = np.where(y_tr == 1, 1.0, -1.0)
    df_fisher = features_mod.compute_fisher_scores(X_tr_s, y_tr, feat_names)
    top2_names = df_fisher["feature"].head(2).tolist()
    top2_idx = df_fisher["feature_idx"].head(2).astype(int).tolist()

    # 1. B4.2a: Thực nghiệm PLA & Pocket qua 5 hạt giống ngẫu nhiên (xuất phát từ SEED=2045) + không chuẩn hóa
    print("[perceptron] 1/4 Chạy PLA & Pocket trên 5 hạt giống (chuẩn hóa vs không chuẩn hóa)...")
    seeds_5 = [seed + i for i in range(5)]
    seed_histories: dict[int, dict[str, object]] = {}
    seed_rows: list[dict[str, Any]] = []

    for sd in seeds_5:
        res_s = train_pla_pocket(X_tr_s, y_tr_pm1, max_epochs=30, lr=1.0, seed=sd, pos_weight=1.0)
        seed_histories[sd] = res_s
        m_va_pocket = predict_margin(X_va_s, np.asarray(res_s["w_pocket"], dtype=np.float64))
        seed_rows.append(
            {
                "experiment_group": "5_seeds_scaled",
                "seed": sd,
                "scaled": True,
                "eta": 1.0,
                "epochs_run": res_s["epochs_run"],
                "converged": res_s["converged"],
                "final_pla_errors": res_s["errors_per_epoch"][-1],
                "best_pocket_errors": res_s["best_errors"],
                "best_pocket_epoch": res_s["best_epoch"],
                "pocket_val_ap": float(average_precision_score(y_va, m_va_pocket)),
                "unit_dir_cosine_vs_eta1": 1.0,
                "norm_ratio_vs_eta1": 1.0,
                "max_epoch_error_diff_vs_eta1": 0,
            }
        )

    res_unscaled = train_pla_pocket(X_tr_r, y_tr_pm1, max_epochs=30, lr=1.0, seed=seed, pos_weight=1.0)
    m_va_unscaled = predict_margin(X_va_r, np.asarray(res_unscaled["w_pocket"], dtype=np.float64))
    seed_rows.append(
        {
            "experiment_group": "unscaled_comparison",
            "seed": seed,
            "scaled": False,
            "eta": 1.0,
            "epochs_run": res_unscaled["epochs_run"],
            "converged": res_unscaled["converged"],
            "final_pla_errors": res_unscaled["errors_per_epoch"][-1],
            "best_pocket_errors": res_unscaled["best_errors"],
            "best_pocket_epoch": res_unscaled["best_epoch"],
            "pocket_val_ap": float(average_precision_score(y_va, m_va_unscaled)),
            "unit_dir_cosine_vs_eta1": float("nan"),
            "norm_ratio_vs_eta1": float("nan"),
            "max_epoch_error_diff_vs_eta1": -1,
        }
    )

    # 2. B4.2b: Chứng minh tính bất biến của PLA theo tốc độ học eta khi w_0 = 0
    print("[perceptron] 2/4 Kiểm chứng tính bất biến PLA theo eta in {0.01, 0.1, 1.0, 10.0} (w0 = 0)...")
    etas = [0.01, 0.1, 1.0, 10.0]
    ref_res = seed_histories[seed]
    w_ref = np.asarray(ref_res["w_pla"], dtype=np.float64)
    w_ref_norm = float(np.linalg.norm(w_ref))
    w_ref_unit = w_ref / max(w_ref_norm, 1e-15)
    ref_errs = np.asarray(ref_res["errors_per_epoch"], dtype=np.int64)

    eta_results: list[dict[str, Any]] = []
    for eta in etas:
        res_e = ref_res if eta == 1.0 else train_pla_pocket(X_tr_s, y_tr_pm1, max_epochs=30, lr=eta, seed=seed)
        w_e = np.asarray(res_e["w_pla"], dtype=np.float64)
        w_e_norm = float(np.linalg.norm(w_e))
        w_e_unit = w_e / max(w_e_norm, 1e-15)
        cos_sim = float(np.dot(w_e_unit, w_ref_unit))
        norm_ratio = w_e_norm / max(w_ref_norm, 1e-15)
        max_err_diff = int(np.max(np.abs(np.asarray(res_e["errors_per_epoch"], dtype=np.int64) - ref_errs)))

        # Khẳng định toán học: khi w0 = 0, quỹ đạo lỗi & hướng siêu phẳng bất biến hoàn toàn theo eta > 0
        assert max_err_diff == 0, f"Vi phạm bất biến lỗi theo eta={eta}: max_err_diff={max_err_diff}"
        assert abs(cos_sim - 1.0) <= 1e-12, f"Vi phạm bất biến hướng theo eta={eta}: cos={cos_sim}"
        assert abs(norm_ratio - eta) <= 1e-10 * max(1.0, eta), f"Tỉ lệ chuẩn lệch eta={eta}: {norm_ratio}"

        m_va_e = predict_margin(X_va_s, np.asarray(res_e["w_pocket"], dtype=np.float64))
        eta_row = {
            "experiment_group": "eta_invariance",
            "seed": seed,
            "scaled": True,
            "eta": eta,
            "epochs_run": res_e["epochs_run"],
            "converged": res_e["converged"],
            "final_pla_errors": res_e["errors_per_epoch"][-1],
            "best_pocket_errors": res_e["best_errors"],
            "best_pocket_epoch": res_e["best_epoch"],
            "pocket_val_ap": float(average_precision_score(y_va, m_va_e)),
            "unit_dir_cosine_vs_eta1": cos_sim,
            "norm_ratio_vs_eta1": norm_ratio,
            "max_epoch_error_diff_vs_eta1": max_err_diff,
        }
        eta_results.append(eta_row)
        seed_rows.append(eta_row)

    df_seeds_eta = pd.DataFrame(seed_rows)
    df_seeds_eta.to_csv(
        RESULTS_TABLES_DIR / "table_4_5_pla_seeds_and_eta_invariance.csv", index=False, encoding="utf-8-sig"
    )
    print(
        f"  Kiểm chứng bất biến theo eta PASS 100%: max_err_diff=0, "
        f"min_cos={min(r['unit_dir_cosine_vs_eta1'] for r in eta_results):.15f}."
    )

    # 3. B4.3: Kiểm tra tính khả tách tuyến tính bằng LP (scipy.optimize.linprog — HiGHS)
    print("[perceptron] 3/4 Kiểm tra tính khả tách tuyến tính bằng LP (30D chuẩn hóa & 2D Top-2 Fisher)...")
    lp_30d = check_linear_separability(X_tr_s, y_tr_pm1, max_neg_init=4000, seed=seed)
    lp_2d = check_linear_separability(X_tr_s[:, top2_idx], y_tr_pm1, max_neg_init=4000, seed=seed)

    df_lp = pd.DataFrame(
        [
            {
                "space": "30D_standardized_train",
                "n_features": int(X_tr_s.shape[1]),
                "linearly_separable": lp_30d["linearly_separable"],
                "strict_feasibility": lp_30d["strict_feasibility"],
                "min_slack_xi": round(float(lp_30d["min_slack_xi"]), 6),
                "lp_status": lp_30d["lp_status"],
                "n_constraints_checked": lp_30d["n_constraints_checked"],
                "full_dataset_violations": lp_30d["full_dataset_violations"],
                "lp_message": lp_30d["lp_message"],
            },
            {
                "space": f"2D_top2_fisher ({top2_names[0]}, {top2_names[1]})",
                "n_features": 2,
                "linearly_separable": lp_2d["linearly_separable"],
                "strict_feasibility": lp_2d["strict_feasibility"],
                "min_slack_xi": round(float(lp_2d["min_slack_xi"]), 6),
                "lp_status": lp_2d["lp_status"],
                "n_constraints_checked": lp_2d["n_constraints_checked"],
                "full_dataset_violations": lp_2d["full_dataset_violations"],
                "lp_message": lp_2d["lp_message"],
            },
        ]
    )
    df_lp.to_csv(RESULTS_TABLES_DIR / "table_4_6_linear_separability_lp.csv", index=False, encoding="utf-8-sig")
    print(df_lp[["space", "linearly_separable", "min_slack_xi", "full_dataset_violations"]].to_string(index=False))

    # 4. B4.4: So sánh định lượng PLA/Pocket vs Logistic (B3) vs MLP (B5) & Vùng quyết định 2D
    print("[perceptron] 4/4 So sánh PLA/Pocket vs Logistic (B3) vs MLP (B5) trên Val & vẽ vùng quyết định 2D...")
    w_pla = np.asarray(ref_res["w_pla"], dtype=np.float64)
    w_pocket = np.asarray(ref_res["w_pocket"], dtype=np.float64)

    # Pocket có trọng số chi phí (khắc phục bẫy lỗi 0-1 trên dữ liệu cực mất cân bằng)
    res_wp = train_pla_pocket(X_tr_s, y_tr_pm1, max_epochs=30, lr=1.0, seed=seed, pos_weight=25.0)
    w_wpocket = np.asarray(res_wp["w_pocket"], dtype=np.float64)

    m_va_pla = predict_margin(X_va_s, w_pla)
    m_va_pocket = predict_margin(X_va_s, w_pocket)
    m_va_wpocket = predict_margin(X_va_s, w_wpocket)

    # Hồi quy Logistic NumPy (Task 1 — B3, dùng siêu tham số hội tụ tốt)
    w_log, _ = optim_linear.fit_logistic_gd(
        X_tr_s, y_tr, optimizer="adam", lr=0.01, l2_reg=1e-4, batch_size=1024, epochs=35, seed=seed
    )
    p_va_log = optim_linear.predict_proba_logistic(X_va_s, w_log)

    # MLP NumPy (Task 3 — B5): dùng trực tiếp kiến trúc chuẩn [30, 64, 32, 1] trên cùng bộ chia 30D
    mlp_ref = mlp_mod.NumpyMLP(
        [X_tr_s.shape[1], 64, 32, 1],
        activation="relu",
        init_method="he",
        l2_reg=1e-4,
        pos_weight=1.0,
        seed=seed,
    ).fit(
        X_tr_s, y_tr, X_val=X_va_s, y_val=y_va, epochs=25, batch_size=1024, lr=1e-3, patience=6
    )
    p_va_mlp = mlp_ref.predict_proba(X_va_s)

    cmp_rows = [
        _eval_binary_model_on_val("PLA (last epoch, w+=1)", y_va, m_va_pla, (m_va_pla > 0.0).astype(int), amount_va),
        _eval_binary_model_on_val(
            "Pocket (min 0-1 errors, w+=1)", y_va, m_va_pocket, (m_va_pocket > 0.0).astype(int), amount_va
        ),
        _eval_binary_model_on_val(
            "Pocket có trọng số (w+=25)", y_va, m_va_wpocket, (m_va_wpocket > 0.0).astype(int), amount_va
        ),
        _eval_binary_model_on_val(
            "Hồi quy Logistic (NumPy B3)", y_va, p_va_log, (p_va_log >= 0.5).astype(int), amount_va
        ),
        _eval_binary_model_on_val(
            "MLP [64, 32] ReLU (NumPy B5)", y_va, p_va_mlp, (p_va_mlp >= 0.5).astype(int), amount_va
        ),
    ]
    df_cmp = pd.DataFrame(cmp_rows)
    df_cmp.to_csv(RESULTS_TABLES_DIR / "table_4_7_perceptron_vs_logistic_mlp.csv", index=False, encoding="utf-8-sig")
    print("\n--- Bảng 4.7: So sánh PLA/Pocket vs Hồi quy Logistic vs MLP trên tập Val ---")
    print(df_cmp[["model", "val_ap", "val_roc_auc", "val_recall", "val_f1", "val_r2_cost_opt_c5"]].to_string(index=False))

    # Xuất biểu đồ B4
    _plot_pla_errors_and_eta(seed_histories, res_unscaled, eta_results)
    _plot_2d_decision_boundaries(X_tr_s[:, top2_idx], y_tr, X_va_s[:, top2_idx], y_va, top2_names, seed=seed)

    # Bàn giao điểm biên PLA/Pocket cho Task 4 (outputs/, gitignored; không dùng y_test để tinh chỉnh)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    handoff_npz = OUTPUTS_DIR / "task2_perceptron_predictions.npz"
    np.savez_compressed(
        handoff_npz,
        w_pla=w_pla,
        w_pocket=w_pocket,
        w_weighted_pocket=w_wpocket,
        val_pla_margin=m_va_pla,
        val_pocket_margin=m_va_pocket,
        val_weighted_pocket_margin=m_va_wpocket,
        test_pla_margin=predict_margin(X_te_s, w_pla),
        test_pocket_margin=predict_margin(X_te_s, w_pocket),
        test_weighted_pocket_margin=predict_margin(X_te_s, w_wpocket),
        y_val=y_va,
        y_test=y_te,
    )
    meta = {
        "seed": seed,
        "seeds_evaluated": seeds_5,
        "etas_verified": etas,
        "top2_fisher_features": top2_names,
        "lp_30d_separable": bool(lp_30d["linearly_separable"]),
        "lp_30d_min_slack_xi": float(lp_30d["min_slack_xi"]),
        "lp_2d_separable": bool(lp_2d["linearly_separable"]),
        "lp_2d_min_slack_xi": float(lp_2d["min_slack_xi"]),
    }
    (OUTPUTS_DIR / "task2_perceptron_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    print(f"\n[perceptron] Hoàn tất B4 trong {elapsed:.2f} giây. Bàn giao: {handoff_npz}")
    return {
        "seeds_eta": df_seeds_eta,
        "lp": df_lp,
        "comparison": df_cmp,
        "meta": meta,
    }


if __name__ == "__main__":
    run()
