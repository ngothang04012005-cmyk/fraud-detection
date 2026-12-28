"""TV1 (Ngô Văn Thắng) — B3: Tự cài đặt GD, SGD, mini-batch và momentum cho Hồi quy Logistic.

Yêu cầu B3 & Đề 1:
    - Tự cài đặt bằng NumPy (KHÔNG dùng autograd, KHÔNG gọi mô hình thư viện làm phần lõi).
    - Hồi quy logistic với hàm mất mát BCE có trọng số lớp + chính quy hóa L2; không phạt L2 lên bias.
    - Hỗ trợ tối thiểu 4 chế độ tối ưu: Batch GD ('gd'), SGD ('sgd'), Mini-batch GD ('minibatch'),
      Momentum ('momentum'), kèm chế độ mở rộng Nesterov ('nesterov') và Adam ('adam').
    - Thí nghiệm ít nhất 4 tốc độ học eta thang log và ảnh hưởng chuẩn hóa Z-score + chính quy hóa L2.
    - Kiểm tra gradient bằng sai phân hữu hạn (sai số tương đối <= 1e-6 trên float64).
    - Đối chứng với sklearn.linear_model.LogisticRegression cùng hệ số L2 (chênh AP trên val <= 0,005).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import (  # noqa: E402
    DATA_DIR,
    DEFAULT_SEED,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    ensure_result_dirs,
)
from src import data_prep  # noqa: E402

LOGISTIC_ARTIFACTS_PATH: Path = DATA_DIR / "task1_logistic_artifacts.npz"


def _augment_bias(X: np.ndarray) -> np.ndarray:
    """Nối cột 1 vào cuối ma trận đặc trưng để gộp hệ số tự do bias ở phần tử cuối w_tilde[-1]."""
    X64 = np.asarray(X, dtype=np.float64)
    ones = np.ones((X64.shape[0], 1), dtype=np.float64)
    return np.hstack([X64, ones])


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """Hàm sigmoid ổn định số tránh tràn mũ exp với giá trị z rất lớn hoặc rất nhỏ."""
    z_arr = np.asarray(z, dtype=np.float64)
    clipped = np.clip(z_arr, -500.0, 500.0)
    out = np.empty_like(clipped, dtype=np.float64)
    pos = clipped >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-clipped[pos]))
    ez = np.exp(clipped[~pos])
    out[~pos] = ez / (1.0 + ez)
    if np.ndim(z) == 0:
        return float(out)
    return out


def _softplus(u: np.ndarray) -> np.ndarray:
    """Tính log(1 + exp(u)) ổn định số."""
    u_clipped = np.clip(u, -500.0, 500.0)
    return np.maximum(u_clipped, 0.0) + np.log1p(np.exp(-np.abs(u_clipped)))


def predict_proba_logistic(X: np.ndarray, w_tilde: np.ndarray) -> np.ndarray:
    """Dự báo xác suất lớp 1 từ X chưa nối bias và vector tham số w_tilde=[w, b]."""
    X_aug = _augment_bias(X) if X.shape[1] + 1 == w_tilde.shape[0] else np.asarray(X, dtype=np.float64)
    return np.asarray(_sigmoid(X_aug @ w_tilde), dtype=np.float64)


def weighted_bce_loss_and_grad(
    X_aug: np.ndarray,
    y: np.ndarray,
    w_tilde: np.ndarray,
    l2_reg: float = 0.0,
    pos_weight: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Tính hàm mất mát BCE có trọng số lớp + L2 và gradient theo w_tilde (float64).

    Không áp dụng chính quy hóa L2 lên hệ số tự do `bias` (`w_tilde[-1]`).
    """
    X64 = np.asarray(X_aug, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    w64 = np.asarray(w_tilde, dtype=np.float64)
    n = float(X64.shape[0])

    sample_w = np.where(y64 == 1.0, float(pos_weight), 1.0)
    z = X64 @ w64
    bce_per_sample = sample_w * (y64 * _softplus(-z) + (1.0 - y64) * _softplus(z))
    w_no_bias = w64[:-1]
    loss = float(np.mean(bce_per_sample) + 0.5 * l2_reg * np.dot(w_no_bias, w_no_bias))

    p = np.asarray(_sigmoid(z), dtype=np.float64)
    residual = sample_w * (p - y64)
    grad = (X64.T @ residual) / n
    grad[:-1] += l2_reg * w_no_bias
    return loss, grad


def check_logistic_gradient(
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    w_tilde: np.ndarray,
    eps: float = 1e-7,
    l2_reg: float = 1e-4,
    pos_weight: float = 1.0,
) -> float:
    """Kiểm tra gradient giải tích bằng sai phân hữu hạn trung tâm trên mẫu con (yêu cầu <= 1e-6)."""
    X_arr = np.asarray(X_sample, dtype=np.float64)
    if X_arr.shape[1] + 1 == len(w_tilde):
        X_aug = _augment_bias(X_arr)
    else:
        X_aug = X_arr
    y_arr = np.asarray(y_sample, dtype=np.float64)
    w_arr = np.asarray(w_tilde, dtype=np.float64).copy()

    _, grad_analytic = weighted_bce_loss_and_grad(
        X_aug, y_arr, w_arr, l2_reg=l2_reg, pos_weight=pos_weight
    )
    grad_fd = np.zeros_like(w_arr, dtype=np.float64)
    for j in range(w_arr.shape[0]):
        w_plus = w_arr.copy()
        w_minus = w_arr.copy()
        w_plus[j] += eps
        w_minus[j] -= eps
        loss_plus, _ = weighted_bce_loss_and_grad(
            X_aug, y_arr, w_plus, l2_reg=l2_reg, pos_weight=pos_weight
        )
        loss_minus, _ = weighted_bce_loss_and_grad(
            X_aug, y_arr, w_minus, l2_reg=l2_reg, pos_weight=pos_weight
        )
        grad_fd[j] = (loss_plus - loss_minus) / (2.0 * eps)

    denom = max(float(np.linalg.norm(grad_analytic)), float(np.linalg.norm(grad_fd)), 1e-12)
    rel_err = float(np.linalg.norm(grad_analytic - grad_fd) / denom)
    return rel_err


def fit_logistic_detailed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    optimizer: str = "momentum",
    lr: float = 0.05,
    l2_reg: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 50,
    beta: float = 0.9,
    seed: int = DEFAULT_SEED,
    pos_weight: float = 1.0,
) -> dict[str, Any]:
    """Huấn luyện hồi quy logistic bằng NumPy thuần và ghi nhận lịch sử chi tiết."""
    opt_name = optimizer.lower().strip()
    valid_opts = {"gd", "sgd", "minibatch", "momentum", "nesterov", "adam"}
    if opt_name not in valid_opts:
        raise ValueError(f"Optimizer `{optimizer}` không hợp lệ. Chọn trong: {sorted(valid_opts)}")

    X_aug = _augment_bias(X_train)
    y64 = np.asarray(y_train, dtype=np.float64)
    n_samples, d = X_aug.shape

    X_val_aug = _augment_bias(X_val) if X_val is not None else None
    y_val64 = np.asarray(y_val, dtype=np.float64) if y_val is not None else None

    w_tilde = np.zeros(d, dtype=np.float64)
    velocity = np.zeros(d, dtype=np.float64)
    m_adam = np.zeros(d, dtype=np.float64)
    v_adam = np.zeros(d, dtype=np.float64)
    adam_beta1 = beta
    adam_beta2 = 0.999
    adam_eps = 1e-8
    step_t = 0

    rng = np.random.default_rng(seed)
    sample_w_all = np.where(y64 == 1.0, float(pos_weight), 1.0)

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_aps: list[float] = []
    diverged = False

    t0 = time.perf_counter()

    for _epoch in range(epochs):
        if opt_name == "gd":
            _, grad = weighted_bce_loss_and_grad(
                X_aug, y64, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
            )
            w_tilde = w_tilde - lr * grad
            if not np.all(np.isfinite(w_tilde)) or float(np.max(np.abs(w_tilde))) > 1e6:
                diverged = True

        elif opt_name == "sgd":
            perm = rng.permutation(n_samples)
            for idx in perm:
                x_i = X_aug[idx]
                y_i = y64[idx]
                sw_i = sample_w_all[idx]
                z_i = float(x_i @ w_tilde)
                if not np.isfinite(z_i):
                    diverged = True
                    break
                p_i = float(_sigmoid(z_i))
                grad_i = (sw_i * (p_i - y_i)) * x_i
                grad_i[:-1] += l2_reg * w_tilde[:-1]
                w_tilde -= lr * grad_i
                if not np.all(np.isfinite(w_tilde)) or float(np.max(np.abs(w_tilde))) > 1e6:
                    diverged = True
                    break

        else:
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch_idx = perm[start : start + batch_size]
                Xb = X_aug[batch_idx]
                yb = y64[batch_idx]

                if opt_name == "minibatch":
                    _, grad = weighted_bce_loss_and_grad(
                        Xb, yb, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
                    )
                    w_tilde = w_tilde - lr * grad
                elif opt_name == "momentum":
                    _, grad = weighted_bce_loss_and_grad(
                        Xb, yb, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
                    )
                    velocity = beta * velocity + grad
                    w_tilde = w_tilde - lr * velocity
                elif opt_name == "nesterov":
                    w_look = w_tilde - lr * beta * velocity
                    _, grad = weighted_bce_loss_and_grad(
                        Xb, yb, w_look, l2_reg=l2_reg, pos_weight=pos_weight
                    )
                    velocity = beta * velocity + grad
                    w_tilde = w_tilde - lr * velocity
                elif opt_name == "adam":
                    step_t += 1
                    _, grad = weighted_bce_loss_and_grad(
                        Xb, yb, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
                    )
                    m_adam = adam_beta1 * m_adam + (1.0 - adam_beta1) * grad
                    v_adam = adam_beta2 * v_adam + (1.0 - adam_beta2) * (grad * grad)
                    m_hat = m_adam / (1.0 - adam_beta1 ** step_t)
                    v_hat = v_adam / (1.0 - adam_beta2 ** step_t)
                    w_tilde = w_tilde - lr * m_hat / (np.sqrt(v_hat) + adam_eps)

                if not np.all(np.isfinite(w_tilde)) or float(np.max(np.abs(w_tilde))) > 1e6:
                    diverged = True
                    break

        if diverged:
            train_losses.append(float("nan"))
            if X_val_aug is not None and y_val64 is not None:
                val_losses.append(float("nan"))
                val_aps.append(float("nan"))
            break

        tr_loss, _ = weighted_bce_loss_and_grad(
            X_aug, y64, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
        )
        train_losses.append(float(tr_loss))

        if X_val_aug is not None and y_val64 is not None:
            va_loss, _ = weighted_bce_loss_and_grad(
                X_val_aug, y_val64, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
            )
            va_probs = predict_proba_logistic(X_val_aug, w_tilde)
            va_ap = float(average_precision_score(y_val64, va_probs))
            val_losses.append(float(va_loss))
            val_aps.append(va_ap)

    elapsed = time.perf_counter() - t0
    if not diverged:
        _, final_grad = weighted_bce_loss_and_grad(
            X_aug, y64, w_tilde, l2_reg=l2_reg, pos_weight=pos_weight
        )
        grad_norm = float(np.linalg.norm(final_grad))
    else:
        grad_norm = float("inf")

    return {
        "w_tilde": w_tilde,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_aps": val_aps,
        "grad_norm": grad_norm,
        "diverged": diverged,
        "elapsed_sec": elapsed,
    }


def fit_logistic_gd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    optimizer: str = "momentum",
    lr: float = 0.05,
    l2_reg: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 50,
    beta: float = 0.9,
    seed: int = DEFAULT_SEED,
    pos_weight: float = 1.0,
) -> tuple[np.ndarray, list[float]]:
    """Huấn luyện hồi quy logistic theo GD / SGD / mini-batch / momentum / nesterov / adam."""
    res = fit_logistic_detailed(
        X_train=X_train,
        y_train=y_train,
        optimizer=optimizer,
        lr=lr,
        l2_reg=l2_reg,
        batch_size=batch_size,
        epochs=epochs,
        beta=beta,
        seed=seed,
        pos_weight=pos_weight,
    )
    return res["w_tilde"], res["train_losses"]


def _load_splits_or_prepare(seed: int, data_path: Path | None) -> dict[str, np.ndarray]:
    """Đọc tệp splits chuẩn hóa từ data_prep; tự động chạy data_prep nếu chưa tồn tại."""
    if not data_prep.PROCESSED_SPLITS_PATH.exists():
        data_prep.run(seed=seed, data_path=data_path)
    with np.load(data_prep.PROCESSED_SPLITS_PATH, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def _run_gradient_check_experiment(
    X_train: np.ndarray, y_train: np.ndarray, seed: int
) -> pd.DataFrame:
    """B3.4: Kiểm tra gradient bằng sai phân hữu hạn trên mẫu phân tầng 64 giao dịch."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    pick_pos = rng.choice(pos_idx, size=min(32, len(pos_idx)), replace=False)
    pick_neg = rng.choice(neg_idx, size=min(32, len(neg_idx)), replace=False)
    sub_idx = np.concatenate([pick_pos, pick_neg])
    X_sub = X_train[sub_idx]
    y_sub = y_train[sub_idx]
    w_init = rng.normal(0.0, 0.25, size=X_sub.shape[1] + 1).astype(np.float64)

    configs = [
        ("unweighted_no_l2", 0.0, 1.0, 1e-7),
        ("unweighted_l2_1e-4", 1e-4, 1.0, 1e-7),
        ("weighted_pos20_l2_1e-3", 1e-3, 20.0, 1e-7),
    ]
    rows: list[dict[str, Any]] = []
    for name, l2_reg, pos_w, eps in configs:
        rel_err = check_logistic_gradient(
            X_sub, y_sub, w_init, eps=eps, l2_reg=l2_reg, pos_weight=pos_w
        )
        assert rel_err <= 1e-6, f"Gradient check thất bại cho {name}: rel_err={rel_err:.3e}"
        rows.append(
            {
                "config": name,
                "n_sample": int(len(sub_idx)),
                "l2_reg": l2_reg,
                "pos_weight": pos_w,
                "eps": eps,
                "relative_error": rel_err,
                "threshold": 1e-6,
                "status": "PASS",
            }
        )
    df_grad = pd.DataFrame(rows)
    df_grad.to_csv(RESULTS_TABLES_DIR / "table_4_1_gradient_check.csv", index=False, encoding="utf-8-sig")
    return df_grad


def _run_lr_scaling_l2_experiment(
    X_tr_s: np.ndarray,
    X_va_s: np.ndarray,
    X_tr_raw: np.ndarray,
    X_va_raw: np.ndarray,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    """B3.2: Thí nghiệm >= 4 tốc độ học (có vs không chuẩn hóa) và chính quy hóa L2."""
    lrs = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0]
    rows: list[dict[str, Any]] = []
    curves_scaled: dict[float, list[float]] = {}
    curves_raw: dict[float, list[float]] = {}

    for scaling_label, Xtr_in, Xva_in in [
        ("scaled_zscore", X_tr_s, X_va_s),
        ("unscaled_raw", X_tr_raw, X_va_raw),
    ]:
        for lr in lrs:
            res = fit_logistic_detailed(
                Xtr_in,
                y_tr,
                Xva_in,
                y_va,
                optimizer="gd",
                lr=lr,
                l2_reg=1e-4,
                epochs=60,
                seed=seed,
                pos_weight=1.0,
            )
            if scaling_label == "scaled_zscore":
                curves_scaled[lr] = res["train_losses"]
            else:
                curves_raw[lr] = res["train_losses"]

            final_va_ap = res["val_aps"][-1] if res["val_aps"] and np.isfinite(res["val_aps"][-1]) else float("nan")
            probs_va = predict_proba_logistic(Xva_in, res["w_tilde"]) if not res["diverged"] else None
            va_auc = (
                float(roc_auc_score(y_va, probs_va))
                if probs_va is not None and np.all(np.isfinite(probs_va))
                else float("nan")
            )
            rows.append(
                {
                    "experiment": "lr_x_scaling_gd",
                    "scaling": scaling_label,
                    "optimizer": "gd",
                    "lr": lr,
                    "l2_reg": 1e-4,
                    "epochs_ran": len(res["train_losses"]),
                    "final_train_loss": res["train_losses"][-1],
                    "final_val_loss": res["val_losses"][-1],
                    "val_ap": final_va_ap,
                    "val_roc_auc": va_auc,
                    "weight_l2_norm": float(np.linalg.norm(res["w_tilde"][:-1])) if not res["diverged"] else float("inf"),
                    "grad_norm": res["grad_norm"],
                    "diverged": res["diverged"],
                }
            )

    l2_values = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    l2_aps: list[float] = []
    l2_norms: list[float] = []
    for l2_val in l2_values:
        res = fit_logistic_detailed(
            X_tr_s,
            y_tr,
            X_va_s,
            y_va,
            optimizer="momentum",
            lr=0.1,
            l2_reg=l2_val,
            batch_size=1024,
            epochs=25,
            beta=0.9,
            seed=seed,
            pos_weight=1.0,
        )
        probs_va = predict_proba_logistic(X_va_s, res["w_tilde"])
        va_ap = float(average_precision_score(y_va, probs_va))
        va_auc = float(roc_auc_score(y_va, probs_va))
        w_norm = float(np.linalg.norm(res["w_tilde"][:-1]))
        l2_aps.append(va_ap)
        l2_norms.append(w_norm)
        rows.append(
            {
                "experiment": "l2_sweep_momentum",
                "scaling": "scaled_zscore",
                "optimizer": "momentum",
                "lr": 0.1,
                "l2_reg": l2_val,
                "epochs_ran": len(res["train_losses"]),
                "final_train_loss": res["train_losses"][-1],
                "final_val_loss": res["val_losses"][-1],
                "val_ap": va_ap,
                "val_roc_auc": va_auc,
                "weight_l2_norm": w_norm,
                "grad_norm": res["grad_norm"],
                "diverged": res["diverged"],
            }
        )

    df_exp = pd.DataFrame(rows)
    df_exp.to_csv(RESULTS_TABLES_DIR / "table_4_2_lr_scaling_l2.csv", index=False, encoding="utf-8-sig")

    # Vẽ Hình 4.1
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), dpi=150)
    for lr in lrs:
        ys = curves_scaled[lr]
        valid = [y for y in ys if np.isfinite(y)]
        if len(valid) > 1 and np.isfinite(ys[-1]):
            axes[0].plot(range(1, len(ys) + 1), ys, linewidth=1.8, label=f"eta={lr}")
        else:
            axes[0].plot(
                [1],
                [valid[0] if valid else 1.0],
                marker="x",
                markersize=8,
                label=f"eta={lr} (phân kỳ)",
            )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch (Batch GD)")
    axes[0].set_ylabel("Train BCE + L2 Loss (log)")
    axes[0].set_title("(a) Ảnh hưởng tốc độ học (Có chuẩn hóa)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)

    # Panel (b): So sánh cặp trực tiếp Có chuẩn hóa vs Không chuẩn hóa tại eta in {1e-3, 1e-2, 1e-1, 1.0}
    paired_lrs = [1e-3, 1e-2, 1e-1, 1.0]
    x_pos = np.arange(len(paired_lrs))
    width = 0.36
    vals_s = [
        float(curves_scaled[lr][-1]) if np.isfinite(curves_scaled[lr][-1]) else 1e6
        for lr in paired_lrs
    ]
    vals_u = [
        min(float(curves_raw[lr][-1]), 1e6) if np.isfinite(curves_raw[lr][-1]) else 1e6
        for lr in paired_lrs
    ]
    axes[1].bar(x_pos - width / 2, vals_s, width, color="#2b6cb0", label="Có chuẩn hóa Z-score")
    axes[1].bar(x_pos + width / 2, vals_u, width, color="#c53030", label="Không chuẩn hóa (raw)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([f"eta={lr}" for lr in paired_lrs], fontsize=8.5)
    axes[1].set_ylabel("Train Loss sau 60 epochs (log)")
    axes[1].set_title("(b) Chuẩn hóa Z-score vs Không chuẩn hóa")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8)

    # Panel (c): L2 regularization sweep
    l2_labels = [f"{v:.0e}" if v > 0 else "0" for v in l2_values]
    ax_c2 = axes[2].twinx()
    lns1 = axes[2].plot(range(len(l2_values)), l2_aps, marker="o", color="#2f855a", linewidth=2.0, label="Val AP")
    lns2 = ax_c2.plot(range(len(l2_values)), l2_norms, marker="s", linestyle="--", color="#dd6b20", linewidth=1.8, label="||w||_2")
    axes[2].set_xticks(range(len(l2_values)))
    axes[2].set_xticklabels(l2_labels, fontsize=8.5)
    axes[2].set_xlabel("Hệ số chính quy hóa L2 (lambda)")
    axes[2].set_ylabel("Validation AP", color="#2f855a")
    ax_c2.set_ylabel("Chuẩn trọng số ||w||_2", color="#dd6b20")
    axes[2].set_title("(c) Tác động của L2 (Momentum)")
    axes[2].grid(True, alpha=0.25)
    lns = lns1 + lns2
    axes[2].legend(lns, [l.get_label() for l in lns], loc="best", fontsize=8)

    fig.suptitle("Hình 4.1 — Thực nghiệm Tốc độ học, Chuẩn hóa Z-score và Chính quy hóa L2", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_4_1_lr_and_scaling.png")
    plt.close(fig)
    return df_exp


def _run_optimizer_comparison(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> pd.DataFrame:
    """B3.1 & B3.3: So sánh Batch GD, SGD, Mini-batch, Momentum, Nesterov và Adam."""
    specs = [
        ("gd", 0.5, 170235, 30, 0.9),
        ("sgd", 0.005, 1, 5, 0.9),
        ("minibatch", 0.1, 1024, 30, 0.9),
        ("momentum", 0.05, 1024, 30, 0.9),
        ("nesterov", 0.05, 1024, 30, 0.9),
        ("adam", 0.01, 1024, 30, 0.9),
    ]
    rows: list[dict[str, Any]] = []
    hist_curves: dict[str, dict[str, list[float]]] = {}

    for opt_name, lr, bs, ep, beta in specs:
        res = fit_logistic_detailed(
            X_tr,
            y_tr,
            X_va,
            y_va,
            optimizer=opt_name,
            lr=lr,
            l2_reg=1e-4,
            batch_size=bs,
            epochs=ep,
            beta=beta,
            seed=seed,
            pos_weight=1.0,
        )
        va_probs = predict_proba_logistic(X_va, res["w_tilde"])
        va_ap = float(average_precision_score(y_va, va_probs))
        va_auc = float(roc_auc_score(y_va, va_probs))
        hist_curves[opt_name] = {"train_loss": res["train_losses"], "val_ap": res["val_aps"]}
        rows.append(
            {
                "optimizer": opt_name,
                "lr": lr,
                "batch_size": bs,
                "epochs": ep,
                "final_train_loss": res["train_losses"][-1],
                "final_val_loss": res["val_losses"][-1],
                "val_ap": va_ap,
                "val_roc_auc": va_auc,
                "grad_norm": res["grad_norm"],
                "elapsed_sec": round(res["elapsed_sec"], 3),
            }
        )

    df_opt = pd.DataFrame(rows)
    df_opt.to_csv(RESULTS_TABLES_DIR / "table_4_3_optimizer_comparison.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=150)
    palette = {
        "gd": "#4a5568",
        "sgd": "#d69e2e",
        "minibatch": "#3182ce",
        "momentum": "#c53030",
        "nesterov": "#805ad5",
        "adam": "#2f855a",
    }
    for opt_name, _, _, _, _ in specs:
        ep_axis = range(1, len(hist_curves[opt_name]["train_loss"]) + 1)
        axes[0].plot(
            ep_axis,
            hist_curves[opt_name]["train_loss"],
            label=opt_name,
            color=palette[opt_name],
            linewidth=1.9,
        )
        axes[1].plot(
            ep_axis,
            hist_curves[opt_name]["val_ap"],
            label=opt_name,
            color=palette[opt_name],
            linewidth=1.9,
        )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train BCE + L2 Loss (log)")
    axes[0].set_title("(a) Quỹ đạo giảm hàm mất mát trên Train")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(fontsize=8.5)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Average Precision (AP)")
    axes[1].set_title("(b) Chất lượng AP trên tập Validation")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("Hình 4.2 — So sánh 6 biến thể tối ưu tự cài đặt bằng NumPy thuần", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_4_2_optimizer_curves.png")
    plt.close(fig)
    return df_opt


def _fit_converged_numpy_logistic(
    X_tr: np.ndarray, y_tr: np.ndarray, l2_reg: float, pos_weight: float, seed: int
) -> np.ndarray:
    """Barzilai-Borwein Gradient Descent (Armijo backtracking) thuần NumPy để hội tụ sát cực tiểu lồi."""
    _ = seed
    X_aug = _augment_bias(X_tr)
    y64 = np.asarray(y_tr, dtype=np.float64)
    w = np.zeros(X_aug.shape[1], dtype=np.float64)
    loss, g = weighted_bce_loss_and_grad(X_aug, y64, w, l2_reg=l2_reg, pos_weight=pos_weight)
    step = 1.0 / max(1.0, pos_weight)

    for it in range(300):
        g_norm2 = float(np.dot(g, g))
        if np.sqrt(g_norm2) < 1e-8:
            break
        alpha = step
        w_try = w
        loss_try = loss
        g_try = g
        while alpha > 1e-10:
            w_try = w - alpha * g
            loss_try, g_try = weighted_bce_loss_and_grad(
                X_aug, y64, w_try, l2_reg=l2_reg, pos_weight=pos_weight
            )
            if loss_try <= loss - 1e-4 * alpha * g_norm2:
                break
            alpha *= 0.5
        s = w_try - w
        y_diff = g_try - g
        sy = float(np.dot(s, y_diff))
        yy = float(np.dot(y_diff, y_diff))
        w, loss, g = w_try, loss_try, g_try
        if sy > 1e-16 and yy > 1e-16:
            step = (float(np.dot(s, s)) / sy) if (it % 2 == 0) else (sy / yy)
            step = float(np.clip(step, 1e-3, 500.0))
        else:
            step = 1.0
    return w


def _run_sklearn_reference(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """B3.4: Đối chứng NumPy Logistic với sklearn.linear_model.LogisticRegression (|ΔAP| <= 0.005)."""
    n_train = len(y_tr)
    l2_reg = 1e-4
    alpha_exact = n_train * l2_reg
    c_equiv = 1.0 / alpha_exact

    rows: list[dict[str, Any]] = []
    artifacts: dict[str, np.ndarray] = {}

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=150)

    for ax, (tag, pos_w) in zip(axes, [("unweighted", 1.0), ("weighted_10x", 10.0)]):
        w_np = _fit_converged_numpy_logistic(X_tr, y_tr, l2_reg=l2_reg, pos_weight=pos_w, seed=seed)
        p_np = predict_proba_logistic(X_va, w_np)

        sk_model = LogisticRegression(
            alpha=alpha_exact,
            fit_intercept=True,
            class_weight={0: 1.0, 1: pos_w},
            solver="lbfgs",
            max_iter=2000,
            tol=1e-9,
            random_state=seed,
        )
        sk_model.fit(X_tr, y_tr)
        p_sk = sk_model.predict_proba(X_va)[:, 1]
        w_sk = np.concatenate([sk_model.coef_.ravel(), sk_model.intercept_.ravel()])

        ap_np = float(average_precision_score(y_va, p_np))
        ap_sk = float(average_precision_score(y_va, p_sk))
        ap_diff = abs(ap_np - ap_sk)
        auc_np = float(roc_auc_score(y_va, p_np))
        auc_sk = float(roc_auc_score(y_va, p_sk))
        param_diff = float(np.linalg.norm(w_np - w_sk))

        assert ap_diff <= 0.005, (
            f"Sai lệch AP vượt 0.005 cho `{tag}`: NumPy={ap_np:.5f}, sklearn={ap_sk:.5f}, diff={ap_diff:.5f}"
        )

        rows.append(
            {
                "setting": tag,
                "pos_weight": pos_w,
                "l2_reg": l2_reg,
                "sklearn_alpha": round(alpha_exact, 4),
                "sklearn_C_equiv": round(c_equiv, 6),
                "val_ap_numpy": round(ap_np, 6),
                "val_ap_sklearn": round(ap_sk, 6),
                "abs_ap_diff": round(ap_diff, 6),
                "val_roc_auc_numpy": round(auc_np, 6),
                "val_roc_auc_sklearn": round(auc_sk, 6),
                "param_l2_diff": round(param_diff, 6),
                "status_within_0.005": "PASS" if ap_diff <= 0.005 else "FAIL",
            }
        )

        artifacts[f"w_{tag}"] = w_np
        artifacts[f"p_val_{tag}"] = p_np

        pr_np, rc_np, _ = precision_recall_curve(y_va, p_np)
        pr_sk, rc_sk, _ = precision_recall_curve(y_va, p_sk)
        ax.plot(rc_np, pr_np, linewidth=2.2, color="#2b6cb0", label=f"NumPy (AP={ap_np:.4f})")
        ax.plot(rc_sk, pr_sk, linewidth=1.8, linestyle="--", color="#c53030", label=f"sklearn (AP={ap_sk:.4f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{tag} (|ΔAP| = {ap_diff:.6f})")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower left", fontsize=8.5)

    w_l2_best = _fit_converged_numpy_logistic(X_tr, y_tr, l2_reg=1e-2, pos_weight=1.0, seed=seed)
    artifacts["w_l2_best"] = w_l2_best
    artifacts["p_val_l2_best"] = predict_proba_logistic(X_va, w_l2_best)

    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(RESULTS_TABLES_DIR / "table_4_4_sklearn_comparison.csv", index=False, encoding="utf-8-sig")

    fig.suptitle("Hình 4.3 — Đối chứng đường cong Precision–Recall giữa NumPy Logistic và sklearn", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_4_3_sklearn_pr_comparison.png")
    plt.close(fig)

    np.savez_compressed(LOGISTIC_ARTIFACTS_PATH, **artifacts)
    return df_cmp, artifacts


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy thí nghiệm B3 (tốc độ học, bộ tối ưu, kiểm tra gradient, đối chứng sklearn)."""
    ensure_result_dirs()
    splits = _load_splits_or_prepare(seed=seed, data_path=data_path)
    X_tr_s = splits["X_train_scaled"]
    X_va_s = splits["X_val_scaled"]
    X_tr_raw = splits["X_train_raw"]
    X_va_raw = splits["X_val_raw"]
    y_tr = splits["y_train"]
    y_va = splits["y_val"]

    df_grad = _run_gradient_check_experiment(X_tr_s, y_tr, seed=seed)
    max_grad_err = float(df_grad["relative_error"].max())
    print(f"[optim_linear] Gradient check (3 cấu hình): max rel_err = {max_grad_err:.3e} <= 1e-6 -> PASS.")

    df_lr = _run_lr_scaling_l2_experiment(X_tr_s, X_va_s, X_tr_raw, X_va_raw, y_tr, y_va, seed=seed)
    print(f"[optim_linear] Hoàn tất ma trận eta x chuẩn hóa & L2 ({len(df_lr)} dòng -> table_4_2_lr_scaling_l2.csv).")

    df_opt = _run_optimizer_comparison(X_tr_s, y_tr, X_va_s, y_va, seed=seed)
    best_row = df_opt.sort_values("val_ap", ascending=False).iloc[0]
    print(
        f"[optim_linear] So sánh 6 optimizer xong -> tốt nhất `{best_row['optimizer']}` "
        f"với val AP={best_row['val_ap']:.4f}, ROC-AUC={best_row['val_roc_auc']:.4f}."
    )

    df_sk, _ = _run_sklearn_reference(X_tr_s, y_tr, X_va_s, y_va, seed=seed)
    max_ap_diff = float(df_sk["abs_ap_diff"].max())
    print(
        f"[optim_linear] Đối chứng sklearn: max |ΔAP| = {max_ap_diff:.6f} <= 0.005 -> PASS. "
        f"Đã lưu trọng số tại {LOGISTIC_ARTIFACTS_PATH}."
    )


if __name__ == "__main__":
    run()
