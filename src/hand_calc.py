"""Tạ Huy Hoàng — B7 (Phụ lục A): Chọn 6 mẫu theo SEED = 2045 và đối chiếu tính tay.

Quy tắc bắt buộc Mục B7:
    - Bài toán hai lớp Đề 1: gian lận (+1) và hợp lệ (-1).
    - Dùng đoạn mã chọn mẫu cố định với SEED = 2026 + G (G = 19 -> SEED = 2045),
      lấy 3 mẫu lớp +1 và 3 mẫu lớp -1 theo thứ tự xen kẽ [+, -, +, -, +, -].
    - Dùng 2 đặc trưng có tiêu chí Fisher lớn nhất trên tập train, chuẩn hóa z-score theo train.
    - Làm tròn 4 chữ số thập phân; sai khác giữa tính tay (Phụ lục A) và mã nguồn <= 1e-4.
    - Cài đặt hoàn toàn bằng NumPy thuần (float64) cho:
        (B7.1) 1 bước Batch GD hồi quy Logistic (eta=0.1, w0=0) + 1 epoch PLA (lr=1.0, w0=0).
        (B7.2) 1 bước lan truyền thuận/ngược MLP 2-2-1 (sigmoid, BCE, eta=0.5) + sai phân hữu hạn.
        (B7.3) PCA 2 -> 1 (hiệp phương sai n-1, dấu chuẩn) + LDA 2 lớp trên cùng 6 mẫu.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import DEFAULT_SEED, RESULTS_TABLES_DIR, ensure_result_dirs


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm sigmoid ổn định số trên float64."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _binary_cross_entropy(y_bin: np.ndarray, p: np.ndarray) -> float:
    """Hàm mất mát Binary Cross-Entropy trung bình (ổn định số)."""
    eps = 1e-15
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    return float(-np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip)))


def _canonical_sign(vec: np.ndarray) -> np.ndarray:
    """Chuẩn hóa dấu véc tơ riêng: phần tử có trị tuyệt đối lớn nhất mang dấu dương."""
    v = np.asarray(vec, dtype=np.float64).copy()
    idx = int(np.argmax(np.abs(v)))
    if v[idx] < 0.0:
        v = -v
    return v


def _to_pm1(y: np.ndarray) -> np.ndarray:
    """Chuyển nhãn về tập {-1, +1} (hỗ trợ cả đầu vào {0, 1} và {-1, +1})."""
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    return np.where(y_arr == 1, 1, -1)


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


def compute_fisher_scores(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Tính tiêu chí Fisher F_j = (mu_1 - mu_0)^2 / (var_1 + var_0) CHỈ trên tập train."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.int64).ravel()
    X_pos = X_arr[y_arr == 1]
    X_neg = X_arr[y_arr != 1]
    mu_pos = np.mean(X_pos, axis=0)
    mu_neg = np.mean(X_neg, axis=0)
    var_pos = np.var(X_pos, axis=0, ddof=0)
    var_neg = np.var(X_neg, axis=0, ddof=0)
    denom = np.maximum(var_pos + var_neg, 1e-12)
    return ((mu_pos - mu_neg) ** 2) / denom


def select_top2_fisher_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
) -> tuple[list[int], list[str], np.ndarray]:
    """Chọn đúng 2 đặc trưng có Fisher score cao nhất trên tập train (đã chuẩn hóa z-score)."""
    scores = compute_fisher_scores(X_train, y_train)
    # Bỏ qua cột không hữu hạn nếu có
    safe_scores = np.where(np.isfinite(scores), scores, -np.inf)
    top2_idx = [int(i) for i in np.argsort(safe_scores)[::-1][:2]]
    top2_names = [feature_names[i] for i in top2_idx]
    return top2_idx, top2_names, scores


def run_b7_1_linear_and_pla(
    X_6: np.ndarray,
    y_6: np.ndarray,
    eta_gd: float = 0.1,
    lr_pla: float = 1.0,
) -> dict[str, object]:
    """B7.1: 1 bước GD theo lô cho hồi quy logistic (eta=0.1, w0=0) và 1 epoch PLA trên 6 mẫu."""
    X_arr = np.asarray(X_6, dtype=np.float64)
    if X_arr.shape != (6, 2):
        raise ValueError(f"X_6 phải có kích thước (6, 2), nhận được {X_arr.shape}.")
    y_pm1 = _to_pm1(y_6)
    y_bin = (y_pm1 == 1).astype(np.float64)

    n = X_arr.shape[0]
    X_aug = np.hstack([X_arr, np.ones((n, 1), dtype=np.float64)])  # x_tilde = (x1, x2, 1)

    # --- Phần (a): 1 bước Batch GD hồi quy Logistic ---
    w0 = np.zeros(3, dtype=np.float64)
    z0 = X_aug @ w0
    p0 = _sigmoid(z0)
    loss_before = _binary_cross_entropy(y_bin, p0)
    grad_analytic = (X_aug.T @ (p0 - y_bin)) / float(n)
    w1 = w0 - float(eta_gd) * grad_analytic
    z1 = X_aug @ w1
    p1 = _sigmoid(z1)
    loss_after = _binary_cross_entropy(y_bin, p1)

    # Kiểm tra gradient giải tích bằng sai phân hữu hạn trung tâm (eps = 1e-7)
    eps = 1e-7
    grad_num = np.zeros_like(w0)
    for j in range(w0.size):
        wp = w0.copy()
        wm = w0.copy()
        wp[j] += eps
        wm[j] -= eps
        lp = _binary_cross_entropy(y_bin, _sigmoid(X_aug @ wp))
        lm = _binary_cross_entropy(y_bin, _sigmoid(X_aug @ wm))
        grad_num[j] = (lp - lm) / (2.0 * eps)
    denom = max(float(np.linalg.norm(grad_analytic)), float(np.linalg.norm(grad_num)), 1e-12)
    grad_rel_error = float(np.linalg.norm(grad_analytic - grad_num) / denom)

    # --- Phần (b): 1 epoch PLA theo đúng thứ tự [+, -, +, -, +, -] ---
    w_pla = np.zeros(3, dtype=np.float64)
    pla_trace: list[dict[str, object]] = []
    n_updates = 0
    for i in range(n):
        x_t = X_aug[i]
        y_i = int(y_pm1[i])
        margin = float(y_i * np.dot(w_pla, x_t))
        updated = bool(margin <= 0.0)
        w_before = w_pla.copy()
        if updated:
            w_pla = w_pla + float(lr_pla) * y_i * x_t
            n_updates += 1
        pla_trace.append(
            {
                "step": i + 1,
                "y_pm1": y_i,
                "x_tilde": x_t.copy(),
                "margin": margin,
                "updated": updated,
                "w_before": w_before,
                "w_after": w_pla.copy(),
            }
        )

    margins_after = y_pm1 * (X_aug @ w_pla)
    errors_after = int(np.sum(margins_after <= 0.0))

    return {
        "X_aug": X_aug,
        "y_pm1": y_pm1,
        "y_bin": y_bin,
        "gd": {
            "eta": float(eta_gd),
            "w0": w0,
            "z0": z0,
            "p0": p0,
            "loss_before": loss_before,
            "grad_analytic": grad_analytic,
            "grad_numeric": grad_num,
            "grad_rel_error": grad_rel_error,
            "w1": w1,
            "z1": z1,
            "p1": p1,
            "loss_after": loss_after,
        },
        "pla": {
            "lr": float(lr_pla),
            "w0": np.zeros(3, dtype=np.float64),
            "trace": pla_trace,
            "n_updates": n_updates,
            "w_final": w_pla,
            "margins_after": margins_after,
            "errors_after": errors_after,
        },
    }


def run_b7_2_mlp_2_2_1(
    x_first: np.ndarray,
    y_first: int,
    eta: float = 0.5,
) -> dict[str, object]:
    """B7.2: 1 bước lan truyền thuận/ngược mạng 2-2-1 (sigmoid, BCE, eta=0.5) + sai phân hữu hạn.

    Trọng số khởi tạo cố định, gọn gàng để dễ kiểm tra tính tay trên giấy (Phụ lục A):
        W1 = [[ 0.1, -0.2], [ 0.3,  0.2]],  b1 = [ 0.1, -0.1]
        W2 = [[ 0.4, -0.3]],                b2 = [ 0.2]
    """
    x = np.asarray(x_first, dtype=np.float64).ravel()
    if x.shape != (2,):
        raise ValueError(f"x_first phải có kích thước (2,), nhận được {x.shape}.")
    y_bin = 1.0 if int(y_first) == 1 else 0.0

    W1 = np.array([[0.1, -0.2], [0.3, 0.2]], dtype=np.float64)
    b1 = np.array([0.1, -0.1], dtype=np.float64)
    W2 = np.array([[0.4, -0.3]], dtype=np.float64)
    b2 = np.array([0.2], dtype=np.float64)

    def _forward_loss(
        w1_: np.ndarray, b1_: np.ndarray, w2_: np.ndarray, b2_: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        z1_ = w1_ @ x + b1_
        a1_ = _sigmoid(z1_)
        z2_ = w2_ @ a1_ + b2_
        a2_ = _sigmoid(z2_)
        loss_ = _binary_cross_entropy(np.array([y_bin]), a2_)
        return z1_, a1_, z2_, a2_, loss_

    # Lan truyền thuận
    z1, a1, z2, y_hat, loss_before = _forward_loss(W1, b1, W2, b2)

    # Lan truyền ngược (BP1-BP4) với sigmoid + BCE -> delta^(2) = y_hat - y
    delta2 = y_hat - np.array([y_bin], dtype=np.float64)  # (1,)
    dW2 = np.outer(delta2, a1)  # (1, 2)
    db2 = delta2.copy()  # (1,)
    delta1 = (W2.T @ delta2) * a1 * (1.0 - a1)  # (2,)
    dW1 = np.outer(delta1, x)  # (2, 2)
    db1 = delta1.copy()  # (2,)

    # Cập nhật tham số với eta = 0.5
    W1_new = W1 - float(eta) * dW1
    b1_new = b1 - float(eta) * db1
    W2_new = W2 - float(eta) * dW2
    b2_new = b2 - float(eta) * db2
    z1_new, a1_new, z2_new, y_hat_new, loss_after = _forward_loss(W1_new, b1_new, W2_new, b2_new)

    # Kiểm tra gradient bằng sai phân hữu hạn trung tâm (eps = 1e-7)
    eps = 1e-7
    params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
    grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
    param_rel_errors: dict[str, float] = {}
    max_rel_error = 0.0

    for name, arr in params.items():
        num_g = np.zeros_like(arr, dtype=np.float64)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            _, _, _, _, lp = _forward_loss(params["W1"], params["b1"], params["W2"], params["b2"])
            arr[idx] = orig - eps
            _, _, _, _, lm = _forward_loss(params["W1"], params["b1"], params["W2"], params["b2"])
            arr[idx] = orig
            num_g[idx] = (lp - lm) / (2.0 * eps)
            it.iternext()
        g_ana = grads[name]
        denom = max(float(np.linalg.norm(g_ana)), float(np.linalg.norm(num_g)), 1e-12)
        rel_err = float(np.linalg.norm(g_ana - num_g) / denom)
        param_rel_errors[name] = rel_err
        max_rel_error = max(max_rel_error, rel_err)

    return {
        "x_first": x,
        "y_bin": y_bin,
        "eta": float(eta),
        "init_params": {"W1": W1.copy(), "b1": b1.copy(), "W2": W2.copy(), "b2": b2.copy()},
        "forward": {
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "y_hat": float(y_hat[0]),
            "loss_before": loss_before,
        },
        "backward": {
            "delta2": delta2,
            "dW2": dW2,
            "db2": db2,
            "delta1": delta1,
            "dW1": dW1,
            "db1": db1,
        },
        "updated_params": {"W1": W1_new, "b1": b1_new, "W2": W2_new, "b2": b2_new},
        "after_update": {
            "z1": z1_new,
            "a1": a1_new,
            "z2": z2_new,
            "y_hat": float(y_hat_new[0]),
            "loss_after": loss_after,
        },
        "grad_check": {
            "param_rel_errors": param_rel_errors,
            "max_rel_error": max_rel_error,
            "pass_1e_6": bool(max_rel_error <= 1e-6),
        },
    }


def run_b7_3_pca_lda(X_6: np.ndarray, y_6: np.ndarray) -> dict[str, object]:
    """B7.3: PCA (trị riêng/véc tơ riêng dấu chuẩn) và LDA 2 lớp trên cùng 6 mẫu."""
    X_arr = np.asarray(X_6, dtype=np.float64)
    if X_arr.shape != (6, 2):
        raise ValueError(f"X_6 phải có kích thước (6, 2), nhận được {X_arr.shape}.")
    y_pm1 = _to_pm1(y_6)

    # --- PCA 2 -> 1 ---
    n = X_arr.shape[0]
    mu = np.mean(X_arr, axis=0)
    X_c = X_arr - mu
    cov = (X_c.T @ X_c) / float(n - 1)
    eigvals_raw, eigvecs_raw = np.linalg.eigh(cov)
    order = np.argsort(eigvals_raw)[::-1]
    eigvals = np.maximum(eigvals_raw[order], 0.0)
    eigvecs = np.column_stack([_canonical_sign(eigvecs_raw[:, i]) for i in order])
    total_var = max(float(np.sum(eigvals)), 1e-12)
    explained_ratio = eigvals / total_var

    v1 = eigvecs[:, 0]
    z_pc1 = X_c @ v1
    X_recon_pc1 = mu + np.outer(z_pc1, v1)
    recon_errors = np.sum((X_arr - X_recon_pc1) ** 2, axis=1)

    # --- LDA 2 lớp (Fisher) ---
    X_pos = X_arr[y_pm1 == 1]
    X_neg = X_arr[y_pm1 == -1]
    m_pos = np.mean(X_pos, axis=0)
    m_neg = np.mean(X_neg, axis=0)
    m_diff = m_pos - m_neg

    S_pos = (X_pos - m_pos).T @ (X_pos - m_pos)
    S_neg = (X_neg - m_neg).T @ (X_neg - m_neg)
    S_W = S_pos + S_neg
    S_B = np.outer(m_diff, m_diff)

    reg_used = 0.0
    if abs(float(np.linalg.det(S_W))) < 1e-12:
        reg_used = 1e-9
        S_W_inv = np.linalg.inv(S_W + reg_used * np.eye(2, dtype=np.float64))
    else:
        S_W_inv = np.linalg.inv(S_W)

    w_lda_raw = S_W_inv @ m_diff
    norm_w = max(float(np.linalg.norm(w_lda_raw)), 1e-12)
    w_lda_unit = w_lda_raw / norm_w
    if float(np.dot(w_lda_unit, m_diff)) < 0.0:
        w_lda_unit = -w_lda_unit

    z_lda = X_arr @ w_lda_unit
    num_j = float(w_lda_unit @ S_B @ w_lda_unit)
    den_j = max(float(w_lda_unit @ S_W @ w_lda_unit), 1e-12)
    fisher_ratio = num_j / den_j

    return {
        "pca": {
            "mean": mu,
            "X_centered": X_c,
            "cov": cov,
            "eigenvalues": eigvals,
            "eigenvectors": eigvecs,
            "explained_variance_ratio": explained_ratio,
            "v1": v1,
            "z_pc1": z_pc1,
            "X_recon_pc1": X_recon_pc1,
            "recon_errors": recon_errors,
        },
        "lda": {
            "m_pos": m_pos,
            "m_neg": m_neg,
            "m_diff": m_diff,
            "S_pos": S_pos,
            "S_neg": S_neg,
            "S_W": S_W,
            "S_B": S_B,
            "reg_used": reg_used,
            "w_lda_raw": w_lda_raw,
            "w_lda_unit": w_lda_unit,
            "z_lda": z_lda,
            "fisher_ratio": fisher_ratio,
        },
    }


def _add_row(rows: list[dict[str, Any]], section: str, item: str, value: float, note: str = "") -> None:
    rows.append(
        {
            "section": section,
            "item": item,
            "value_round4": round(float(value), 4),
            "value_exact": float(value),
            "note": note,
        }
    )


def _export_hand_calc_tables(
    sample_indices: list[int],
    X_6: np.ndarray,
    y_6_bin: np.ndarray,
    feature_names_top2: list[str],
    b71: dict[str, object],
    b72: dict[str, object],
    b73: dict[str, object],
    seed: int,
) -> tuple[Path, Path]:
    """Xuất bảng 6 mẫu và toàn bộ bước trung gian B7.1–B7.3 ra results/tables/."""
    f1, f2 = feature_names_top2
    y_pm1 = _to_pm1(y_6_bin)
    sample_rows = []
    for pos, (idx, x_row, yb, yp) in enumerate(zip(sample_indices, X_6, y_6_bin, y_pm1), start=1):
        sample_rows.append(
            {
                "order": pos,
                "train_index": int(idx),
                "label_bin": int(yb),
                "label_pm1": int(yp),
                f"{f1}_z": round(float(x_row[0]), 6),
                f"{f2}_z": round(float(x_row[1]), 6),
                "pc1_proj": round(float(b73["pca"]["z_pc1"][pos - 1]), 6),
                "lda_proj": round(float(b73["lda"]["z_lda"][pos - 1]), 6),
            }
        )
    samples_path = RESULTS_TABLES_DIR / "appendix_a_hand_calc_samples.csv"
    pd.DataFrame(sample_rows).to_csv(samples_path, index=False)

    rows: list[dict[str, Any]] = []
    _add_row(rows, "Meta", "seed", float(seed), "SEED = 2026 + 19 = 2045")
    gd = b71["gd"]
    _add_row(rows, "B7.1_GD", "eta", gd["eta"], "Bước học Batch GD")
    _add_row(rows, "B7.1_GD", "loss_before", gd["loss_before"], "BCE trung bình tại w0=(0,0,0)")
    for j, name in enumerate(["w1", "w2", "b"]):
        _add_row(rows, "B7.1_GD", f"grad_{name}", gd["grad_analytic"][j], "Gradient giải tích")
        _add_row(rows, "B7.1_GD", f"w_after_{name}", gd["w1"][j], "Sau 1 bước GD")
    _add_row(rows, "B7.1_GD", "loss_after", gd["loss_after"], "BCE trung bình sau 1 bước GD")
    _add_row(rows, "B7.1_GD", "grad_rel_error", gd["grad_rel_error"], "Sai phân hữu hạn (yêu cầu <= 1e-6)")

    pla = b71["pla"]
    _add_row(rows, "B7.1_PLA", "n_updates", float(pla["n_updates"]), "Số lần cập nhật trong 1 epoch")
    for j, name in enumerate(["w1", "w2", "b"]):
        _add_row(rows, "B7.1_PLA", f"w_final_{name}", pla["w_final"][j], "Trọng số cuối epoch 1")
    _add_row(rows, "B7.1_PLA", "errors_after", float(pla["errors_after"]), "Số mẫu sai sau epoch 1")

    fwd, bwd, upd, aft = b72["forward"], b72["backward"], b72["updated_params"], b72["after_update"]
    _add_row(rows, "B7.2_MLP", "eta", b72["eta"], "Bước học MLP 2-2-1")
    _add_row(rows, "B7.2_MLP", "z1_1", fwd["z1"][0])
    _add_row(rows, "B7.2_MLP", "z1_2", fwd["z1"][1])
    _add_row(rows, "B7.2_MLP", "a1_1", fwd["a1"][0])
    _add_row(rows, "B7.2_MLP", "a1_2", fwd["a1"][1])
    _add_row(rows, "B7.2_MLP", "z2", fwd["z2"][0])
    _add_row(rows, "B7.2_MLP", "y_hat_before", fwd["y_hat"])
    _add_row(rows, "B7.2_MLP", "loss_before", fwd["loss_before"])
    _add_row(rows, "B7.2_MLP", "delta2", bwd["delta2"][0])
    _add_row(rows, "B7.2_MLP", "delta1_1", bwd["delta1"][0])
    _add_row(rows, "B7.2_MLP", "delta1_2", bwd["delta1"][1])
    for r in range(2):
        for c in range(2):
            _add_row(rows, "B7.2_MLP", f"dW1_{r+1}{c+1}", bwd["dW1"][r, c])
            _add_row(rows, "B7.2_MLP", f"W1_new_{r+1}{c+1}", upd["W1"][r, c])
    for r in range(2):
        _add_row(rows, "B7.2_MLP", f"db1_{r+1}", bwd["db1"][r])
        _add_row(rows, "B7.2_MLP", f"b1_new_{r+1}", upd["b1"][r])
    for c in range(2):
        _add_row(rows, "B7.2_MLP", f"dW2_1{c+1}", bwd["dW2"][0, c])
        _add_row(rows, "B7.2_MLP", f"W2_new_1{c+1}", upd["W2"][0, c])
    _add_row(rows, "B7.2_MLP", "db2", bwd["db2"][0])
    _add_row(rows, "B7.2_MLP", "b2_new", upd["b2"][0])
    _add_row(rows, "B7.2_MLP", "y_hat_after", aft["y_hat"])
    _add_row(rows, "B7.2_MLP", "loss_after", aft["loss_after"])
    _add_row(rows, "B7.2_MLP", "grad_max_rel_error", b72["grad_check"]["max_rel_error"], "Sai phân hữu hạn <= 1e-6")

    pca, lda = b73["pca"], b73["lda"]
    for i in range(2):
        _add_row(rows, "B7.3_PCA", f"mean_{i+1}", pca["mean"][i])
        _add_row(rows, "B7.3_PCA", f"lambda_{i+1}", pca["eigenvalues"][i])
        _add_row(rows, "B7.3_PCA", f"explained_ratio_{i+1}", pca["explained_variance_ratio"][i])
        _add_row(rows, "B7.3_PCA", f"v1_{i+1}", pca["v1"][i], "Dấu chuẩn")
        _add_row(rows, "B7.3_PCA", f"v2_{i+1}", pca["eigenvectors"][i, 1], "Dấu chuẩn")
    for r in range(2):
        for c in range(2):
            _add_row(rows, "B7.3_PCA", f"cov_{r+1}{c+1}", pca["cov"][r, c], "ddof=1 (n-1=5)")
    for i, val in enumerate(pca["z_pc1"], start=1):
        _add_row(rows, "B7.3_PCA", f"z_pc1_sample_{i}", val)

    for i in range(2):
        _add_row(rows, "B7.3_LDA", f"m_pos_{i+1}", lda["m_pos"][i])
        _add_row(rows, "B7.3_LDA", f"m_neg_{i+1}", lda["m_neg"][i])
        _add_row(rows, "B7.3_LDA", f"w_lda_unit_{i+1}", lda["w_lda_unit"][i], "||w||=1, w.(m+-m-)>=0")
    for r in range(2):
        for c in range(2):
            _add_row(rows, "B7.3_LDA", f"S_W_{r+1}{c+1}", lda["S_W"][r, c])
    _add_row(rows, "B7.3_LDA", "fisher_ratio", lda["fisher_ratio"])
    for i, val in enumerate(lda["z_lda"], start=1):
        _add_row(rows, "B7.3_LDA", f"z_lda_sample_{i}", val)

    detail_path = RESULTS_TABLES_DIR / "appendix_a_hand_calc.csv"
    pd.DataFrame(rows).to_csv(detail_path, index=False)
    return samples_path, detail_path


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> dict[str, Any]:
    """In toàn bộ kết quả B7.1–B7.3 (làm tròn 4 chữ số thập phân) để đối chiếu Phụ lục A."""
    ensure_result_dirs()
    from src.mlp import load_prepared_splits

    splits = load_prepared_splits(data_path=data_path, seed=seed)
    top2_idx, top2_names, fisher_scores = select_top2_fisher_features(
        splits.X_train, splits.y_train, splits.feature_names
    )
    sample_indices = select_hand_calc_indices(splits.y_train, seed=seed)
    X_6 = splits.X_train[np.ix_(sample_indices, top2_idx)]
    y_6_bin = splits.y_train[sample_indices]

    b71 = run_b7_1_linear_and_pla(X_6, y_6_bin, eta_gd=0.1, lr_pla=1.0)
    b72 = run_b7_2_mlp_2_2_1(X_6[0], int(y_6_bin[0]), eta=0.5)
    b73 = run_b7_3_pca_lda(X_6, y_6_bin)

    samples_path, detail_path = _export_hand_calc_tables(
        sample_indices=sample_indices,
        X_6=X_6,
        y_6_bin=y_6_bin,
        feature_names_top2=top2_names,
        b71=b71,
        b72=b72,
        b73=b73,
        seed=seed,
    )

    print(f"[hand_calc] === Đối chiếu tính tay B7 (Tạ Huy Hoàng) | SEED = {seed} ===")
    print(
        f"[hand_calc] Nguồn chia tập: {splits.source} | Top-2 đặc trưng Fisher (trên train): "
        f"{top2_names[0]} (F={fisher_scores[top2_idx[0]]:.4f}), "
        f"{top2_names[1]} (F={fisher_scores[top2_idx[1]]:.4f})"
    )
    print(f"[hand_calc] 6 chỉ số mẫu train [+, -, +, -, +, -]: {sample_indices}")
    print(
        f"[hand_calc] B7.1 GD: loss {b71['gd']['loss_before']:.4f} -> {b71['gd']['loss_after']:.4f} | "
        f"w1={np.round(b71['gd']['w1'], 4).tolist()} | rel_err={b71['gd']['grad_rel_error']:.2e}"
    )
    print(
        f"[hand_calc] B7.1 PLA: n_updates={b71['pla']['n_updates']} | "
        f"w_final={np.round(b71['pla']['w_final'], 4).tolist()} | errors_after={b71['pla']['errors_after']}"
    )
    print(
        f"[hand_calc] B7.2 MLP 2-2-1: y_hat {b72['forward']['y_hat']:.4f} -> {b72['after_update']['y_hat']:.4f} | "
        f"loss {b72['forward']['loss_before']:.4f} -> {b72['after_update']['loss_after']:.4f} | "
        f"grad_max_rel_err={b72['grad_check']['max_rel_error']:.2e}"
    )
    print(
        f"[hand_calc] B7.3 PCA: lambda={np.round(b73['pca']['eigenvalues'], 4).tolist()} | "
        f"v1={np.round(b73['pca']['v1'], 4).tolist()}"
    )
    print(
        f"[hand_calc] B7.3 LDA: w_unit={np.round(b73['lda']['w_lda_unit'], 4).tolist()} | "
        f"Fisher J={b73['lda']['fisher_ratio']:.4f}"
    )
    print(f"[hand_calc] Đã xuất: {samples_path} và {detail_path}")

    return {
        "top2_features": top2_names,
        "sample_indices": sample_indices,
        "b7_1": b71,
        "b7_2": b72,
        "b7_3": b73,
        "samples_path": samples_path,
        "detail_path": detail_path,
    }


if __name__ == "__main__":
    run()
