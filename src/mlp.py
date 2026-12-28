"""TV3 (Nguyễn Ngọc Bình) — B5 & R3: Mạng Neural Nhiều Lớp (MLP), Mất cân bằng & Hiệu chỉnh xác suất bằng NumPy.

Yêu cầu B5, R3 & Đề 1 (tasks/TASK_3_NguyenNgocBinh.md):
    - Tự cài đặt bằng NumPy thuần (KHÔNG dùng autograd hay PyTorch/TensorFlow/Keras):
      lan truyền thuận dạng lô ma trận (`forward`), lan truyền ngược theo `delta^(l)` (BP1–BP4),
      mini-batch phân tầng bảo đảm mọi lô đều chứa đủ 2 lớp (`Class = 0` và `Class = 1`).
    - Tầng ra `sigmoid` + `BCE` có trọng số lớp + chính quy hóa `L2` (không phạt `bias`);
      hỗ trợ đầy đủ 3 hàm kích hoạt ẩn (`relu`, `tanh`, `sigmoid`).
    - Kiểm tra gradient bằng sai phân hữu hạn trung tâm trên `float64` cho toàn bộ `W^(l)`, `b^(l)`
      trên >= 2 kiến trúc (gồm >= 1 kiến trúc >= 2 tầng ẩn), sai số tương đối <= 1e-6.
    - Thực nghiệm >= 3 cấu hình độ rộng/sâu, khởi tạo 0/hằng số (phá vỡ đối xứng) vs Xavier/He,
      >= 2 hàm kích hoạt, L2 và dừng sớm (early stopping) theo AP trên tập `val`.
    - Đối chứng với `sklearn.neural_network.MLPClassifier` (cùng kiến trúc & siêu tham số).
    - R3 (chỉ biến đổi trên `train`, giữ nguyên phân phối gốc của `val` & `test`):
      so sánh trọng số lớp BCE vs Undersampling (tỉ lệ `beta`) vs SMOTE;
      hiệu chỉnh xác suất Dal Pozzolo [4]: p = beta*p_s / (beta*p_s - p_s + 1)
      (kèm đối chứng Platt Scaling / Isotonic Regression khớp trên `val`);
      vẽ Reliability Diagram và tính điểm Brier trước vs sau hiệu chỉnh.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import IsotonicRegression, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from src import (
    DATA_DIR,
    DEFAULT_SEED,
    PROJECT_ROOT,
    RESULTS_FIGURES_DIR,
    RESULTS_TABLES_DIR,
    ensure_result_dirs,
)
from src.evaluate import calibrate_undersampling_prob

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
COST_LEVELS = (2.0, 5.0, 10.0)


# =============================================================================
# 1. Tiện ích toán học ổn định số & Đánh giá (NumPy thuần)
# =============================================================================


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm sigmoid ổn định số trên float64 (chống tràn exp)."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def _softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + exp(x)) ổn định số."""
    x_arr = np.asarray(x, dtype=np.float64)
    return np.maximum(x_arr, 0.0) + np.log1p(np.exp(-np.abs(x_arr)))


def _activate(z: np.ndarray, name: str) -> np.ndarray:
    """Áp dụng hàm kích hoạt ẩn (relu, tanh, sigmoid)."""
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "tanh":
        return np.tanh(z)
    if name == "sigmoid":
        return _sigmoid(z)
    raise ValueError(f"Hàm kích hoạt không được hỗ trợ: {name!r}")


def _activate_grad(z: np.ndarray, a: np.ndarray, name: str) -> np.ndarray:
    """Đạo hàm g'(z) của hàm kích hoạt ẩn."""
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "tanh":
        return 1.0 - a * a
    if name == "sigmoid":
        return a * (1.0 - a)
    raise ValueError(f"Hàm kích hoạt không được hỗ trợ: {name!r}")


def compute_r2_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    alert_cost: float,
) -> float:
    """Tính hàm chi phí R2 với ngưỡng toàn cục: sum(Amount_FN) + c * N_alert."""
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    probs = np.asarray(y_prob, dtype=np.float64).ravel()
    amt = np.asarray(amounts, dtype=np.float64).ravel()
    pred = probs >= threshold
    fn_mask = (y_bin == 1) & (~pred)
    n_alert = int(np.sum(pred))
    return float(np.sum(amt[fn_mask]) + alert_cost * n_alert)


def compute_bayes_r2_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    alert_cost: float,
) -> float:
    """Tính chi phí R2 theo quy tắc quyết định Bayes tối ưu phụ thuộc Amount: cảnh báo khi p_i * Amount_i > c.

    Với hàm chi phí R2 = sum(Amount_FN) + c * N_alert, chi phí kỳ vọng khi không cảnh báo là
    p_i * Amount_i và khi cảnh báo là c -> hành động tối ưu Bayes là cảnh báo khi p_i * Amount_i > c.
    Quy tắc này phụ thuộc trực tiếp vào độ chính xác của xác suất hậu nghiệm p_i (nên thể hiện
    rõ rệt tác dụng của hiệu chỉnh Dal Pozzolo [4] so với xác suất chưa hiệu chỉnh).
    """
    y_bin = np.asarray(y_true, dtype=np.int64).ravel()
    probs = np.asarray(y_prob, dtype=np.float64).ravel()
    amt = np.asarray(amounts, dtype=np.float64).ravel()
    pred = (probs * amt) > alert_cost
    fn_mask = (y_bin == 1) & (~pred)
    n_alert = int(np.sum(pred))
    return float(np.sum(amt[fn_mask]) + alert_cost * n_alert)


def find_optimal_r2_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    amounts_val: np.ndarray,
    alert_cost: float,
) -> tuple[float, float]:
    """Tìm ngưỡng tau* tối thiểu hóa chi phí R2 CHỈ trên tập val."""
    probs = np.asarray(p_val, dtype=np.float64).ravel()
    quantiles = np.linspace(0.0, 1.0, 401)
    cand = np.unique(
        np.concatenate(
            [
                np.quantile(probs, quantiles),
                np.geomspace(1e-5, 1.0, 120),
                np.array([0.5]),
            ]
        )
    )
    best_tau = 0.5
    best_cost = float("inf")
    for tau in cand:
        c_val = compute_r2_cost(y_val, probs, amounts_val, float(tau), alert_cost)
        if c_val < best_cost:
            best_cost = c_val
            best_tau = float(tau)
    return best_tau, best_cost


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Tính sai số hiệu chỉnh kỳ vọng (ECE) theo n_bins chia đều trên [0, 1]."""
    y_bin = np.asarray(y_true, dtype=np.float64).ravel()
    probs = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_bin)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= edges[i]) & (probs <= edges[i + 1])
        else:
            mask = (probs >= edges[i]) & (probs < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_bin[mask])) - float(np.mean(probs[mask])))
    return float(ece)


# =============================================================================
# 2. Lõi MLP thuần NumPy (B5.1 — BP1 đến BP4 & Mini-batch phân tầng)
# =============================================================================


class NumpyMLP:
    """Mạng neural nhiều lớp tự cài đặt bằng NumPy thuần cho phân lớp nhị phân (Đề 1)."""

    def __init__(
        self,
        layer_sizes: list[int],
        activation: str = "relu",
        init_method: str = "he",
        l2_reg: float = 1e-4,
        pos_weight: float = 1.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if len(layer_sizes) < 2 or layer_sizes[-1] != 1:
            raise ValueError("layer_sizes phải có ít nhất 2 tầng và tầng ra có kích thước 1.")
        if activation not in ("relu", "tanh", "sigmoid"):
            raise ValueError("activation phải thuộc {'relu', 'tanh', 'sigmoid'}.")
        if init_method not in ("he", "xavier", "zero", "constant"):
            raise ValueError("init_method phải thuộc {'he', 'xavier', 'zero', 'constant'}.")

        self.layer_sizes = list(layer_sizes)
        self.num_layers = len(self.layer_sizes) - 1
        self.activation = activation
        self.init_method = init_method
        self.l2_reg = float(l2_reg)
        self.pos_weight = float(pos_weight)
        self.seed = int(seed)
        self.params: dict[str, np.ndarray] = {}
        self.history_: dict[str, list[float]] = {}
        self.best_epoch_: int = 0
        self.best_val_ap_: float = -1.0
        self._init_params()

    def _init_params(self) -> None:
        """Khởi tạo trọng số W^(l), b^(l) trên float64 theo He / Xavier / 0 / hằng số."""
        rng = np.random.default_rng(self.seed)
        self.params = {}
        for l in range(1, self.num_layers + 1):
            fan_in = self.layer_sizes[l - 1]
            fan_out = self.layer_sizes[l]
            if self.init_method == "zero":
                W = np.zeros((fan_in, fan_out), dtype=np.float64)
                b = np.zeros((1, fan_out), dtype=np.float64)
            elif self.init_method == "constant":
                W = np.full((fan_in, fan_out), 0.1, dtype=np.float64)
                b = np.full((1, fan_out), 0.1, dtype=np.float64)
            elif self.init_method == "xavier":
                scale = np.sqrt(2.0 / (fan_in + fan_out))
                W = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)
                b = np.zeros((1, fan_out), dtype=np.float64)
            else:  # "he"
                scale = np.sqrt(2.0 / fan_in) if l < self.num_layers else np.sqrt(1.0 / fan_in)
                W = rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)
                b = np.zeros((1, fan_out), dtype=np.float64)
            self.params[f"W{l}"] = W
            self.params[f"b{l}"] = b

    def copy_params(self) -> dict[str, np.ndarray]:
        """Sao chép sâu toàn bộ tham số trọng số để lưu nghiệm tốt nhất (early stopping)."""
        return {k: v.copy() for k, v in self.params.items()}

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Lan truyền thuận dạng lô ma trận và lưu cache phục vụ lan truyền ngược BP1–BP4."""
        A = np.asarray(X, dtype=np.float64)
        cache: dict[str, np.ndarray] = {"A0": A}
        for l in range(1, self.num_layers):
            Z = A @ self.params[f"W{l}"] + self.params[f"b{l}"]
            A = _activate(Z, self.activation)
            cache[f"Z{l}"] = Z
            cache[f"A{l}"] = A
        ZL = A @ self.params[f"W{self.num_layers}"] + self.params[f"b{self.num_layers}"]
        AL = _sigmoid(ZL)
        cache[f"Z{self.num_layers}"] = ZL
        cache[f"A{self.num_layers}"] = AL
        return AL, cache

    def compute_loss(self, y: np.ndarray, cache: dict[str, np.ndarray]) -> float:
        """Tính hàm mất mát BCE có trọng số lớp + L2 (không chính quy hóa bias)."""
        y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        ZL = cache[f"Z{self.num_layers}"]
        # ell_i = w_pos * y_i * softplus(-z_i) + (1 - y_i) * softplus(z_i)
        bce_vec = self.pos_weight * y_col * _softplus(-ZL) + (1.0 - y_col) * _softplus(ZL)
        data_loss = float(np.mean(bce_vec))
        l2_loss = 0.0
        if self.l2_reg > 0.0:
            l2_loss = 0.5 * self.l2_reg * sum(
                float(np.sum(self.params[f"W{l}"] ** 2)) for l in range(1, self.num_layers + 1)
            )
        return float(data_loss + l2_loss)

    def backward(
        self,
        y: np.ndarray,
        cache: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Lan truyền ngược sai số (BP1–BP4) tính gradient theo từng ma trận W^(l), b^(l)."""
        y_col = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        m = y_col.shape[0]
        grads: dict[str, np.ndarray] = {}

        # BP1: Sai số tầng ra đối với weighted BCE + sigmoid:
        # d(ell_i)/dz_i = a_i * (1 - y_i + pos_weight * y_i) - pos_weight * y_i
        AL = cache[f"A{self.num_layers}"]
        sample_weight = 1.0 - y_col + self.pos_weight * y_col
        delta = (AL * sample_weight - self.pos_weight * y_col) / float(m)

        for l in range(self.num_layers, 0, -1):
            A_prev = cache[f"A{l - 1}"]
            # BP4: Gradient theo ma trận trọng số W^(l) kèm L2
            dW = A_prev.T @ delta + self.l2_reg * self.params[f"W{l}"]
            # BP3: Gradient theo vector độ lệch b^(l) (KHÔNG phạt L2)
            db = np.sum(delta, axis=0, keepdims=True)
            grads[f"W{l}"] = dW
            grads[f"b{l}"] = db

            if l > 1:
                # BP2: Lan truyền ngược sai số delta^(l-1)
                Z_prev = cache[f"Z{l - 1}"]
                delta = (delta @ self.params[f"W{l}"].T) * _activate_grad(
                    Z_prev, A_prev, self.activation
                )
        return grads

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """Dự báo xác suất hậu nghiệm theo lô để tiết kiệm bộ nhớ."""
        X_arr = np.asarray(X, dtype=np.float64)
        n = X_arr.shape[0]
        out = np.empty(n, dtype=np.float64)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            probs, _ = self.forward(X_arr[start:end])
            out[start:end] = probs.ravel()
        return out

    @staticmethod
    def iter_stratified_minibatches(
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        rng: np.random.Generator,
        min_pos_per_batch: int = 2,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Tạo danh sách mini-batch phân tầng bảo đảm MỌI lô đều chứa cả 2 lớp (0 và 1).

        Lớp đa số (0) được duyệt đầy đủ không lặp trong mỗi epoch; lớp thiểu số (1) được
        lấy mẫu tuần hoàn theo thứ tự xáo trộn sao cho mọi lô đều có ít nhất `min_pos_per_batch`
        mẫu dương và giữ gần tỉ lệ gốc của dữ liệu huấn luyện.
        """
        y_flat = np.asarray(y, dtype=np.int64).ravel()
        pos_idx = np.flatnonzero(y_flat == 1)
        neg_idx = np.flatnonzero(y_flat == 0)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            raise ValueError("Tập huấn luyện phải chứa đủ cả hai lớp 0 và 1.")

        n_total = len(y_flat)
        pos_rate = len(pos_idx) / n_total
        n_pos = max(min_pos_per_batch, int(round(batch_size * pos_rate)))
        n_pos = min(n_pos, batch_size - 1, len(pos_idx))
        n_neg = max(1, batch_size - n_pos)

        neg_perm = rng.permutation(neg_idx)
        n_batches = max(1, int(np.ceil(len(neg_perm) / n_neg)))

        # Lặp lại hoán vị lớp dương để luôn đủ mẫu dương cho mọi lô
        pos_chunks: list[np.ndarray] = []
        needed_pos = n_batches * n_pos
        while sum(len(c) for c in pos_chunks) < needed_pos:
            pos_chunks.append(rng.permutation(pos_idx))
        pos_stream = np.concatenate(pos_chunks)[:needed_pos]

        batches: list[tuple[np.ndarray, np.ndarray]] = []
        for b_idx in range(n_batches):
            neg_slice = neg_perm[b_idx * n_neg : (b_idx + 1) * n_neg]
            if len(neg_slice) == 0:
                continue
            pos_slice = pos_stream[b_idx * n_pos : (b_idx + 1) * n_pos]
            idx = np.concatenate([neg_slice, pos_slice])
            rng.shuffle(idx)
            batches.append((X[idx], y_flat[idx]))
        return batches

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 40,
        batch_size: int = 1024,
        lr: float = 1e-3,
        optimizer: str = "adam",
        momentum: float = 0.9,
        patience: int = 8,
        min_pos_per_batch: int = 2,
        verbose: bool = False,
    ) -> "NumpyMLP":
        """Huấn luyện MLP bằng mini-batch phân tầng (Adam hoặc SGD+Momentum) và early stopping."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).ravel()
        rng = np.random.default_rng(self.seed)

        # Bộ đệm tối ưu hóa tự cài đặt thuần NumPy
        m_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_state = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step = 0

        self.history_ = {"train_loss": [], "val_loss": [], "val_ap": [], "val_roc_auc": []}
        best_val_ap = -1.0
        best_params = self.copy_params()
        best_epoch = 0
        no_improve = 0

        for epoch in range(1, epochs + 1):
            batches = self.iter_stratified_minibatches(
                X_tr,
                y_tr,
                batch_size=batch_size,
                rng=rng,
                min_pos_per_batch=min_pos_per_batch,
            )
            epoch_losses: list[float] = []
            for X_b, y_b in batches:
                # Khẳng định bảo đảm mini-batch phân tầng luôn có đủ 2 lớp
                assert np.any(y_b == 1) and np.any(y_b == 0), "Mini-batch thiếu 1 trong 2 lớp!"
                _, cache = self.forward(X_b)
                loss = self.compute_loss(y_b, cache)
                grads = self.backward(y_b, cache)
                epoch_losses.append(loss)

                step += 1
                if optimizer == "adam":
                    bc1 = 1.0 - beta1**step
                    bc2 = 1.0 - beta2**step
                    for k in self.params:
                        g = grads[k]
                        m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                        v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                        m_hat = m_state[k] / bc1
                        v_hat = v_state[k] / bc2
                        self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps_adam)
                elif optimizer == "momentum":
                    for k in self.params:
                        m_state[k] = momentum * m_state[k] + grads[k]
                        self.params[k] -= lr * m_state[k]
                else:
                    raise ValueError(f"Optimizer không hỗ trợ: {optimizer!r}")

            mean_tr_loss = float(np.mean(epoch_losses))
            self.history_["train_loss"].append(mean_tr_loss)

            if X_val is not None and y_val is not None:
                p_val = self.predict_proba(X_val)
                val_ap = float(average_precision_score(y_val, p_val))
                val_auc = float(roc_auc_score(y_val, p_val))
                # Tính loss tập val theo logit ổn định số
                _, val_cache = self.forward(X_val)
                val_loss = self.compute_loss(y_val, val_cache)
                self.history_["val_loss"].append(val_loss)
                self.history_["val_ap"].append(val_ap)
                self.history_["val_roc_auc"].append(val_auc)

                if val_ap > best_val_ap + 1e-6:
                    best_val_ap = val_ap
                    best_params = self.copy_params()
                    best_epoch = epoch
                    no_improve = 0
                else:
                    no_improve += 1

                if verbose and (epoch == 1 or epoch % 5 == 0 or no_improve == 0):
                    print(
                        f"  [Epoch {epoch:02d}/{epochs}] train_loss={mean_tr_loss:.5f} | "
                        f"val_loss={val_loss:.5f} | val_AP={val_ap:.4f} | val_AUC={val_auc:.4f}"
                    )

                if patience > 0 and no_improve >= patience:
                    break

        if X_val is not None and y_val is not None:
            self.params = best_params
            self.best_epoch_ = best_epoch
            self.best_val_ap_ = best_val_ap
        else:
            self.best_epoch_ = epochs
        return self


def check_mlp_gradient(
    model: NumpyMLP,
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Kiểm tra sai số tương đối của gradient bằng sai phân hữu hạn trung tâm (yêu cầu <= 1e-6).

    Tính toán hoàn toàn trên `float64` cho toàn bộ ma trận `W^(l)` và vector `b^(l)`.
    """
    X_s = np.asarray(X_sample, dtype=np.float64)
    y_s = np.asarray(y_sample, dtype=np.float64).ravel()

    _, cache = model.forward(X_s)
    analytic_grads = model.backward(y_s, cache)

    errors: dict[str, float] = {}
    max_err = 0.0

    for name, param in model.params.items():
        num_grad = np.zeros_like(param, dtype=np.float64)
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(param[idx])

            param[idx] = orig + eps
            _, c_plus = model.forward(X_s)
            loss_plus = model.compute_loss(y_s, c_plus)

            param[idx] = orig - eps
            _, c_minus = model.forward(X_s)
            loss_minus = model.compute_loss(y_s, c_minus)

            param[idx] = orig
            num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
            it.iternext()

        g_ana = analytic_grads[name]
        diff_norm = float(np.linalg.norm(g_ana - num_grad))
        denom = max(float(np.linalg.norm(g_ana)), float(np.linalg.norm(num_grad)), 1e-12)
        rel_err = diff_norm / denom
        errors[name] = rel_err
        max_err = max(max_err, rel_err)

    errors["max_rel_error"] = max_err
    return errors


# =============================================================================
# 3. Nạp & chia dữ liệu an toàn chống rò rỉ (tương thích src/data_prep.py)
# =============================================================================


@dataclass
class PreparedSplits:
    """Cấu trúc dữ liệu train/val/test đã chuẩn hóa đúng quy tắc chống rò rỉ B1."""

    X_train: np.ndarray
    y_train: np.ndarray
    amount_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    amount_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    amount_test: np.ndarray
    feature_names: list[str]
    source: str


def load_prepared_splits(
    data_path: Path | None = None,
    seed: int = DEFAULT_SEED,
) -> PreparedSplits:
    """Nạp dữ liệu từ `src/data_prep.py` (nếu TV1 đã cài) hoặc tự chia 60/20/20 theo Time.

    Đảm bảo:
        - Loại bản ghi trùng lặp hoàn toàn (0 dòng trùng cắt ngang giữa 2 tập).
        - Sắp xếp tăng dần theo `Time` (không xáo trộn), chia 60% train / 20% val / 20% test.
        - Chuẩn hóa Z-score CHỈ `fit` trên tập `train`, sau đó `transform` cho `val` và `test`.
    """
    _ = seed
    csv_path = Path(data_path) if data_path is not None else (DATA_DIR / "creditcard.csv")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu `{csv_path}`. Hãy chạy `python data/download_data.py` trước."
        )

    source = "mlp_temporal_fallback"
    train_df: pd.DataFrame | None = None
    val_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None

    try:
        from src import data_prep

        df_clean = data_prep.load_and_clean(csv_path)
        train_df, val_df, test_df = data_prep.split_temporal_60_20_20(df_clean)
        source = "src.data_prep"
    except NotImplementedError:
        df_raw = pd.read_csv(csv_path)
        if "Time" in df_raw.columns:
            df_clean = (
                df_raw.drop_duplicates(keep="first")
                .sort_values("Time", kind="mergesort")
                .reset_index(drop=True)
            )
        else:
            # OpenML data_id=1597 đã giữ nguyên thứ tự thời gian gốc nhưng bỏ cột Time
            df_clean = df_raw.drop_duplicates(keep="first").reset_index(drop=True)
        n = len(df_clean)
        i_tr = int(0.60 * n)
        i_va = int(0.80 * n)
        train_df = df_clean.iloc[:i_tr].reset_index(drop=True)
        val_df = df_clean.iloc[i_tr:i_va].reset_index(drop=True)
        test_df = df_clean.iloc[i_va:].reset_index(drop=True)

    assert train_df is not None and val_df is not None and test_df is not None
    # Khẳng định thứ tự thời gian không rò rỉ (nếu bộ dữ liệu có cột Time)
    if "Time" in train_df.columns:
        assert float(train_df["Time"].max()) <= float(val_df["Time"].min())
        assert float(val_df["Time"].max()) <= float(test_df["Time"].min())

    feature_names = [c for c in train_df.columns if c != "Class"]
    amount_train = train_df["Amount"].to_numpy(dtype=np.float64)
    amount_val = val_df["Amount"].to_numpy(dtype=np.float64)
    amount_test = test_df["Amount"].to_numpy(dtype=np.float64)

    X_tr_raw = train_df[feature_names].to_numpy(dtype=np.float64)
    X_va_raw = val_df[feature_names].to_numpy(dtype=np.float64)
    X_te_raw = test_df[feature_names].to_numpy(dtype=np.float64)

    # Chuẩn hóa Z-score CHỈ fit trên tập train
    mu = np.mean(X_tr_raw, axis=0, keepdims=True)
    sigma = np.std(X_tr_raw, axis=0, keepdims=True)
    sigma = np.where(sigma < 1e-12, 1.0, sigma)

    X_train = (X_tr_raw - mu) / sigma
    X_val = (X_va_raw - mu) / sigma
    X_test = (X_te_raw - mu) / sigma

    y_train = train_df["Class"].to_numpy(dtype=np.int64)
    y_val = val_df["Class"].to_numpy(dtype=np.int64)
    y_test = test_df["Class"].to_numpy(dtype=np.int64)

    return PreparedSplits(
        X_train=X_train,
        y_train=y_train,
        amount_train=amount_train,
        X_val=X_val,
        y_val=y_val,
        amount_val=amount_val,
        X_test=X_test,
        y_test=y_test,
        amount_test=amount_test,
        feature_names=feature_names,
        source=source,
    )


# =============================================================================
# 4. Các cụm thực nghiệm B5 & R3 theo Task 3
# =============================================================================


def run_b5_2_gradient_checks(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """B5.2: Kiểm tra gradient bằng sai phân hữu hạn trên >= 2 kiến trúc (có >= 2 tầng ẩn)."""
    rng = np.random.default_rng(seed)
    X_s = rng.normal(0.0, 1.0, size=(12, 6)).astype(np.float64)
    y_s = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0], dtype=np.int64)

    configs = [
        ("1_hidden_sigmoid [6-5-1]", [6, 5, 1], "sigmoid", "xavier", 1e-3, 1.0),
        ("2_hidden_tanh [6-8-4-1]", [6, 8, 4, 1], "tanh", "xavier", 1e-3, 5.0),
        ("2_hidden_relu [6-8-4-1]", [6, 8, 4, 1], "relu", "he", 1e-3, 5.0),
        ("3_hidden_tanh [6-6-5-3-1]", [6, 6, 5, 3, 1], "tanh", "xavier", 5e-4, 10.0),
    ]

    rows: list[dict[str, Any]] = []
    for label, sizes, act, init_m, l2, pw in configs:
        # Đảm bảo với ReLU không có tiền kích hoạt z nằm sát điểm gãy 0 trong bán kính eps
        model_seed = seed
        if act == "relu":
            for offset in range(20):
                cand = NumpyMLP(sizes, activation=act, init_method=init_m, l2_reg=l2, pos_weight=pw, seed=seed + offset)
                _, cache = cand.forward(X_s)
                min_abs_z = min(float(np.min(np.abs(cache[f"Z{l}"]))) for l in range(1, cand.num_layers))
                if min_abs_z > 1e-3:
                    model_seed = seed + offset
                    break

        model = NumpyMLP(sizes, activation=act, init_method=init_m, l2_reg=l2, pos_weight=pw, seed=model_seed)
        errs = check_mlp_gradient(model, X_s, y_s, eps=1e-6)
        max_err = errs["max_rel_error"]
        assert max_err <= 1e-6, f"Kiểm tra gradient thất bại ở {label}: max_rel_error={max_err:.3e}"

        param_summary = "; ".join(f"{k}={v:.2e}" for k, v in errs.items() if k != "max_rel_error")
        rows.append(
            {
                "config": label,
                "layer_sizes": str(sizes),
                "hidden_layers": len(sizes) - 2,
                "activation": act,
                "l2_reg": l2,
                "pos_weight": pw,
                "max_rel_error": max_err,
                "pass_1e_6": max_err <= 1e-6,
                "param_rel_errors": param_summary,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_TABLES_DIR / "table_5_1_mlp_grad_check.csv", index=False)
    return df


def run_b5_3_and_b5_4_experiments(
    splits: PreparedSplits,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, NumpyMLP], NumpyMLP]:
    """B5.3 & B5.4: Khảo sát kiến trúc, khởi tạo, hàm kích hoạt, L2/early stopping và đối chứng sklearn."""
    d_in = splits.X_train.shape[1]

    # (A) Bảng khảo sát kiến trúc, khởi tạo, hàm kích hoạt & chính quy hóa L2
    # Tuple: (name, layer_sizes, activation, init_method, l2_reg, lr, optimizer)
    specs = [
        # Khởi tạo 0 & hằng số (chứng minh tắc nghẽn đối xứng: hạng hiệu dụng W1 <= 1)
        ("init_zero_relu_[32-16]", [d_in, 32, 16, 1], "relu", "zero", 1e-4, 1e-3, "adam"),
        ("init_const_momentum_tanh_[32-16]", [d_in, 32, 16, 1], "tanh", "constant", 1e-4, 0.05, "momentum"),
        # So sánh 3 hàm kích hoạt cùng kiến trúc [64, 32]
        ("arch_2h_relu_he_[64-32]", [d_in, 64, 32, 1], "relu", "he", 1e-4, 1e-3, "adam"),
        ("arch_2h_tanh_xavier_[64-32]", [d_in, 64, 32, 1], "tanh", "xavier", 1e-4, 1e-3, "adam"),
        ("arch_2h_sigmoid_xavier_[64-32]", [d_in, 64, 32, 1], "sigmoid", "xavier", 1e-4, 2e-3, "adam"),
        # So sánh >= 3 cấu hình độ rộng / độ sâu & L2
        ("arch_1h_narrow_relu_[32]", [d_in, 32, 1], "relu", "he", 1e-4, 1e-3, "adam"),
        ("arch_2h_wide_relu_[128-64]", [d_in, 128, 64, 1], "relu", "he", 5e-4, 1e-3, "adam"),
        ("arch_3h_deep_relu_[64-32-16]", [d_in, 64, 32, 16, 1], "relu", "he", 1e-4, 1e-3, "adam"),
        ("arch_2h_relu_noL2_[64-32]", [d_in, 64, 32, 1], "relu", "he", 0.0, 1e-3, "adam"),
    ]

    ablation_rows: list[dict[str, Any]] = []
    trained_models: dict[str, NumpyMLP] = {}

    for name, sizes, act, init_m, l2, lr, opt_name in specs:
        t0 = time.perf_counter()
        model = NumpyMLP(
            layer_sizes=sizes,
            activation=act,
            init_method=init_m,
            l2_reg=l2,
            pos_weight=1.0,
            seed=seed,
        )
        model.fit(
            splits.X_train,
            splits.y_train,
            X_val=splits.X_val,
            y_val=splits.y_val,
            epochs=35,
            batch_size=1024,
            lr=lr,
            optimizer=opt_name,
            patience=7,
            min_pos_per_batch=2,
        )
        dt = time.perf_counter() - t0
        p_val = model.predict_proba(splits.X_val)
        val_ap = float(average_precision_score(splits.y_val, p_val))
        val_auc = float(roc_auc_score(splits.y_val, p_val))
        val_brier = float(brier_score_loss(splits.y_val, p_val))

        trained_models[name] = model
        w1 = model.params["W1"]
        w1_col_std = float(np.mean(np.std(w1, axis=1)))
        w1_eff_rank = int(np.linalg.matrix_rank(w1, tol=1e-4))
        val_ap_hist = model.history_["val_ap"]
        val_ap_ep3 = float(val_ap_hist[min(2, len(val_ap_hist) - 1)])
        ablation_rows.append(
            {
                "experiment": name,
                "layer_sizes": str(sizes),
                "hidden_layers": len(sizes) - 2,
                "activation": act,
                "init_method": init_m,
                "optimizer": opt_name,
                "l2_reg": l2,
                "lr": lr,
                "best_epoch": model.best_epoch_,
                "epochs_run": len(model.history_["train_loss"]),
                "w1_effective_rank": w1_eff_rank,
                "hidden_w1_col_std": w1_col_std,
                "symmetry_deadlock": w1_eff_rank <= 1,
                "val_ap_epoch3": val_ap_ep3,
                "val_ap": val_ap,
                "val_roc_auc": val_auc,
                "val_brier": val_brier,
                "train_time_sec": round(dt, 2),
            }
        )

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(RESULTS_TABLES_DIR / "table_5_2_mlp_ablation.csv", index=False)

    # Chọn mô hình MLP tốt nhất (không tính khởi tạo suy biến) theo val AP
    valid_df = df_ablation[~df_ablation["init_method"].isin(["zero", "constant"])]
    best_exp_name = str(valid_df.sort_values("val_ap", ascending=False).iloc[0]["experiment"])
    best_mlp = trained_models[best_exp_name]

    # (B) B5.4: Đối chứng cùng cấu hình với sklearn.neural_network.MLPClassifier
    ref_configs = [
        ("MLP [64, 32] ReLU", "arch_2h_relu_he_[64-32]", (64, 32), "relu", 1e-4, 1e-3),
        ("MLP [64, 32] Tanh", "arch_2h_tanh_xavier_[64-32]", (64, 32), "tanh", 1e-4, 1e-3),
    ]
    vs_rows: list[dict[str, Any]] = []
    for label, np_key, hidden, act, alpha, lr in ref_configs:
        np_model = trained_models[np_key]
        p_np = np_model.predict_proba(splits.X_val)
        ap_np = float(average_precision_score(splits.y_val, p_np))
        auc_np = float(roc_auc_score(splits.y_val, p_np))
        brier_np = float(brier_score_loss(splits.y_val, p_np))

        t0 = time.perf_counter()
        sk_model = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation=act,
            solver="adam",
            alpha=alpha,
            batch_size=1024,
            learning_rate_init=lr,
            max_iter=35,
            early_stopping=False,
            random_state=seed,
        )
        sk_model.fit(splits.X_train, splits.y_train)
        dt_sk = time.perf_counter() - t0
        p_sk = sk_model.predict_proba(splits.X_val)[:, 1]
        ap_sk = float(average_precision_score(splits.y_val, p_sk))
        auc_sk = float(roc_auc_score(splits.y_val, p_sk))
        brier_sk = float(brier_score_loss(splits.y_val, p_sk))

        vs_rows.append(
            {
                "architecture": label,
                "numpy_val_ap": ap_np,
                "sklearn_val_ap": ap_sk,
                "delta_ap": ap_np - ap_sk,
                "numpy_val_roc_auc": auc_np,
                "sklearn_val_roc_auc": auc_sk,
                "numpy_val_brier": brier_np,
                "sklearn_val_brier": brier_sk,
                "numpy_best_epoch": np_model.best_epoch_,
                "sklearn_n_iter": int(sk_model.n_iter_),
                "sklearn_time_sec": round(dt_sk, 2),
                "note": (
                    "NumpyMLP dùng mini-batch phân tầng + early stopping theo val AP; "
                    "sklearn dùng mini-batch ngẫu nhiên + tiêu chí dừng theo train loss."
                ),
            }
        )

    df_vs = pd.DataFrame(vs_rows)
    df_vs.to_csv(RESULTS_TABLES_DIR / "table_5_3_mlp_vs_sklearn.csv", index=False)
    return df_ablation, df_vs, trained_models, best_mlp


def _fit_platt_and_isotonic(
    p_val: np.ndarray,
    y_val: np.ndarray,
    p_test: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Khớp Platt Scaling và Isotonic Regression bằng 5-fold Stratified OOF trên val (chống thiên lệch in-sample).

    - Trên tập `val`: dùng 5-fold StratifiedKFold để mỗi mẫu val chỉ được dự báo bởi bộ hiệu chỉnh
      khớp trên 4 fold còn lại -> đánh giá Brier/ECE/R2 trên `val` hoàn toàn không thiên lệch khi
      so sánh với Dal Pozzolo [4] (vốn là công thức giải tích không nhìn `y_val`).
    - Trên tập `test`: khớp bộ hiệu chỉnh cuối trên toàn bộ `val` rồi biến đổi `p_test` (ngoài mẫu).
    """
    eps = 1e-7
    p_val_c = np.clip(p_val, eps, 1.0 - eps)
    p_test_c = np.clip(p_test, eps, 1.0 - eps)
    logit_val = np.log(p_val_c / (1.0 - p_val_c)).reshape(-1, 1)
    logit_test = np.log(p_test_c / (1.0 - p_test_c)).reshape(-1, 1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    p_val_platt_oof = np.empty_like(p_val_c, dtype=np.float64)
    p_val_iso_oof = np.empty_like(p_val_c, dtype=np.float64)

    for tr_idx, va_idx in skf.split(logit_val, y_val):
        platt_fold = LogisticRegression(C=1e6, solver="lbfgs")
        platt_fold.fit(logit_val[tr_idx], y_val[tr_idx])
        p_val_platt_oof[va_idx] = platt_fold.predict_proba(logit_val[va_idx])[:, 1]

        iso_fold = IsotonicRegression(out_of_bounds="clip")
        iso_fold.fit(p_val_c[tr_idx], y_val[tr_idx])
        p_val_iso_oof[va_idx] = np.asarray(iso_fold.predict(p_val_c[va_idx]), dtype=np.float64)

    # Bộ hiệu chỉnh cuối khớp trên toàn val để áp dụng ra ngoài mẫu cho tập test (bàn giao Task 4)
    platt_full = LogisticRegression(C=1e6, solver="lbfgs")
    platt_full.fit(logit_val, y_val)
    p_test_platt = platt_full.predict_proba(logit_test)[:, 1]

    iso_full = IsotonicRegression(out_of_bounds="clip")
    iso_full.fit(p_val_c, y_val)
    p_test_iso = np.asarray(iso_full.predict(p_test_c), dtype=np.float64)
    return p_val_platt_oof, p_test_platt, p_val_iso_oof, p_test_iso


def _apply_smote_train_only(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sampling_strategy: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh mẫu SMOTE CHỈ trên tập huấn luyện (ưu tiên imblearn, có dự phòng NumPy)."""
    try:
        from imblearn.over_sampling import SMOTE

        smote = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=5, random_state=seed)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        return np.asarray(X_res, dtype=np.float64), np.asarray(y_res, dtype=np.int64)
    except ImportError:
        # Dự phòng SMOTE thuần NumPy + NearestNeighbors nếu môi trường chưa cài imbalanced-learn
        from sklearn.neighbors import NearestNeighbors

        rng = np.random.default_rng(seed)
        X_pos = X_train[y_train == 1]
        n_neg = int(np.sum(y_train == 0))
        target_pos = int(round(n_neg * sampling_strategy))
        n_synth = max(0, target_pos - len(X_pos))
        if n_synth == 0:
            return X_train.copy(), y_train.copy()
        nn = NearestNeighbors(n_neighbors=min(6, len(X_pos))).fit(X_pos)
        _, indices = nn.kneighbors(X_pos)
        synth = np.empty((n_synth, X_train.shape[1]), dtype=np.float64)
        for i in range(n_synth):
            idx_base = int(rng.integers(0, len(X_pos)))
            nbrs = indices[idx_base, 1:]
            idx_nbr = int(rng.choice(nbrs))
            lam = float(rng.uniform(0.0, 1.0))
            synth[i] = X_pos[idx_base] + lam * (X_pos[idx_nbr] - X_pos[idx_base])
        X_res = np.vstack([X_train, synth])
        y_res = np.concatenate([y_train, np.ones(n_synth, dtype=np.int64)])
        return X_res, y_res


def _evaluate_r3_entry(
    strategy_name: str,
    calibration: str,
    train_shape: tuple[int, int],
    train_pos_rate: float,
    splits: PreparedSplits,
    p_val: np.ndarray,
) -> dict[str, Any]:
    """Tính đầy đủ bộ chỉ số R3 trên tập val gốc (AP, ROC-AUC, Brier, ECE, Chi phí R2)."""
    ap = float(average_precision_score(splits.y_val, p_val))
    auc = float(roc_auc_score(splits.y_val, p_val))
    brier = float(brier_score_loss(splits.y_val, p_val))
    ece = expected_calibration_error(splits.y_val, p_val, n_bins=10)

    row: dict[str, Any] = {
        "strategy": strategy_name,
        "calibration": calibration,
        "train_samples": int(train_shape[0]),
        "train_pos_rate": round(train_pos_rate, 6),
        "val_samples": int(len(splits.y_val)),
        "val_pos_rate": round(float(np.mean(splits.y_val)), 6),
        "val_ap": ap,
        "val_roc_auc": auc,
        "val_brier": brier,
        "val_ece": ece,
        "mean_pred_prob": float(np.mean(p_val)),
    }
    for c in COST_LEVELS:
        c_int = int(c)
        cost_05 = compute_r2_cost(splits.y_val, p_val, splits.amount_val, 0.5, c)
        tau_opt, cost_opt = find_optimal_r2_threshold(splits.y_val, p_val, splits.amount_val, c)
        cost_bayes = compute_bayes_r2_cost(splits.y_val, p_val, splits.amount_val, c)
        row[f"r2_cost_tau05_c{c_int}"] = round(cost_05, 2)
        row[f"r2_tau_opt_c{c_int}"] = round(tau_opt, 6)
        row[f"r2_cost_opt_c{c_int}"] = round(cost_opt, 2)
        row[f"r2_cost_bayes_c{c_int}"] = round(cost_bayes, 2)
    return row


def run_r3_imbalance_and_calibration(
    splits: PreparedSplits,
    base_layer_sizes: list[int],
    base_activation: str,
    base_init: str,
    base_l2: float,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """R3: So sánh 3 chiến lược mất cân bằng (chỉ biến đổi train) + Hiệu chỉnh Dal Pozzolo [4]."""
    n_train_pos = int(np.sum(splits.y_train == 1))
    n_train_neg = int(np.sum(splits.y_train == 0))
    orig_val_shape = splits.X_val.shape
    orig_test_shape = splits.X_test.shape
    orig_val_pos = int(np.sum(splits.y_val == 1))
    orig_test_pos = int(np.sum(splits.y_test == 1))

    rows: list[dict[str, Any]] = []
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 0. Mô hình cơ sở không trọng số (Baseline Unweighted BCE)
    # ------------------------------------------------------------------
    mlp_base = NumpyMLP(
        base_layer_sizes,
        activation=base_activation,
        init_method=base_init,
        l2_reg=base_l2,
        pos_weight=1.0,
        seed=seed,
    ).fit(
        splits.X_train,
        splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        epochs=35,
        batch_size=1024,
        lr=1e-3,
        patience=7,
    )
    p_val_base = mlp_base.predict_proba(splits.X_val)
    p_test_base = mlp_base.predict_proba(splits.X_test)
    val_probs["baseline_unweighted"] = p_val_base
    test_probs["baseline_unweighted"] = p_test_base
    rows.append(
        _evaluate_r3_entry(
            "0_Baseline_Unweighted",
            "Raw (uncalibrated)",
            splits.X_train.shape,
            float(np.mean(splits.y_train)),
            splits,
            p_val_base,
        )
    )

    # ------------------------------------------------------------------
    # 1. Chiến lược R3-1: Trọng số lớp trong hàm mất mát BCE
    #    - pos_weight = 15 (vừa phải) và pos_weight = balanced (N_neg/N_pos)
    #    - Hiệu chỉnh hậu nghiệm bằng công thức tỉ lệ trọng số: beta_eff = 1 / pos_weight
    # ------------------------------------------------------------------
    pw_moderate = 15.0
    mlp_cw_mod = NumpyMLP(
        base_layer_sizes,
        activation=base_activation,
        init_method=base_init,
        l2_reg=base_l2,
        pos_weight=pw_moderate,
        seed=seed,
    ).fit(
        splits.X_train,
        splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        epochs=35,
        batch_size=1024,
        lr=1e-3,
        patience=7,
    )
    p_val_cw = mlp_cw_mod.predict_proba(splits.X_val)
    p_test_cw = mlp_cw_mod.predict_proba(splits.X_test)
    p_val_cw_cal = calibrate_undersampling_prob(p_val_cw, beta=1.0 / pw_moderate)
    p_test_cw_cal = calibrate_undersampling_prob(p_test_cw, beta=1.0 / pw_moderate)
    val_probs["class_weight_raw"] = p_val_cw
    test_probs["class_weight_raw"] = p_test_cw
    val_probs["class_weight_calibrated"] = p_val_cw_cal
    test_probs["class_weight_calibrated"] = p_test_cw_cal
    rows.append(
        _evaluate_r3_entry(
            f"1_ClassWeight (w+={int(pw_moderate)})",
            "Raw (uncalibrated)",
            splits.X_train.shape,
            float(np.mean(splits.y_train)),
            splits,
            p_val_cw,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            f"1_ClassWeight (w+={int(pw_moderate)})",
            f"Prior-corrected (beta=1/{int(pw_moderate)})",
            splits.X_train.shape,
            float(np.mean(splits.y_train)),
            splits,
            p_val_cw_cal,
        )
    )

    pw_bal = n_train_neg / max(1, n_train_pos)
    mlp_cw_bal = NumpyMLP(
        base_layer_sizes,
        activation=base_activation,
        init_method=base_init,
        l2_reg=base_l2,
        pos_weight=pw_bal,
        seed=seed,
    ).fit(
        splits.X_train,
        splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        epochs=35,
        batch_size=1024,
        lr=1e-3,
        patience=7,
    )
    p_val_cwb = mlp_cw_bal.predict_proba(splits.X_val)
    p_test_cwb = mlp_cw_bal.predict_proba(splits.X_test)
    p_val_cwb_cal = calibrate_undersampling_prob(p_val_cwb, beta=1.0 / pw_bal)
    p_test_cwb_cal = calibrate_undersampling_prob(p_test_cwb, beta=1.0 / pw_bal)
    val_probs["class_weight_balanced_raw"] = p_val_cwb
    test_probs["class_weight_balanced_raw"] = p_test_cwb
    val_probs["class_weight_balanced_calibrated"] = p_val_cwb_cal
    test_probs["class_weight_balanced_calibrated"] = p_test_cwb_cal
    rows.append(
        _evaluate_r3_entry(
            f"1b_ClassWeight_Balanced (w+={pw_bal:.1f})",
            "Raw (uncalibrated)",
            splits.X_train.shape,
            float(np.mean(splits.y_train)),
            splits,
            p_val_cwb,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            f"1b_ClassWeight_Balanced (w+={pw_bal:.1f})",
            "Prior-corrected (beta=1/w+)",
            splits.X_train.shape,
            float(np.mean(splits.y_train)),
            splits,
            p_val_cwb_cal,
        )
    )

    # ------------------------------------------------------------------
    # 2. Chiến lược R3-2: Undersampling lớp đa số theo tỉ lệ giữ beta (CHỈ trên train)
    #    + Hiệu chỉnh xác suất Dal Pozzolo [4]: p = beta*p_s / (beta*p_s - p_s + 1)
    #    + Đối chứng Platt Scaling & Isotonic Regression
    # ------------------------------------------------------------------
    beta = 0.02  # Giữ 2% lớp đa số -> ~3.400 mẫu âm + toàn bộ ~356 mẫu dương (tỉ lệ ~9.5%)
    rng_us = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(splits.y_train == 1)
    neg_idx = np.flatnonzero(splits.y_train == 0)
    n_keep_neg = max(len(pos_idx), int(round(beta * len(neg_idx))))
    beta_exact = n_keep_neg / len(neg_idx)
    kept_neg = rng_us.choice(neg_idx, size=n_keep_neg, replace=False)
    us_idx = np.concatenate([pos_idx, kept_neg])
    rng_us.shuffle(us_idx)
    X_tr_us = splits.X_train[us_idx]
    y_tr_us = splits.y_train[us_idx]

    mlp_us = NumpyMLP(
        base_layer_sizes,
        activation=base_activation,
        init_method=base_init,
        l2_reg=base_l2,
        pos_weight=1.0,
        seed=seed,
    ).fit(
        X_tr_us,
        y_tr_us,
        X_val=splits.X_val,
        y_val=splits.y_val,
        epochs=50,
        batch_size=128,
        lr=1e-3,
        patience=10,
        min_pos_per_batch=4,
    )
    p_val_us_raw = mlp_us.predict_proba(splits.X_val)
    p_test_us_raw = mlp_us.predict_proba(splits.X_test)
    p_val_us_dp = calibrate_undersampling_prob(p_val_us_raw, beta=beta_exact)
    p_test_us_dp = calibrate_undersampling_prob(p_test_us_raw, beta=beta_exact)
    p_val_us_platt, p_test_us_platt, p_val_us_iso, p_test_us_iso = _fit_platt_and_isotonic(
        p_val_us_raw, splits.y_val, p_test_us_raw, seed=seed
    )

    val_probs["undersampling_raw"] = p_val_us_raw
    test_probs["undersampling_raw"] = p_test_us_raw
    val_probs["undersampling_dal_pozzolo"] = p_val_us_dp
    test_probs["undersampling_dal_pozzolo"] = p_test_us_dp
    val_probs["undersampling_platt"] = p_val_us_platt
    test_probs["undersampling_platt"] = p_test_us_platt
    val_probs["undersampling_isotonic"] = p_val_us_iso
    test_probs["undersampling_isotonic"] = p_test_us_iso

    us_rate = float(np.mean(y_tr_us))
    rows.append(
        _evaluate_r3_entry(
            f"2_Undersampling (beta={beta_exact:.4f})",
            "Raw (uncalibrated)",
            X_tr_us.shape,
            us_rate,
            splits,
            p_val_us_raw,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            f"2_Undersampling (beta={beta_exact:.4f})",
            "Dal Pozzolo [4]",
            X_tr_us.shape,
            us_rate,
            splits,
            p_val_us_dp,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            f"2_Undersampling (beta={beta_exact:.4f})",
            "Platt Scaling (5-fold OOF)",
            X_tr_us.shape,
            us_rate,
            splits,
            p_val_us_platt,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            f"2_Undersampling (beta={beta_exact:.4f})",
            "Isotonic Regression (5-fold OOF)",
            X_tr_us.shape,
            us_rate,
            splits,
            p_val_us_iso,
        )
    )

    # ------------------------------------------------------------------
    # 3. Chiến lược R3-3: Oversampling / SMOTE (CHỈ trên train)
    # ------------------------------------------------------------------
    X_tr_smote, y_tr_smote = _apply_smote_train_only(
        splits.X_train, splits.y_train, sampling_strategy=0.05, seed=seed
    )
    mlp_smote = NumpyMLP(
        base_layer_sizes,
        activation=base_activation,
        init_method=base_init,
        l2_reg=base_l2,
        pos_weight=1.0,
        seed=seed,
    ).fit(
        X_tr_smote,
        y_tr_smote,
        X_val=splits.X_val,
        y_val=splits.y_val,
        epochs=30,
        batch_size=1024,
        lr=1e-3,
        patience=6,
        min_pos_per_batch=10,
    )
    p_val_smote_raw = mlp_smote.predict_proba(splits.X_val)
    p_test_smote_raw = mlp_smote.predict_proba(splits.X_test)
    # Hiệu chỉnh dịch chuyển tiên nghiệm cho SMOTE: beta_smote = (N_pos_orig / N_pos_smote)
    beta_smote = n_train_pos / max(1, int(np.sum(y_tr_smote == 1)))
    p_val_smote_prior = calibrate_undersampling_prob(p_val_smote_raw, beta=beta_smote)
    p_test_smote_prior = calibrate_undersampling_prob(p_test_smote_raw, beta=beta_smote)
    p_val_smote_platt, p_test_smote_platt, _, _ = _fit_platt_and_isotonic(
        p_val_smote_raw, splits.y_val, p_test_smote_raw, seed=seed
    )

    val_probs["smote_raw"] = p_val_smote_raw
    test_probs["smote_raw"] = p_test_smote_raw
    val_probs["smote_prior_corrected"] = p_val_smote_prior
    test_probs["smote_prior_corrected"] = p_test_smote_prior
    val_probs["smote_platt"] = p_val_smote_platt
    test_probs["smote_platt"] = p_test_smote_platt

    smote_rate = float(np.mean(y_tr_smote))
    rows.append(
        _evaluate_r3_entry(
            "3_SMOTE (ratio=0.05)",
            "Raw (uncalibrated)",
            X_tr_smote.shape,
            smote_rate,
            splits,
            p_val_smote_raw,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            "3_SMOTE (ratio=0.05)",
            "Prior-corrected (Bayes)",
            X_tr_smote.shape,
            smote_rate,
            splits,
            p_val_smote_prior,
        )
    )
    rows.append(
        _evaluate_r3_entry(
            "3_SMOTE (ratio=0.05)",
            "Platt Scaling (5-fold OOF)",
            X_tr_smote.shape,
            smote_rate,
            splits,
            p_val_smote_platt,
        )
    )

    # Khẳng định tuyệt đối KHÔNG làm thay đổi tập val & test
    assert splits.X_val.shape == orig_val_shape and int(np.sum(splits.y_val == 1)) == orig_val_pos
    assert splits.X_test.shape == orig_test_shape and int(np.sum(splits.y_test == 1)) == orig_test_pos

    df_r3 = pd.DataFrame(rows)
    df_r3.to_csv(RESULTS_TABLES_DIR / "table_5_4_r3_imbalance_calibration.csv", index=False)
    return df_r3, val_probs, test_probs, beta_exact


# =============================================================================
# 5. Vẽ biểu đồ kết quả B5 & R3 lưu vào results/figures/
# =============================================================================


def _plot_b5_curves(trained_models: dict[str, NumpyMLP]) -> None:
    """Hình 5.1: Đường cong huấn luyện (Khởi tạo 0/hằng số vs He/Xavier & các hàm kích hoạt)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    keys = [
        ("init_zero_relu_[32-16]", "Zero init (ReLU) — Rank(W1)=0", "--"),
        ("init_const_momentum_tanh_[32-16]", "Constant init (Momentum, Tanh) — Rank(W1)=1", ":"),
        ("arch_2h_relu_he_[64-32]", "He init (ReLU [64-32]) — Full rank", "-"),
        ("arch_2h_tanh_xavier_[64-32]", "Xavier init (Tanh [64-32]) — Full rank", "-"),
        ("arch_2h_sigmoid_xavier_[64-32]", "Xavier init (Sigmoid [64-32]) — Full rank", "-"),
    ]
    for key, label, ls in keys:
        m = trained_models[key]
        ep = np.arange(1, len(m.history_["train_loss"]) + 1)
        axes[0].plot(ep, m.history_["train_loss"], linestyle=ls, linewidth=2, label=label)
        axes[1].plot(ep, m.history_["val_ap"], linestyle=ls, linewidth=2, label=f"{label} (best={m.best_val_ap_:.3f})")

    axes[0].set_title("Hàm mất mát huấn luyện (Train BCE + L2)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Average Precision (AP) trên tập Val & Early Stopping")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation AP (PR-AUC)")
    axes[1].set_ylim(-0.02, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.suptitle("B5.3 — Ảnh hưởng của khởi tạo trọng số (Symmetry Breaking) và hàm kích hoạt", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_5_1_mlp_init_activation_curves.png", bbox_inches="tight")
    plt.close(fig)


def _plot_b5_architectures_and_sklearn(df_ablation: pd.DataFrame, df_vs: pd.DataFrame) -> None:
    """Hình 5.2: So sánh các cấu hình kiến trúc MLP và đối chứng với sklearn.MLPClassifier."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    df_plot = df_ablation.sort_values("val_ap", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    colors = ["#d9534f" if bool(dead) else "#2b6cb0" for dead in df_plot["symmetry_deadlock"]]
    axes[0].barh(y_pos, df_plot["val_ap"], color=colors, alpha=0.88)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["experiment"], fontsize=8)
    axes[0].set_xlabel("Validation AP (PR-AUC)")
    axes[0].set_title("Cấu hình kiến trúc, khởi tạo & hạng hiệu dụng W1")
    axes[0].set_xlim(0.0, 1.08)
    axes[0].grid(axis="x", alpha=0.3)
    for i, row in df_plot.iterrows():
        val = float(row["val_ap"])
        rk = int(row["w1_effective_rank"])
        tag = f"{val:.4f} (rank={rk})"
        axes[0].text(val + 0.01, i, tag, va="center", fontsize=7.5)
    from matplotlib.patches import Patch

    axes[0].legend(
        handles=[
            Patch(facecolor="#2b6cb0", alpha=0.88, label="Phá vỡ đối xứng (He/Xavier, full rank)"),
            Patch(facecolor="#d9534f", alpha=0.88, label="Tắc đối xứng (rank(W1) ≤ 1)"),
        ],
        fontsize=7.5,
        loc="lower right",
    )

    x = np.arange(len(df_vs))
    w = 0.34
    axes[1].bar(x - w / 2, df_vs["numpy_val_ap"], width=w, label="NumpyMLP (tự cài)", color="#2b6cb0")
    axes[1].bar(x + w / 2, df_vs["sklearn_val_ap"], width=w, label="sklearn MLPClassifier", color="#ed8936")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_vs["architecture"], fontsize=9)
    axes[1].set_ylabel("Validation AP (PR-AUC)")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("B5.4 — Đối chứng NumpyMLP vs sklearn.MLPClassifier")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()
    for i, row in df_vs.iterrows():
        axes[1].text(i - w / 2, row["numpy_val_ap"] + 0.015, f"{row['numpy_val_ap']:.4f}", ha="center", fontsize=8.5)
        axes[1].text(i + w / 2, row["sklearn_val_ap"] + 0.015, f"{row['sklearn_val_ap']:.4f}", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_5_2_mlp_architectures_vs_sklearn.png", bbox_inches="tight")
    plt.close(fig)


def _plot_r3_comparison(splits: PreparedSplits, df_r3: pd.DataFrame, val_probs: dict[str, np.ndarray]) -> None:
    """Hình 5.3: So sánh PR Curve, Brier Score và Chi phí R2 (c=5) giữa các chiến lược R3."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    pr_entries = [
        ("baseline_unweighted", "Baseline (Unweighted BCE)"),
        ("class_weight_raw", "Class Weight (w+=15)"),
        ("undersampling_dal_pozzolo", "Undersampling + Dal Pozzolo"),
        ("smote_prior_corrected", "SMOTE (ratio=0.05)"),
    ]
    for key, label in pr_entries:
        p = val_probs[key]
        prec, rec, _ = precision_recall_curve(splits.y_val, p)
        ap = average_precision_score(splits.y_val, p)
        axes[0].plot(rec, prec, linewidth=2, label=f"{label} (AP={ap:.4f})")

    axes[0].axhline(float(np.mean(splits.y_val)), color="gray", linestyle="--", linewidth=1, label="Random Baseline")
    axes[0].set_title("Đường cong Precision–Recall các chiến lược R3 (Tập Val)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower left")

    # So sánh Chi phí R2 (c=5): Quy tắc Bayes (p_i * Amount_i > c) vs Ngưỡng toàn cục tối ưu tau*
    labels = [f"{r['strategy'].split(' ')[0]}\n({r['calibration'].split(' ')[0]})" for _, r in df_r3.iterrows()]
    costs_bayes = df_r3["r2_cost_bayes_c5"].to_numpy()
    costs_opt = df_r3["r2_cost_opt_c5"].to_numpy()
    y_pos = np.arange(len(labels))
    h = 0.36
    axes[1].barh(
        y_pos + h / 2,
        costs_bayes,
        height=h,
        label="Chi phí Bayes: p_i·Amount_i > 5 (nhạy hiệu chỉnh)",
        color="#e53e3e",
        alpha=0.82,
    )
    axes[1].barh(
        y_pos - h / 2,
        costs_opt,
        height=h,
        label="Chi phí R2 tại τ* toàn cục tối ưu (c = 5)",
        color="#38a169",
        alpha=0.88,
    )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=7.5)
    max_c = float(max(np.max(costs_bayes), np.max(costs_opt)))
    axes[1].set_xlim(0.0, max_c * 1.16)
    axes[1].set_xlabel("Tổng chi phí R2 = Σ Amount_FN + 5 × N_alert (EUR)")
    axes[1].set_title("Tác động hiệu chỉnh xác suất lên Chi phí Bayes & R2 (c = 5)")
    axes[1].grid(axis="x", alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="lower right")
    for i, (cb, copt) in enumerate(zip(costs_bayes, costs_opt)):
        axes[1].text(cb + max_c * 0.01, i + h / 2, f"{cb:,.0f}", va="center", fontsize=7)
        axes[1].text(copt + max_c * 0.01, i - h / 2, f"{copt:,.0f}", va="center", fontsize=7)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_5_3_r3_imbalance_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_r3_reliability_diagram(
    splits: PreparedSplits,
    val_probs: dict[str, np.ndarray],
    beta_exact: float,
) -> None:
    """Hình 5.4: Reliability Diagram & Phân phối xác suất TRƯỚC vs SAU hiệu chỉnh Dal Pozzolo [4]."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    curves = [
        ("undersampling_raw", "Undersampling — Chưa hiệu chỉnh (p_s)", "#e53e3e", "o", "--"),
        ("undersampling_dal_pozzolo", f"Undersampling + Dal Pozzolo (β={beta_exact:.3f})", "#2b6cb0", "s", "-"),
        ("undersampling_platt", "Undersampling + Platt (5-fold OOF)", "#38a169", "^", "-."),
        ("baseline_unweighted", "Baseline (Unweighted BCE)", "#805ad5", "d", ":"),
    ]
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Hiệu chỉnh hoàn hảo (y = x)")
    for key, label, color, marker, ls in curves:
        p = val_probs[key]
        brier = brier_score_loss(splits.y_val, p)
        prob_true, prob_pred = calibration_curve(splits.y_val, p, n_bins=10, strategy="uniform")
        axes[0].plot(
            prob_pred,
            prob_true,
            marker=marker,
            linestyle=ls,
            linewidth=2,
            color=color,
            label=f"{label}\n(Brier={brier:.6f})",
        )

    axes[0].set_title("Reliability Diagram (Tập Val) — Trước vs Sau hiệu chỉnh")
    axes[0].set_xlabel("Xác suất dự báo trung bình (Mean Predicted Probability)")
    axes[0].set_ylabel("Tần suất gian lận thực tế (Fraction of Positives)")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")

    # Histogram phân phối xác suất trước vs sau Dal Pozzolo (thang log trục y)
    bins = np.linspace(0.0, 1.0, 26)
    axes[1].hist(
        val_probs["undersampling_raw"],
        bins=bins,
        alpha=0.55,
        color="#e53e3e",
        label=f"Chưa hiệu chỉnh p_s (mean={np.mean(val_probs['undersampling_raw']):.4f})",
    )
    axes[1].hist(
        val_probs["undersampling_dal_pozzolo"],
        bins=bins,
        alpha=0.65,
        color="#2b6cb0",
        label=f"Sau Dal Pozzolo p (mean={np.mean(val_probs['undersampling_dal_pozzolo']):.4f})",
    )
    axes[1].axvline(
        float(np.mean(splits.y_val)),
        color="black",
        linestyle="--",
        linewidth=1.3,
        label=f"Tỉ lệ gian lận thật trên val ({np.mean(splits.y_val):.4f})",
    )
    axes[1].set_yscale("log")
    axes[1].set_title("Phân phối xác suất dự báo trước vs sau Dal Pozzolo [4]")
    axes[1].set_xlabel("Xác suất dự báo gian lận")
    axes[1].set_ylabel("Số lượng giao dịch (thang log)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(RESULTS_FIGURES_DIR / "fig_5_4_r3_reliability_diagram.png", bbox_inches="tight")
    plt.close(fig)


def _save_handoff_for_task4(
    splits: PreparedSplits,
    best_mlp: NumpyMLP,
    val_probs: dict[str, np.ndarray],
    test_probs: dict[str, np.ndarray],
    beta_exact: float,
    seed: int,
) -> Path:
    """Lưu bộ xác suất val & test của MLP tốt nhất và các phương án R3 vào outputs/ bàn giao Task 4."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    handoff_npz = OUTPUTS_DIR / "task3_mlp_predictions.npz"
    payload: dict[str, np.ndarray] = {
        "y_val": splits.y_val,
        "amount_val": splits.amount_val,
        "y_test": splits.y_test,
        "amount_test": splits.amount_test,
        "best_mlp_val_prob": best_mlp.predict_proba(splits.X_val),
        "best_mlp_test_prob": best_mlp.predict_proba(splits.X_test),
    }
    for k, arr in val_probs.items():
        payload[f"val_{k}"] = arr
    for k, arr in test_probs.items():
        payload[f"test_{k}"] = arr
    np.savez_compressed(handoff_npz, **payload)

    meta = {
        "seed": seed,
        "split_source": splits.source,
        "best_mlp_layer_sizes": best_mlp.layer_sizes,
        "best_mlp_activation": best_mlp.activation,
        "best_mlp_init": best_mlp.init_method,
        "best_mlp_l2": best_mlp.l2_reg,
        "best_mlp_val_ap": best_mlp.best_val_ap_,
        "undersampling_beta_exact": beta_exact,
        "r3_keys": list(val_probs.keys()),
    }
    (OUTPUTS_DIR / "task3_mlp_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return handoff_npz


# =============================================================================
# 6. Điểm vào chạy toàn bộ Task 3 (B5 & R3)
# =============================================================================


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> dict[str, Any]:
    """Điểm vào chạy toàn bộ thí nghiệm B5.1–B5.5 và R3 (Task 3 - Nguyễn Ngọc Bình)."""
    t0 = time.perf_counter()
    ensure_result_dirs()

    print(f"[mlp] === Bắt đầu Task 3 (B5 & R3) | SEED = {seed} ===")

    # 1. B5.2: Kiểm tra gradient trên >= 2 kiến trúc (gồm >= 2 tầng ẩn)
    print("[mlp] 1/4 Kiểm tra gradient bằng sai phân hữu hạn (float64 <= 1e-6)...")
    df_grad = run_b5_2_gradient_checks(seed=seed)
    print(df_grad[["config", "hidden_layers", "max_rel_error", "pass_1e_6"]].to_string(index=False))

    # 2. Nạp dữ liệu theo đúng chia tập thời gian 60/20/20
    print("\n[mlp] 2/4 Nạp & chuẩn hóa dữ liệu 60/20/20 theo Time...")
    splits = load_prepared_splits(data_path=data_path, seed=seed)
    print(
        f"  Nguồn chia tập: {splits.source} | "
        f"Train={splits.X_train.shape} (fraud={int(splits.y_train.sum())}, {splits.y_train.mean()*100:.4f}%) | "
        f"Val={splits.X_val.shape} (fraud={int(splits.y_val.sum())}, {splits.y_val.mean()*100:.4f}%) | "
        f"Test={splits.X_test.shape} (fraud={int(splits.y_test.sum())}, {splits.y_test.mean()*100:.4f}%)"
    )

    # 3. B5.3 & B5.4: Khảo sát kiến trúc, khởi tạo, kích hoạt, L2/early stopping & đối chứng sklearn
    print("\n[mlp] 3/4 Chạy thí nghiệm kiến trúc / khởi tạo / kích hoạt (B5.3) & đối chứng sklearn (B5.4)...")
    df_ablation, df_vs, trained_models, best_mlp = run_b5_3_and_b5_4_experiments(splits, seed=seed)
    print("\n--- Bảng 5.2: Khảo sát cấu hình NumpyMLP (Val) ---")
    print(
        df_ablation[
            [
                "experiment",
                "init_method",
                "optimizer",
                "w1_effective_rank",
                "symmetry_deadlock",
                "best_epoch",
                "val_ap",
                "val_roc_auc",
                "val_brier",
            ]
        ].to_string(index=False)
    )
    print("\n--- Bảng 5.3: Đối chứng NumpyMLP vs sklearn.MLPClassifier (Val) ---")
    print(
        df_vs[["architecture", "numpy_val_ap", "sklearn_val_ap", "delta_ap", "numpy_val_roc_auc", "sklearn_val_roc_auc"]]
        .to_string(index=False)
    )

    # 4. R3: Mất cân bằng (Class Weight vs Undersampling vs SMOTE) & Hiệu chỉnh Dal Pozzolo
    print("\n[mlp] 4/4 Chạy thực nghiệm R3 (Mất cân bằng & Hiệu chỉnh xác suất Dal Pozzolo)...")
    df_r3, val_probs, test_probs, beta_exact = run_r3_imbalance_and_calibration(
        splits=splits,
        base_layer_sizes=best_mlp.layer_sizes,
        base_activation=best_mlp.activation,
        base_init=best_mlp.init_method,
        base_l2=best_mlp.l2_reg,
        seed=seed,
    )
    print("\n--- Bảng 5.4: So sánh R3 & Hiệu chỉnh xác suất (Val gốc, Platt/Isotonic 5-fold OOF) ---")
    print(
        df_r3[
            [
                "strategy",
                "calibration",
                "val_ap",
                "val_roc_auc",
                "val_brier",
                "r2_cost_opt_c5",
                "r2_cost_bayes_c5",
            ]
        ].to_string(index=False)
    )

    # Xuất biểu đồ & bàn giao dự đoán cho Task 4
    _plot_b5_curves(trained_models)
    _plot_b5_architectures_and_sklearn(df_ablation, df_vs)
    _plot_r3_comparison(splits, df_r3, val_probs)
    _plot_r3_reliability_diagram(splits, val_probs, beta_exact)
    handoff_path = _save_handoff_for_task4(splits, best_mlp, val_probs, test_probs, beta_exact, seed)

    elapsed = time.perf_counter() - t0
    print(f"\n[mlp] Hoàn tất Task 3 trong {elapsed:.2f} giây.")
    print(f"[mlp] Đã lưu bàn giao xác suất cho Task 4 tại: {handoff_path}")
    return {
        "grad_check": df_grad,
        "ablation": df_ablation,
        "vs_sklearn": df_vs,
        "r3": df_r3,
        "handoff_path": handoff_path,
    }


if __name__ == "__main__":
    run()
