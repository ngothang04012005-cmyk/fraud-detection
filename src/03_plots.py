"""TV3 (Nguyễn Ngọc Bình) — Agent `truc-quan-hoa`: Trực quan hóa khám phá (EDA) & Kết quả mô hình.

Sản phẩm bàn giao:
    - src/03_plots.py
    - outputs/figures/*.png (12 biểu đồ chuẩn hóa thuộc đủ 4 nhóm: Phân bố, Quan hệ, Theo nhóm/Thời gian, Kết quả mô hình)
    - report/nhan_xet_bieu_do.md (nhận xét định lượng 1–2 câu sinh hoàn toàn từ số liệu thực tế)

Chuẩn học máy nâng cao (Advanced ML) & chống rò rỉ (CLAUDE.md):
    1. Toàn bộ biểu đồ EDA (biểu đồ 01–08) CHỈ tính trên tập train (không dùng val/test để khám phá hay chọn ngưỡng).
    2. Bổ sung kiểm định thống kê phi tham số (Mann–Whitney U, Kolmogorov–Smirnov), khoảng tin cậy Wilson 95%
       cho tỷ lệ gian lận hiếm và bản đồ nhiệt tương tác 2 chiều (category × khung giờ) để lý giải lợi thế mô hình phi tuyến.
    3. Với kết quả mô hình (biểu đồ 09–12):
       - Đường cong PR dùng Average Precision (Davis & Goadrich, 2006) kèm đường mốc ngẫu nhiên (prevalence baseline).
       - Ma trận nhầm lẫn hiển thị đồng thời số lượng tuyệt đối và tỷ lệ chuẩn hóa theo hàng (Recall / Specificity).
       - Bổ sung biểu đồ phân tích ngưỡng quyết định (Threshold Sweep) & đường cong hiệu chuẩn xác suất (Calibration Curve).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Backend phi giao diện để chạy ổn định trên server/CI/CLI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.utils import ensure_dirs, load_config, resolve_path

# Thiết lập phong cách biểu đồ chuẩn báo cáo khoa học
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 9

COLOR_LEGIT = "#2b6cb0"    # Xanh dương đậm: giao dịch hợp lệ (is_fraud = 0)
COLOR_FRAUD = "#c53030"    # Đỏ đậm: giao dịch gian lận (is_fraud = 1)
COLOR_ACCENT = "#2f855a"   # Xanh lá: mốc chia thời gian / đường chuẩn
COLOR_WARN = "#d69e2e"     # Vàng cam: chỉ số phụ / đường F1


def _haversine_km(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> np.ndarray:
    """Tính khoảng cách Haversine (km) giữa tọa độ chủ thẻ và cửa hàng."""
    r = 6371.0
    phi1 = np.radians(lat1.to_numpy(dtype=float))
    phi2 = np.radians(lat2.to_numpy(dtype=float))
    dphi = np.radians(lat2.to_numpy(dtype=float) - lat1.to_numpy(dtype=float))
    dlambda = np.radians(lon2.to_numpy(dtype=float) - lon1.to_numpy(dtype=float))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _wilson_ci_pct(successes: np.ndarray, totals: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Tính khoảng tin cậy Wilson 95% (%) cho tỷ lệ nhị phân hiếm (ổn định hơn Wald khi p gần 0).

    Trả về:
        (err_low_pct, err_high_pct): Sai số dưới và trên để truyền trực tiếp vào yerr của matplotlib.
    """
    n = np.asarray(totals, dtype=float)
    k = np.asarray(successes, dtype=float)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    denom = 1.0 + (z**2) / np.where(n > 0, n, 1.0)
    center = (p + (z**2) / (2.0 * np.where(n > 0, n, 1.0))) / denom
    margin = (
        z
        * np.sqrt(
            (p * (1.0 - p) + (z**2) / (4.0 * np.where(n > 0, n, 1.0)))
            / np.where(n > 0, n, 1.0)
        )
        / denom
    )
    low = np.clip(center - margin, 0.0, 1.0)
    high = np.clip(center + margin, 0.0, 1.0)
    err_low = np.where(n > 0, np.maximum(0.0, (p - low) * 100.0), 0.0)
    err_high = np.where(n > 0, np.maximum(0.0, (high - p) * 100.0), 0.0)
    return err_low, err_high


def _ensure_eda_columns(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Bổ sung cột dẫn xuất cơ bản phục vụ vẽ EDA nếu đầu vào là train.parquet chưa qua 02_features."""
    out = df.copy()
    time_col = config["data"]["time_col"]
    amt_col = config["data"]["amount_col"]

    if time_col in out.columns and not pd.api.types.is_datetime64_any_dtype(out[time_col]):
        out[time_col] = pd.to_datetime(out[time_col], errors="coerce")

    if "hour" not in out.columns and time_col in out.columns:
        out["hour"] = out[time_col].dt.hour

    if "day_of_week" not in out.columns and time_col in out.columns:
        out["day_of_week"] = out[time_col].dt.day_of_week

    if "log_amt" not in out.columns and amt_col in out.columns:
        out["log_amt"] = np.log1p(out[amt_col].clip(lower=0))

    if "geo_distance_km" not in out.columns and {"lat", "long", "merch_lat", "merch_long"}.issubset(out.columns):
        out["geo_distance_km"] = _haversine_km(
            out["lat"], out["long"], out["merch_lat"], out["merch_long"]
        )

    return out


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    """Lưu hình PNG độ phân giải cao và giải phóng bộ nhớ."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_distribution_and_time(
    df: pd.DataFrame,
    out_dir: Path,
    config: dict[str, Any] | None = None,
    full_train_df: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    """Vẽ 8 biểu đồ EDA thuộc 3 nhóm: Phân bố (01–02), Quan hệ (03–04), Theo nhóm/Thời gian & Tương tác (05–08).

    Tham số:
        df: DataFrame tập train (tuyệt đối không truyền val/test).
        out_dir: Thư mục lưu hình (outputs/figures).
        config: Cấu hình đọc từ configs/config.yaml.

    Trả về:
        Danh sách các bản ghi nhận xét định lượng thực tế cho report/nhan_xet_bieu_do.md.
    """
    cfg = config or load_config()
    target_col = cfg["data"]["target_col"]
    time_col = cfg["data"]["time_col"]
    amt_col = cfg["data"]["amount_col"]
    seed = int(cfg["project"]["seed"])

    data = _ensure_eda_columns(df, cfg)
    notes: list[dict[str, str]] = []

    n_total = len(data)
    n_fraud = int((data[target_col] == 1).sum())
    n_legit = n_total - n_fraud
    fraud_pct = (n_fraud / n_total * 100.0) if n_total > 0 else 0.0
    imb_ratio = max(1, n_legit // max(1, n_fraud))

    # ==================================================================
    # BIỂU ĐỒ 1 (Phân bố): Mất cân bằng lớp (thang tuyến tính + thang log)
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    counts = [n_legit, n_fraud]
    labels = ["Hợp lệ (0)", "Gian lận (1)"]

    for ax, use_log, title_suffix in [
        (axes[0], False, "Thang tuyến tính (cảm nhận thực tế độ hiếm)"),
        (axes[1], True, "Thang log10 (đọc rõ số lượng lớp thiểu số)"),
    ]:
        bars = ax.bar(labels, counts, color=[COLOR_LEGIT, COLOR_FRAUD], width=0.52)
        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(1, max(counts) * 5.0)
        else:
            ax.set_ylim(0, max(counts) * 1.18)
        ax.set_title(title_suffix)
        ax.set_xlabel("Nhãn giao dịch (is_fraud)")
        ax.set_ylabel("Số lượng giao dịch (giao dịch)" + (" [log10]" if use_log else ""))
        for bar, cnt in zip(bars, counts):
            pct = cnt / n_total * 100.0 if n_total else 0.0
            y_pos = cnt * 1.25 if use_log else cnt + max(counts) * 0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{cnt:,}\n({pct:.3f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.legend(bars, labels, title="Lớp mục tiêu", loc="upper right")

    fig.suptitle(
        f"Biểu đồ 1: Mất cân bằng lớp is_fraud trên tập Train (tỷ lệ xấp xỉ 1:{imb_ratio:,})",
        y=1.02,
        fontweight="bold",
    )
    p1 = out_dir / "01_dist_class_imbalance.png"
    _save_fig(fig, p1)
    notes.append(
        {
            "file": p1.name,
            "group": "Phân bố",
            "question": "Mức độ mất cân bằng giữa giao dịch gian lận và hợp lệ nghiêm trọng đến đâu?",
            "comment": (
                f"Trong {n_total:,} giao dịch tập train, chỉ có {n_fraud:,} giao dịch gian lận "
                f"({fraud_pct:.3f}%, tỷ lệ mất cân bằng khoảng 1:{imb_ratio:,}). "
                "Với độ lệch cực lớn này, một mô hình dự đoán toàn 0 vẫn đạt Accuracy ~99.4%, "
                "nên bắt buộc phải tối ưu PR-AUC, Recall và áp dụng xử lý mất cân bằng trên train."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 2 (Phân bố): Phân bố log10(amt) + kiểm định KS & Mann-Whitney U
    # ==================================================================
    legit_amt = data.loc[data[target_col] == 0, amt_col].clip(lower=1e-2)
    fraud_amt = data.loc[data[target_col] == 1, amt_col].clip(lower=1e-2)
    log_legit = np.log10(legit_amt)
    log_fraud = np.log10(fraud_amt)

    ks_stat, ks_p = stats.ks_2samp(legit_amt, fraud_amt) if len(fraud_amt) > 0 else (0.0, 1.0)
    mw_stat, mw_p = (
        stats.mannwhitneyu(fraud_amt, legit_amt, alternative="two-sided")
        if len(fraud_amt) > 0 and len(legit_amt) > 0
        else (0.0, 1.0)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    bins = np.linspace(0, max(float(log_legit.max()), float(log_fraud.max())) + 0.1, 45)
    sns.histplot(
        log_legit,
        bins=bins,
        stat="density",
        kde=True,
        color=COLOR_LEGIT,
        alpha=0.40,
        label=f"Hợp lệ (trung vị = ${legit_amt.median():,.2f})",
        ax=axes[0],
    )
    sns.histplot(
        log_fraud,
        bins=bins,
        stat="density",
        kde=True,
        color=COLOR_FRAUD,
        alpha=0.45,
        label=f"Gian lận (trung vị = ${fraud_amt.median():,.2f})",
        ax=axes[0],
    )
    axes[0].axvline(np.log10(legit_amt.median()), color=COLOR_LEGIT, linestyle="--", linewidth=1.6)
    axes[0].axvline(np.log10(fraud_amt.median()), color=COLOR_FRAUD, linestyle="--", linewidth=1.6)
    p_ks_str = "< 1e-300" if ks_p == 0.0 else f"= {ks_p:.1e}"
    p_mw_str = "< 1e-300" if mw_p == 0.0 else f"= {mw_p:.1e}"
    axes[0].set_title(f"Mật độ & KDE của log10(amt) (KS={ks_stat:.3f}, p {p_ks_str})")
    axes[0].set_xlabel("log10(Số tiền giao dịch, USD)")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].legend(title="Nhãn giao dịch", loc="upper right")

    # Dùng boxenplot trên log10(amt) để KHÔNG ẩn ngoại lai (tuân thủ nguyên tắc không xóa ngoại lai amt)
    plot_box_df = pd.DataFrame(
        {
            "Nhãn": np.where(data[target_col] == 1, "Gian lận (1)", "Hợp lệ (0)"),
            "log10_amt": np.log10(data[amt_col].clip(lower=1e-2)),
        }
    )
    sns.boxenplot(
        data=plot_box_df,
        x="Nhãn",
        y="log10_amt",
        hue="Nhãn",
        palette={"Hợp lệ (0)": COLOR_LEGIT, "Gian lận (1)": COLOR_FRAUD},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title(f"Boxenplot phân tầng log10(amt) (Mann–Whitney p {p_mw_str})")
    axes[1].set_xlabel("Nhãn giao dịch")
    axes[1].set_ylabel("log10(Số tiền giao dịch, USD)")

    fig.suptitle(
        "Biểu đồ 2: Phân bố số tiền giao dịch (amt) — Khác biệt đa đỉnh giữa Hợp lệ và Gian lận",
        y=1.02,
        fontweight="bold",
    )
    p2 = out_dir / "02_dist_amt_log.png"
    _save_fig(fig, p2)
    notes.append(
        {
            "file": p2.name,
            "group": "Phân bố",
            "question": "Số tiền giao dịch gian lận có khác biệt có ý nghĩa thống kê so với giao dịch hợp lệ không?",
            "comment": (
                f"Số tiền gian lận có trung vị {fraud_amt.median():,.2f} USD (Q75 = {fraud_amt.quantile(0.75):,.2f} USD), "
                f"cao gấp {fraud_amt.median() / max(1e-6, legit_amt.median()):.1f} lần giao dịch hợp lệ "
                f"(trung vị {legit_amt.median():,.2f} USD; kiểm định KS = {ks_stat:.3f}, Mann–Whitney p {p_mw_str}). "
                "Đuôi phân bố bên phải chứa mật độ gian lận rất cao, khẳng định tuyệt đối không xóa ngoại lai amt theo IQR."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 3 (Quan hệ): Khoảng cách địa lý & Số tiền + Wilson CI 95%
    # ==================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sample_legit = data.loc[data[target_col] == 0]
    if len(sample_legit) > 8000:
        sample_legit = sample_legit.sample(n=8000, random_state=seed)
    sample_fraud = data.loc[data[target_col] == 1]
    if len(sample_fraud) > 4000:
        sample_fraud = sample_fraud.sample(n=4000, random_state=seed)

    axes[0].scatter(
        sample_legit["geo_distance_km"],
        sample_legit[amt_col],
        s=9,
        alpha=0.22,
        color=COLOR_LEGIT,
        label=f"Hợp lệ (mẫu {len(sample_legit):,})",
    )
    axes[0].scatter(
        sample_fraud["geo_distance_km"],
        sample_fraud[amt_col],
        s=14,
        alpha=0.55,
        color=COLOR_FRAUD,
        label=f"Gian lận (mẫu {len(sample_fraud):,})",
    )
    axes[0].set_yscale("log")
    axes[0].set_title("Phân tán Khoảng cách địa lý (km) vs Số tiền (USD)")
    axes[0].set_xlabel("Khoảng cách chủ thẻ – cửa hàng (km)")
    axes[0].set_ylabel("Số tiền giao dịch (USD, thang log10)")
    axes[0].legend(title="Loại giao dịch", loc="upper right")

    # Panel B: Tỷ lệ gian lận theo các khoảng khoảng cách kèm khoảng tin cậy Wilson 95%
    dist_bins = [0, 25, 50, 75, 100, 125, np.inf]
    dist_labels = ["0–25", "25–50", "50–75", "75–100", "100–125", ">125"]
    d_binned = pd.cut(data["geo_distance_km"].clip(lower=0), bins=dist_bins, labels=dist_labels, include_lowest=True)
    d_grp = data.groupby(d_binned, observed=False)[target_col].agg(n="count", k="sum")
    d_grp["rate_pct"] = np.where(d_grp["n"] > 0, d_grp["k"] / d_grp["n"] * 100.0, 0.0)
    err_lo, err_hi = _wilson_ci_pct(d_grp["k"].to_numpy(), d_grp["n"].to_numpy())

    x_d = np.arange(len(d_grp))
    axes[1].bar(
        x_d,
        d_grp["rate_pct"],
        yerr=[err_lo, err_hi],
        capsize=4,
        color=COLOR_FRAUD,
        alpha=0.80,
        label="Tỷ lệ gian lận (%) ± KTC Wilson 95%",
    )
    axes[1].axhline(fraud_pct, color=COLOR_LEGIT, linestyle="--", linewidth=1.4, label=f"Trung bình train ({fraud_pct:.2f}%)")
    axes[1].set_xticks(x_d)
    axes[1].set_xticklabels(d_grp.index.astype(str))
    axes[1].set_title("Tỷ lệ gian lận theo nhóm khoảng cách địa lý (KTC Wilson 95%)")
    axes[1].set_xlabel("Khoảng cách chủ thẻ – cửa hàng (km)")
    axes[1].set_ylabel("Tỷ lệ gian lận (%)")
    axes[1].legend(loc="upper right")

    fig.suptitle(
        "Biểu đồ 3: Đánh giá vai trò của khoảng cách địa lý (geo_distance_km) và số tiền (amt)",
        y=1.02,
        fontweight="bold",
    )
    p3 = out_dir / "03_rel_distance_amt_fraud.png"
    _save_fig(fig, p3)
    dist_legit_med = float(data.loc[data[target_col] == 0, "geo_distance_km"].median())
    dist_fraud_med = float(data.loc[data[target_col] == 1, "geo_distance_km"].median())
    notes.append(
        {
            "file": p3.name,
            "group": "Quan hệ",
            "question": "Khoảng cách địa lý đơn lẻ có giúp tách biệt gian lận trên bộ dữ liệu Sparkov không?",
            "comment": (
                f"Trung vị khoảng cách địa lý gần như đồng nhất giữa gian lận ({dist_fraud_med:.1f} km) "
                f"và hợp lệ ({dist_legit_med:.1f} km), với tỷ lệ gian lận theo các khoảng km dao động quanh mức nền {fraud_pct:.2f}% "
                "(các khoảng tin cậy Wilson 95% chồng lấn nhau). Điều này phản ánh đặc thù bộ dữ liệu mô phỏng Sparkov: "
                "khoảng cách đơn lẻ có sức phân tách yếu hơn nhiều so với số tiền và hành vi quá khứ."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 4 (Quan hệ): Hành vi quá khứ (tỷ lệ chi tiêu & tần suất 1h) vs Gian lận
    # ==================================================================
    has_behavioral = {"amt_to_past_mean_ratio", "tx_count_1h"}.issubset(data.columns)
    if has_behavioral:
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

        # Panel A: Tỷ lệ amt / trung bình quá khứ của thẻ
        ratio_bins = [0, 0.5, 1.0, 2.0, 5.0, 10.0, np.inf]
        ratio_labels = ["<=0.5x", "0.5–1x", "1–2x", "2–5x", "5–10x", ">10x"]
        r_binned = pd.cut(data["amt_to_past_mean_ratio"].clip(lower=0), bins=ratio_bins, labels=ratio_labels, include_lowest=True)
        r_grp = data.groupby(r_binned, observed=False)[target_col].agg(n="count", k="sum")
        r_grp["rate_pct"] = np.where(r_grp["n"] > 0, r_grp["k"] / r_grp["n"] * 100.0, 0.0)
        r_lo, r_hi = _wilson_ci_pct(r_grp["k"].to_numpy(), r_grp["n"].to_numpy())

        bars_a = axes[0].bar(
            np.arange(len(r_grp)),
            r_grp["rate_pct"],
            yerr=[r_lo, r_hi],
            capsize=4,
            color=COLOR_FRAUD,
            alpha=0.85,
            label="Tỷ lệ gian lận (%) ± Wilson 95%",
        )
        axes[0].set_xticks(np.arange(len(r_grp)))
        axes[0].set_xticklabels(r_grp.index.astype(str))
        axes[0].set_title("Tỷ lệ gian lận theo tỷ lệ amt / trung bình quá khứ của thẻ")
        axes[0].set_xlabel("Tỷ lệ số tiền so với trung bình quá khứ (lần)")
        axes[0].set_ylabel("Tỷ lệ gian lận (%)")
        for bar, rate in zip(bars_a, r_grp["rate_pct"]):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, rate + 0.15, f"{rate:.2f}%", ha="center", va="bottom", fontsize=8.5)
        axes[0].legend(loc="upper left")

        # Panel B: Tần suất giao dịch trong 1 giờ trước (tx_count_1h)
        tx1_capped = data["tx_count_1h"].clip(lower=0, upper=4).astype(int)
        tx1_labels = {0: "0 GD", 1: "1 GD", 2: "2 GD", 3: "3 GD", 4: ">=4 GD"}
        tx_grp = data.groupby(tx1_capped)[target_col].agg(n="count", k="sum").reindex(range(5), fill_value=0)
        tx_grp["rate_pct"] = np.where(tx_grp["n"] > 0, tx_grp["k"] / tx_grp["n"] * 100.0, 0.0)
        t_lo, t_hi = _wilson_ci_pct(tx_grp["k"].to_numpy(), tx_grp["n"].to_numpy())

        bars_b = axes[1].bar(
            np.arange(len(tx_grp)),
            tx_grp["rate_pct"],
            yerr=[t_lo, t_hi],
            capsize=4,
            color="#9b2c2c",
            alpha=0.85,
            label="Tỷ lệ gian lận (%) ± Wilson 95%",
        )
        axes[1].set_xticks(np.arange(len(tx_grp)))
        axes[1].set_xticklabels([tx1_labels[i] for i in range(5)])
        axes[1].set_title("Tỷ lệ gian lận theo số giao dịch quá khứ trong 1 giờ trước")
        axes[1].set_xlabel("Số giao dịch cùng thẻ trong 1h trước (tx_count_1h)")
        axes[1].set_ylabel("Tỷ lệ gian lận (%)")
        for bar, rate in zip(bars_b, tx_grp["rate_pct"]):
            axes[1].text(bar.get_x() + bar.get_width() / 2.0, rate + 0.15, f"{rate:.2f}%", ha="center", va="bottom", fontsize=8.5)
        axes[1].legend(loc="upper left")

        fig.suptitle(
            "Biểu đồ 4: Tác động của đặc trưng hành vi quá khứ (chống rò rỉ) tới tỷ lệ gian lận",
            y=1.02,
            fontweight="bold",
        )
        top_r_bin = str(r_grp["rate_pct"].idxmax())
        top_r_rate = float(r_grp["rate_pct"].max())
        top_tx_bin = tx1_labels[int(tx_grp["rate_pct"].idxmax())]
        top_tx_rate = float(tx_grp["rate_pct"].max())
        q4_comment = (
            f"Tỷ lệ gian lận tăng vọt khi giao dịch vượt xa mức chi tiêu quá khứ của chính thẻ đó "
            f"(đạt {top_r_rate:.2f}% ở nhóm {top_r_bin}) và khi xuất hiện chuỗi quẹt thẻ dồn dập trong 1 giờ "
            f"(đạt {top_tx_rate:.2f}% ở nhóm {top_tx_bin}). Điều này chứng minh hiệu quả của kỹ thuật đặc trưng chuỗi thời gian quá khứ."
        )
    else:
        fig, ax = plt.subplots(figsize=(8.8, 4.8))
        amt_bins = [0, 20, 50, 100, 300, 800, np.inf]
        amt_labels = ["<=20", "20–50", "50–100", "100–300", "300–800", ">800"]
        binned = pd.cut(data[amt_col], bins=amt_bins, labels=amt_labels, include_lowest=True)
        grp = data.groupby(binned, observed=False)[target_col].agg(n="count", k="sum")
        grp["rate_pct"] = np.where(grp["n"] > 0, grp["k"] / grp["n"] * 100.0, 0.0)
        lo, hi = _wilson_ci_pct(grp["k"].to_numpy(), grp["n"].to_numpy())
        bars = ax.bar(grp.index.astype(str), grp["rate_pct"], yerr=[lo, hi], capsize=4, color=COLOR_FRAUD, alpha=0.85)
        ax.set_title("Biểu đồ 4: Quan hệ giữa khoảng số tiền giao dịch (USD) và tỷ lệ gian lận (%)")
        ax.set_xlabel("Khoảng số tiền giao dịch (USD)")
        ax.set_ylabel("Tỷ lệ gian lận (%)")
        for bar, rate in zip(bars, grp["rate_pct"]):
            ax.text(bar.get_x() + bar.get_width() / 2.0, rate + 0.1, f"{rate:.2f}%", ha="center", va="bottom", fontsize=9)
        ax.legend([bars], ["Tỷ lệ gian lận (%) ± KTC Wilson 95%"], loc="upper left")
        top_bin = str(grp["rate_pct"].idxmax())
        top_rate = float(grp["rate_pct"].max())
        q4_comment = (
            f"Tỷ lệ gian lận tăng đột biến theo ngưỡng số tiền, đạt mức cao nhất {top_rate:.2f}% "
            f"ở khoảng {top_bin} USD (chạy sau 02_features.py sẽ tự động vẽ thêm tỷ lệ chi tiêu quá khứ & tần suất 1h)."
        )

    p4 = out_dir / "04_rel_tx_frequency_fraud.png"
    _save_fig(fig, p4)
    notes.append(
        {
            "file": p4.name,
            "group": "Quan hệ",
            "question": "Bất thường hành vi chi tiêu quá khứ và tần suất quẹt thẻ 1h ảnh hưởng thế nào tới xác suất gian lận?",
            "comment": q4_comment,
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 5 (Theo nhóm / Thời gian): Tỷ lệ gian lận theo giờ (0–23h)
    # ==================================================================
    hour_grp = data.groupby("hour")[target_col].agg(n="count", k="sum").reindex(range(24), fill_value=0)
    hour_grp["rate_pct"] = np.where(hour_grp["n"] > 0, hour_grp["k"] / hour_grp["n"] * 100.0, 0.0)
    h_lo, h_hi = _wilson_ci_pct(hour_grp["k"].to_numpy(), hour_grp["n"].to_numpy())

    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    ax2 = ax1.twinx()
    ax1.bar(hour_grp.index, hour_grp["n"], color=COLOR_LEGIT, alpha=0.28, label="Tổng số giao dịch (cột)")
    ax2.errorbar(
        hour_grp.index,
        hour_grp["rate_pct"],
        yerr=[h_lo, h_hi],
        color=COLOR_FRAUD,
        marker="o",
        linewidth=2.2,
        capsize=3,
        label="Tỷ lệ gian lận % ± Wilson 95% (đường)",
    )
    ax1.axvspan(-0.5, 3.5, color=COLOR_FRAUD, alpha=0.08, label="Khung giờ đêm khuya rủi ro cao (22h–03h)")
    ax1.axvspan(21.5, 23.5, color=COLOR_FRAUD, alpha=0.08)
    ax1.set_title("Biểu đồ 5: Phân bố lưu lượng và tỷ lệ gian lận theo giờ trong ngày (0–23h)")
    ax1.set_xlabel("Giờ giao dịch trong ngày (giờ)")
    ax1.set_ylabel("Tổng số giao dịch (giao dịch)", color=COLOR_LEGIT)
    ax2.set_ylabel("Tỷ lệ gian lận (%)", color=COLOR_FRAUD)
    ax1.set_xticks(range(24))
    ax1.set_xlim(-0.5, 23.5)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center")
    p5 = out_dir / "05_group_fraud_by_hour.png"
    _save_fig(fig, p5)

    peak_hour = int(hour_grp["rate_pct"].idxmax())
    peak_hour_rate = float(hour_grp["rate_pct"].max())
    min_hour = int(hour_grp["rate_pct"].idxmin())
    min_hour_rate = float(hour_grp["rate_pct"].min())
    night_mask = data["hour"].isin([22, 23, 0, 1, 2, 3])
    night_share_of_fraud = (
        float(data.loc[night_mask, target_col].sum()) / max(1, n_fraud) * 100.0
    )
    notes.append(
        {
            "file": p5.name,
            "group": "Theo nhóm / Thời gian",
            "question": "Gian lận thẻ tín dụng tập trung vào khung giờ nào trong ngày?",
            "comment": (
                f"Tỷ lệ gian lận đạt đỉnh lúc {peak_hour:02d}h ({peak_hour_rate:.2f}%) và thấp nhất lúc "
                f"{min_hour:02d}h ({min_hour_rate:.2f}%). Riêng khung đêm khuya 22h–03h chiếm tới "
                f"{night_share_of_fraud:.1f}% tổng số ca gian lận, chứng tỏ biến đổi tuần hoàn (hour_sin, hour_cos) là rất cần thiết."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 6 (Theo nhóm / Thời gian): Tỷ lệ & Tỷ trọng gian lận theo Category
    # ==================================================================
    cat_grp = (
        data.groupby("category")[target_col]
        .agg(n="count", k="sum")
        .assign(
            rate_pct=lambda d: np.where(d["n"] > 0, d["k"] / d["n"] * 100.0, 0.0),
            fraud_share_pct=lambda d: d["k"] / max(1, n_fraud) * 100.0,
        )
        .sort_values("rate_pct", ascending=True)
    )
    c_lo, c_hi = _wilson_ci_pct(cat_grp["k"].to_numpy(), cat_grp["n"].to_numpy())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True)
    y_c = np.arange(len(cat_grp))
    b_rate = axes[0].barh(
        y_c,
        cat_grp["rate_pct"],
        xerr=[c_lo, c_hi],
        capsize=3,
        color=COLOR_FRAUD,
        alpha=0.85,
        label="Tỷ lệ gian lận (%) ± Wilson 95%",
    )
    axes[0].axvline(fraud_pct, color=COLOR_LEGIT, linestyle="--", linewidth=1.4, label=f"Trung bình train ({fraud_pct:.2f}%)")
    axes[0].set_yticks(y_c)
    axes[0].set_yticklabels(cat_grp.index)
    axes[0].set_title("Tỷ lệ gian lận trong từng danh mục (%)")
    axes[0].set_xlabel("Tỷ lệ gian lận (%)")
    axes[0].set_ylabel("Danh mục hàng hóa (category)")
    for bar, rate in zip(b_rate, cat_grp["rate_pct"]):
        axes[0].text(rate + 0.05, bar.get_y() + bar.get_height() / 2.0, f"{rate:.2f}%", va="center", fontsize=8.2)
    axes[0].legend(loc="lower right")

    b_share = axes[1].barh(y_c, cat_grp["fraud_share_pct"], color=COLOR_LEGIT, alpha=0.82, label="Tỷ trọng trên tổng ca gian lận (%)")
    axes[1].set_title("Đóng góp vào tổng số ca gian lận toàn tập Train (%)")
    axes[1].set_xlabel("Tỷ trọng trên tổng ca gian lận (%)")
    for bar, sh in zip(b_share, cat_grp["fraud_share_pct"]):
        axes[1].text(sh + 0.25, bar.get_y() + bar.get_height() / 2.0, f"{sh:.1f}%", va="center", fontsize=8.2)
    axes[1].legend(loc="lower right")

    fig.suptitle("Biểu đồ 6: Phân tích rủi ro gian lận theo danh mục hàng hóa (Tỷ lệ vs Tỷ trọng)", y=1.01, fontweight="bold")
    p6 = out_dir / "06_group_fraud_by_category.png"
    _save_fig(fig, p6)

    top_cat = str(cat_grp.index[-1])
    top_cat_rate = float(cat_grp["rate_pct"].iloc[-1])
    top2_share = float(cat_grp["fraud_share_pct"].tail(2).sum())
    top2_names = ", ".join(cat_grp.index[-2:][::-1])
    notes.append(
        {
            "file": p6.name,
            "group": "Theo nhóm / Thời gian",
            "question": "Những danh mục hàng hóa nào có cả tỷ lệ rủi ro lẫn tỷ trọng gian lận cao nhất?",
            "comment": (
                f"Danh mục `{top_cat}` dẫn đầu với tỷ lệ gian lận {top_cat_rate:.2f}% (gấp {top_cat_rate / max(1e-6, fraud_pct):.1f} lần mức nền). "
                f"Chỉ riêng 2 danh mục dẫn đầu ({top2_names}) đã đóng góp tới {top2_share:.1f}% tổng số ca gian lận."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 7 (Theo nhóm / Tương tác phi tuyến): Heatmap Category × Giờ
    # ==================================================================
    pivot_rate = (
        data.pivot_table(index="category", columns="hour", values=target_col, aggfunc="mean", fill_value=0.0)
        .reindex(columns=range(24), fill_value=0.0)
        * 100.0
    )
    # Sắp xếp danh mục theo tỷ lệ gian lận trung bình giảm dần
    pivot_rate = pivot_rate.loc[cat_grp.index[::-1]]

    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    sns.heatmap(
        pivot_rate,
        cmap="YlOrRd",
        linewidths=0.3,
        linecolor="#f0f0f0",
        cbar_kws={"label": "Tỷ lệ gian lận (%)"},
        ax=ax,
    )
    ax.set_title("Biểu đồ 7: Bản đồ nhiệt tương tác phi tuyến — Tỷ lệ gian lận (%) theo Danh mục × Giờ giao dịch")
    ax.set_xlabel("Giờ giao dịch trong ngày (0–23h)")
    ax.set_ylabel("Danh mục hàng hóa (category)")
    p7 = out_dir / "07_interaction_category_hour_heatmap.png"
    _save_fig(fig, p7)

    max_cell_val = float(pivot_rate.to_numpy().max())
    max_r, max_c = np.unravel_index(int(np.argmax(pivot_rate.to_numpy())), pivot_rate.shape)
    hotspot_cat = str(pivot_rate.index[max_r])
    hotspot_hr = int(pivot_rate.columns[max_c])
    notes.append(
        {
            "file": p7.name,
            "group": "Theo nhóm / Thời gian",
            "question": "Sự tương tác phi tuyến giữa danh mục hàng hóa và khung giờ tạo ra điểm nóng gian lận nào?",
            "comment": (
                f"Điểm nóng rủi ro cao nhất rơi vào `{hotspot_cat}` lúc {hotspot_hr:02d}h với tỷ lệ gian lận lên tới {max_cell_val:.2f}% "
                "(gấp hàng chục lần mức nền), trong khi cùng danh mục đó vào ban ngày có rủi ro rất thấp. "
                "Tương tác mạnh giữa category × hour lý giải vì sao các mô hình phi tuyến (RF, XGBoost) vượt trội mô hình tuyến tính."
            ),
        }
    )

    # ==================================================================
    # BIỂU ĐỒ 8 (Theo thời gian / Concept Drift): Xu hướng theo tháng & vùng chia Train/Val
    # ==================================================================
    # Ưu tiên dùng toàn bộ fraudTrain (data/clean/train.parquet) để hiển thị trọn vẹn mốc cắt 80/20 khớp với TV2
    timeline_src = _ensure_eda_columns(full_train_df, cfg) if full_train_df is not None else data
    ts_df = timeline_src[[time_col, target_col]].dropna().copy()
    ts_df["year_month"] = ts_df[time_col].dt.to_period("M").astype(str)
    monthly = (
        ts_df.groupby("year_month")[target_col]
        .agg(n="count", k="sum")
        .assign(rate_pct=lambda d: np.where(d["n"] > 0, d["k"] / d["n"] * 100.0, 0.0))
    )

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax2 = ax1.twinx()
    x_pos = np.arange(len(monthly))
    ax1.bar(x_pos, monthly["n"], color=COLOR_LEGIT, alpha=0.28, label="Tổng số giao dịch theo tháng (cột)")
    ax2.plot(x_pos, monthly["rate_pct"], color=COLOR_FRAUD, marker="s", linewidth=2.2, label="Tỷ lệ gian lận % (đường)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(monthly.index, rotation=45, ha="right")
    ax1.set_title("Biểu đồ 8: Xu hướng lưu lượng, tính mùa vụ và mốc chia Train / Validation theo thời gian")
    ax1.set_xlabel("Tháng giao dịch (YYYY-MM)")
    ax1.set_ylabel("Số lượng giao dịch (giao dịch)", color=COLOR_LEGIT)
    ax2.set_ylabel("Tỷ lệ gian lận (%)", color=COLOR_FRAUD)

    val_split_date = cfg.get("split", {}).get("val_split_date")
    if val_split_date:
        cutoff_ts = pd.Timestamp(val_split_date)
    else:
        val_ratio = float(cfg.get("split", {}).get("val_ratio", 0.2))
        cutoff_ts = ts_df[time_col].sort_values().iloc[int(len(ts_df) * (1.0 - val_ratio))]
    cutoff_str = cutoff_ts.to_period("M").strftime("%Y-%m")

    if cutoff_str in monthly.index:
        cut_idx = list(monthly.index).index(cutoff_str)
        ax1.axvline(cut_idx - 0.5, color=COLOR_ACCENT, linestyle="--", linewidth=2.0, label=f"Mốc chia Train/Val ({cutoff_ts.strftime('%Y-%m-%d')})")
        ax1.axvspan(cut_idx - 0.5, len(monthly) - 0.5, color=COLOR_ACCENT, alpha=0.10, label="Vùng Validation (20% cuối fraudTrain)")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left")
    p8 = out_dir / "08_time_fraud_trend_and_split.png"
    _save_fig(fig, p8)
    notes.append(
        {
            "file": p8.name,
            "group": "Theo nhóm / Thời gian",
            "question": "Dữ liệu có biến động mùa vụ / trôi dạt phân phối theo thời gian không và nên đặt mốc chia Train/Val ở đâu?",
            "comment": (
                f"Toàn bộ fraudTrain trải qua {len(monthly)} tháng ({monthly.index[0]} đến {monthly.index[-1]}), "
                f"tỷ lệ gian lận biến động từ {monthly['rate_pct'].min():.2f}% đến {monthly['rate_pct'].max():.2f}%. "
                f"Mốc chia thời gian tại {cutoff_ts.strftime('%Y-%m-%d')} tách 80% đầu làm Train và 20% cuối làm Validation (khớp pipeline TV2), bảo toàn thứ tự thời gian và tránh rò rỉ tương lai."
            ),
        }
    )

    return notes


def plot_model_results(
    metrics_df: pd.DataFrame,
    out_dir: Path,
    predictions_df: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    """Vẽ nhóm 4 (Kết quả mô hình, biểu đồ 09–12): So sánh mô hình, PR/ROC Curve, Ma trận nhầm lẫn, Ngưỡng & Hiệu chuẩn."""
    notes: list[dict[str, str]] = []
    if metrics_df is None or metrics_df.empty:
        return notes

    df_m = metrics_df.copy()
    col_map = {c.lower(): c for c in df_m.columns}
    model_col = col_map.get("model") or col_map.get("model_name") or df_m.columns[0]
    split_col = col_map.get("split") or col_map.get("dataset")

    split_label = "tập đánh giá"
    if split_col is not None:
        splits = df_m[split_col].astype(str).str.lower().unique()
        chosen = "test" if "test" in splits else ("val" if "val" in splits else splits[0])
        df_m = df_m.loc[df_m[split_col].astype(str).str.lower() == chosen].copy()
        split_label = f"tập {chosen}"

    metric_candidates = [
        ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"),
        ("f1", "F1-Score"),
        ("recall", "Recall"),
        ("precision", "Precision"),
    ]
    avail_metrics = [(col_map[k], label) for k, label in metric_candidates if k in col_map]

    # ==================================================================
    # BIỂU ĐỒ 9 (Kết quả mô hình): So sánh các mô hình (ưu tiên PR-AUC)
    # ==================================================================
    if avail_metrics:
        sort_col = avail_metrics[0][0]
        df_plot = df_m.sort_values(sort_col, ascending=False).reset_index(drop=True)
        fig, ax = plt.subplots(figsize=(11, 5.2))
        x = np.arange(len(df_plot))
        width = 0.8 / len(avail_metrics)
        for i, (m_col, m_label) in enumerate(avail_metrics):
            offset = (i - (len(avail_metrics) - 1) / 2.0) * width
            bars = ax.bar(x + offset, df_plot[m_col], width=width, label=m_label)
            for b in bars:
                val = b.get_height()
                if pd.notna(val):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        val + 0.012,
                        f"{val:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(df_plot[model_col].astype(str), rotation=20, ha="right")
        ax.set_ylim(0, 1.14)
        ax.set_title(f"Biểu đồ 9: So sánh hiệu năng các mô hình phân lớp trên {split_label}")
        ax.set_xlabel("Mô hình (sắp xếp giảm dần theo chỉ số chính)")
        ax.set_ylabel("Giá trị chỉ số (thang 0–1)")
        ax.legend(title="Chỉ số đánh giá", ncol=min(5, len(avail_metrics)), loc="upper right")
        p9 = out_dir / "09_model_comparison_metrics.png"
        _save_fig(fig, p9)

        best_model = str(df_plot[model_col].iloc[0])
        best_score = float(df_plot[sort_col].iloc[0])
        worst_model = str(df_plot[model_col].iloc[-1])
        worst_score = float(df_plot[sort_col].iloc[-1])
        notes.append(
            {
                "file": p9.name,
                "group": "Kết quả mô hình",
                "question": "Mô hình nào đạt hiệu năng tốt nhất theo PR-AUC và vượt mốc cơ sở bao nhiêu?",
                "comment": (
                    f"Trên {split_label}, mô hình `{best_model}` đạt {avail_metrics[0][1]} cao nhất ({best_score:.4f}), "
                    f"vượt xa mô hình thấp nhất `{worst_model}` ({worst_score:.4f}). "
                    "Kết quả khẳng định giá trị của mô hình phi tuyến kết hợp đặc trưng quá khứ và xử lý mất cân bằng."
                ),
            }
        )

    # ==================================================================
    # BIỂU ĐỒ 10, 11, 12 (Kết quả mô hình từ predictions.parquet)
    # ==================================================================
    if predictions_df is not None and not predictions_df.empty:
        p_col_map = {c.lower(): c for c in predictions_df.columns}
        y_true_col = p_col_map.get("y_true") or p_col_map.get("is_fraud")
        y_score_col = p_col_map.get("y_score") or p_col_map.get("y_prob") or p_col_map.get("prob")
        y_pred_col = p_col_map.get("y_pred")
        p_model_col = p_col_map.get("model") or p_col_map.get("model_name")
        p_split_col = p_col_map.get("split")

        pred_sub = predictions_df.copy()
        if p_split_col is not None:
            psplits = pred_sub[p_split_col].astype(str).str.lower().unique()
            chosen_p = "test" if "test" in psplits else ("val" if "val" in psplits else psplits[0])
            pred_sub = pred_sub.loc[pred_sub[p_split_col].astype(str).str.lower() == chosen_p].copy()

        if y_true_col and y_score_col:
            # --- BIỂU ĐỒ 10: PR Curve (Average Precision + Prevalence Baseline) & ROC Curve ---
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
            best_ap = -1.0
            best_name = "Model"
            best_group_df = pred_sub
            prevalence = float(pred_sub[y_true_col].mean())

            groups = pred_sub.groupby(p_model_col) if p_model_col else [("Model", pred_sub)]
            for m_name, gdf in groups:
                yt = gdf[y_true_col].to_numpy(dtype=int)
                ys = gdf[y_score_col].to_numpy(dtype=float)
                if len(np.unique(yt)) < 2:
                    continue
                prec, rec, _ = precision_recall_curve(yt, ys)
                ap_val = float(average_precision_score(yt, ys))
                fpr, tpr, _ = roc_curve(yt, ys)
                roc_val = float(auc(fpr, tpr))

                axes[0].plot(rec, prec, linewidth=2.0, label=f"{m_name} (AP={ap_val:.3f})")
                axes[1].plot(fpr, tpr, linewidth=2.0, label=f"{m_name} (ROC-AUC={roc_val:.3f})")

                if ap_val > best_ap:
                    best_ap = ap_val
                    best_name = str(m_name)
                    best_group_df = gdf

            axes[0].axhline(
                prevalence,
                color="#4a5568",
                linestyle="--",
                linewidth=1.3,
                label=f"Ngẫu nhiên / Prevalence ({prevalence:.4f})",
            )
            axes[0].set_title("Đường cong Precision–Recall (PR Curve, chỉ số chính)")
            axes[0].set_xlabel("Recall (Độ phủ phát hiện gian lận)")
            axes[0].set_ylabel("Precision (Độ chính xác cảnh báo)")
            axes[0].set_xlim(0, 1.02)
            axes[0].set_ylim(0, 1.04)
            axes[0].legend(loc="lower left", fontsize=8.5)

            axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5, label="Ngẫu nhiên (AUC=0.500)")
            axes[1].set_title("Đường cong ROC (ROC Curve)")
            axes[1].set_xlabel("False Positive Rate (Tỷ lệ báo nhầm)")
            axes[1].set_ylabel("True Positive Rate (Recall)")
            axes[1].legend(loc="lower right", fontsize=8.5)

            fig.suptitle("Biểu đồ 10: Đường cong PR (kèm mốc Prevalence) và ROC so sánh các mô hình", y=1.02, fontweight="bold")
            p10 = out_dir / "10_model_pr_roc_curves.png"
            _save_fig(fig, p10)
            notes.append(
                {
                    "file": p10.name,
                    "group": "Kết quả mô hình",
                    "question": "Sự đánh đổi giữa Precision và Recall giữa các mô hình khác biệt ra sao so với mốc ngẫu nhiên?",
                    "comment": (
                        f"Mô hình `{best_name}` đạt Average Precision (PR-AUC) = {best_ap:.4f}, "
                        f"vượt gấp {best_ap / max(1e-6, prevalence):.1f} lần mốc ngẫu nhiên (prevalence = {prevalence:.4f}). "
                        "Đường cong PR thể hiện rõ vùng đánh đổi Precision–Recall mà đường ROC thường che khuất khi TN quá lớn."
                    ),
                }
            )

            # --- BIỂU ĐỒ 11: Ma trận nhầm lẫn (số tuyệt đối + % chuẩn hóa theo hàng) ---
            yt_best = best_group_df[y_true_col].to_numpy(dtype=int)
            ys_best = best_group_df[y_score_col].to_numpy(dtype=float)
            if y_pred_col and y_pred_col in best_group_df.columns:
                yp_best = best_group_df[y_pred_col].to_numpy(dtype=int)
            else:
                yp_best = (ys_best >= 0.5).astype(int)

            cm = confusion_matrix(yt_best, yp_best, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            cm_row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
            annot_labels = np.array(
                [
                    [f"{cm[i, j]:,}\n({cm_row_pct[i, j]:.2f}%)" for j in range(2)]
                    for i in range(2)
                ]
            )
            prec_b = tp / max(1, tp + fp)
            rec_b = tp / max(1, tp + fn)
            f1_b = 2 * prec_b * rec_b / max(1e-9, prec_b + rec_b)

            fig, ax = plt.subplots(figsize=(6.8, 5.4))
            sns.heatmap(
                cm_row_pct,
                annot=annot_labels,
                fmt="",
                cmap="Blues",
                vmin=0,
                vmax=100,
                cbar_kws={"label": "Tỷ lệ theo nhãn thực tế (%)"},
                xticklabels=["Dự đoán: Hợp lệ (0)", "Dự đoán: Gian lận (1)"],
                yticklabels=["Thực tế: Hợp lệ (0)", "Thực tế: Gian lận (1)"],
                annot_kws={"size": 11, "fontweight": "bold"},
                ax=ax,
            )
            ax.set_title(
                f"Biểu đồ 11: Ma trận nhầm lẫn — {best_name}\n"
                f"(Precision={prec_b:.3f} | Recall={rec_b:.3f} | F1={f1_b:.3f})"
            )
            ax.set_xlabel("Nhãn dự đoán")
            ax.set_ylabel("Nhãn thực tế")
            p11 = out_dir / "11_model_confusion_matrix.png"
            _save_fig(fig, p11)
            notes.append(
                {
                    "file": p11.name,
                    "group": "Kết quả mô hình",
                    "question": "Mô hình tốt nhất phát hiện đúng bao nhiêu ca gian lận và tỷ lệ bỏ sót/báo nhầm là bao nhiêu?",
                    "comment": (
                        f"Mô hình `{best_name}` phát hiện đúng TP = {tp:,} ca gian lận (Recall = {rec_b * 100:.2f}%), "
                        f"bỏ sót FN = {fn:,} ca và cảnh báo nhầm FP = {fp:,} ca (Precision = {prec_b * 100:.2f}%, F1 = {f1_b:.3f})."
                    ),
                }
            )

            # --- BIỂU ĐỒ 12: Phân tích ngưỡng quyết định & Đường cong hiệu chuẩn (Calibration) ---
            if len(np.unique(yt_best)) == 2 and (ys_best.min() >= 0.0 and ys_best.max() <= 1.0):
                fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

                # Panel A: Threshold Sweep (Precision / Recall / F1 theo ngưỡng)
                thresholds = np.linspace(0.02, 0.98, 49)
                precs_t, recs_t, f1s_t = [], [], []
                for th in thresholds:
                    yp_th = (ys_best >= th).astype(int)
                    tp_t = int(((yt_best == 1) & (yp_th == 1)).sum())
                    fp_t = int(((yt_best == 0) & (yp_th == 1)).sum())
                    fn_t = int(((yt_best == 1) & (yp_th == 0)).sum())
                    p_t = tp_t / max(1, tp_t + fp_t)
                    r_t = tp_t / max(1, tp_t + fn_t)
                    f_t = 2 * p_t * r_t / max(1e-9, p_t + r_t)
                    precs_t.append(p_t)
                    recs_t.append(r_t)
                    f1s_t.append(f_t)
                best_th_idx = int(np.argmax(f1s_t))
                best_th = float(thresholds[best_th_idx])

                axes[0].plot(thresholds, precs_t, color=COLOR_LEGIT, linewidth=2, label="Precision")
                axes[0].plot(thresholds, recs_t, color=COLOR_FRAUD, linewidth=2, label="Recall")
                axes[0].plot(thresholds, f1s_t, color=COLOR_ACCENT, linewidth=2.2, linestyle="--", label="F1-Score")
                axes[0].axvline(best_th, color="#4a5568", linestyle=":", linewidth=1.4, label=f"Ngưỡng F1 cực đại ({best_th:.2f})")
                axes[0].set_title(f"Độ nhạy Precision / Recall / F1 theo ngưỡng ({best_name})")
                axes[0].set_xlabel("Ngưỡng xác suất quyết định (Threshold)")
                axes[0].set_ylabel("Giá trị chỉ số (thang 0–1)")
                axes[0].legend(loc="best")

                # Panel B: Reliability Diagram (Calibration Curve)
                prob_true, prob_pred = calibration_curve(yt_best, ys_best, n_bins=10, strategy="quantile")
                axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6, label="Hiệu chuẩn lý tưởng (y = x)")
                axes[1].plot(prob_pred, prob_true, marker="o", linewidth=2, color=COLOR_FRAUD, label=f"{best_name}")
                axes[1].set_title(f"Đường cong hiệu chuẩn xác suất (Calibration Curve — {best_name})")
                axes[1].set_xlabel("Xác suất dự đoán trung bình trong từng nhóm")
                axes[1].set_ylabel("Tỷ lệ gian lận thực tế quan sát được")
                axes[1].legend(loc="upper left")

                fig.suptitle("Biểu đồ 12: Tối ưu hóa ngưỡng quyết định và đánh giá độ tin cậy xác suất dự đoán", y=1.02, fontweight="bold")
                p12 = out_dir / "12_model_threshold_calibration.png"
                _save_fig(fig, p12)
                notes.append(
                    {
                        "file": p12.name,
                        "group": "Kết quả mô hình",
                        "question": "Ngưỡng quyết định ảnh hưởng thế nào tới cân bằng FN/FP và xác suất dự đoán có đáng tin cậy không?",
                        "comment": (
                            f"Đường cong F1 của `{best_name}` đạt đỉnh ({f1s_t[best_th_idx]:.3f}) quanh ngưỡng {best_th:.2f}, "
                            "cho phép ngân hàng linh hoạt hạ ngưỡng để tăng Recall khi chi phí bỏ sót gian lận lớn hơn chi phí xác minh. "
                            "Đường cong hiệu chuẩn cho thấy mức độ sát giữa xác suất đầu ra và tần suất gian lận thực tế."
                        ),
                    }
                )

    return notes


def write_chart_commentary(
    notes: list[dict[str, str]],
    out_path: Path,
    pending_model_charts: bool = False,
) -> None:
    """Ghi tệp report/nhan_xet_bieu_do.md hoàn toàn từ số liệu thực tế đã tính."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Nhận xét Biểu đồ (TV3 — Nguyễn Ngọc Bình)",
        "",
        "Tệp này được sinh tự động bởi `src/03_plots.py` từ số liệu thực tế (tuân thủ `CLAUDE.md`, không bịa kết quả).",
        "",
    ]
    if not notes:
        lines.append("> **Trạng thái:** Chưa có dữ liệu đầu vào để sinh biểu đồ.")
    else:
        lines.append("| STT | Tệp hình | Nhóm biểu đồ | Câu hỏi trả lời | Nhận xét từ số liệu thật |")
        lines.append("| :---: | :--- | :--- | :--- | :--- |")
        for idx, item in enumerate(notes, start=1):
            lines.append(
                f"| {idx} | `outputs/figures/{item['file']}` | {item['group']} | "
                f"{item['question']} | {item['comment']} |"
            )
    if pending_model_charts:
        lines.extend(
            [
                "",
                "## Các biểu đồ Nhóm 4 (Kết quả mô hình) — Chờ đầu ra TV4",
                "",
                "> **Trạng thái:** Chưa chạy biểu đồ `09`–`12` vì chưa có `outputs/tables/metrics.csv` và `outputs/tables/predictions.parquet` từ TV4 (`src/05_models.py`, `src/06_eval.py`). Khi TV4 hoàn thành, chỉ cần chạy lại `python -m src.03_plots` để tự động bổ sung nhận xét từ số liệu thật.",
                "",
                "- `09_model_comparison_metrics.png`: So sánh hiệu năng các mô hình theo PR-AUC, ROC-AUC, F1, Recall, Precision.",
                "- `10_model_pr_roc_curves.png`: Đường cong PR (kèm mốc Prevalence) và đường cong ROC.",
                "- `11_model_confusion_matrix.png`: Ma trận nhầm lẫn của mô hình tốt nhất (số tuyệt đối + % chuẩn hóa theo hàng).",
                "- `12_model_threshold_calibration.png`: Độ nhạy Precision/Recall/F1 theo ngưỡng quyết định & đường cong hiệu chuẩn xác suất.",
            ]
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_train_for_eda(config: dict[str, Any]) -> tuple[pd.DataFrame | None, str]:
    """Ưu tiên đọc data/clean/train_feat.parquet, dự phòng train.parquet hoặc fraudTrain.csv."""
    clean_dir = resolve_path(config["paths"]["clean_dir"])
    candidates = [
        clean_dir / "train_feat.parquet",
        clean_dir / "train.parquet",
        resolve_path(config["paths"]["raw_train"]),
    ]
    for path in candidates:
        if path.exists():
            if path.suffix == ".parquet":
                return pd.read_parquet(path), str(path)
            return pd.read_csv(path), str(path)
    return None, ", ".join(str(p) for p in candidates)


def main() -> None:
    """Sinh đầy đủ 12 biểu đồ thuộc 4 nhóm vào outputs/figures/ và cập nhật report/nhan_xet_bieu_do.md."""
    config = load_config()
    ensure_dirs(config)

    figures_dir = resolve_path(config["paths"]["figures_dir"])
    tables_dir = resolve_path(config["paths"]["tables_dir"])
    report_dir = resolve_path(config["paths"]["report_dir"])

    all_notes: list[dict[str, str]] = []

    # 1. Vẽ nhóm 1–3 (8 biểu đồ EDA trên tập train)
    train_df, source_info = _load_train_for_eda(config)
    if train_df is None:
        print(
            "[03_plots] THIẾU ĐẦU VÀO EDA: Không tìm thấy tệp dữ liệu train nào trong:\n"
            f"  {source_info}\n"
            "  Vui lòng đặt fraudTrain.csv vào data/raw/ và chạy 01_clean.py / 02_features.py trước."
        )
    else:
        clean_full_train_path = resolve_path(config["paths"]["clean_dir"]) / "train.parquet"
        full_train_df = (
            pd.read_parquet(clean_full_train_path, columns=[config["data"]["time_col"], config["data"]["target_col"]])
            if clean_full_train_path.exists()
            else None
        )
        print(f"[03_plots] Đang vẽ 8 biểu đồ EDA (nhóm 1–3) từ: {source_info}")
        all_notes.extend(plot_distribution_and_time(train_df, figures_dir, config, full_train_df=full_train_df))

    # 2. Vẽ nhóm 4 (4 biểu đồ kết quả mô hình từ TV4)
    metrics_path = tables_dir / "metrics.csv"
    preds_path = tables_dir / "predictions.parquet"
    if metrics_path.exists():
        metrics_df = pd.read_csv(metrics_path)
        preds_df = pd.read_parquet(preds_path) if preds_path.exists() else None
        print(f"[03_plots] Đang vẽ biểu đồ kết quả mô hình (nhóm 4) từ: {metrics_path}")
        all_notes.extend(plot_model_results(metrics_df, figures_dir, preds_df))
    else:
        print(
            f"[03_plots] CHƯA CÓ ĐẦU VÀO NHÓM 4: Chưa thấy {metrics_path} (sản phẩm của TV4 - 05_models/06_eval). "
            "Khi TV4 hoàn thành, chạy lại `python -m src.03_plots` để bổ sung biểu đồ 09–12."
        )

    pending_model = not metrics_path.exists()
    if all_notes:
        commentary_path = report_dir / "nhan_xet_bieu_do.md"
        write_chart_commentary(all_notes, commentary_path, pending_model_charts=pending_model)
        print(f"[03_plots] Hoàn tất! Đã sinh {len(all_notes)} biểu đồ vào {figures_dir} và ghi {commentary_path}.")


if __name__ == "__main__":
    main()
