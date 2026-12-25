"""TV3 (Nguyễn Ngọc Bình) — Agent `luat-ket-hop`: Khai phá luật kết hợp & Phân tích tương quan nâng cao.

Sản phẩm bàn giao:
    - src/04_rules.py
    - outputs/tables/rules.csv (bảng luật gồm support, confidence, lift, chi2_pvalue, zhangs_metric,
      confidence_improvement, is_non_redundant, dien_giai >= 5 luật)
    - outputs/tables/feature_correlations.csv (bảng so sánh tương quan Pearson & Spearman với is_fraud)
    - outputs/figures/rules_correlation_matrix.png (heatmap Pearson + so sánh Pearson vs Spearman)
    - outputs/figures/rules_top_lift.png (top luật không dư thừa theo Lift + biểu đồ Support–Confidence–Lift)

Chuẩn học máy nâng cao & chống rò rỉ (CLAUDE.md):
    1. Toàn bộ ngưỡng rời rạc hóa (phân vị amt, ngưỡng tỷ lệ chi tiêu quá khứ), luật kết hợp và ma trận tương quan
       CHỈ được tính trên tập train (data/clean/train_feat.parquet), tuyệt đối không đụng validation/test.
    2. Bổ sung kiểm định ý nghĩa thống kê Chi-square (p-value) cho từng luật để loại trừ luật ngẫu nhiên trên dữ liệu hiếm.
    3. Tính chỉ số Confidence Improvement (Bayardo et al., 1999) để phát hiện và tách biệt luật dư thừa (redundant rules).
    4. Dùng song song tương quan Pearson (tuyến tính) và Spearman (đơn điệu, bền vững với phân bố lệch đuôi dài của dữ liệu tài chính).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from scipy import stats

from src.utils import ensure_dirs, load_config, resolve_path

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150

FRAUD_ITEM = "is_fraud=1"


def _map_time_slot(hour_series: pd.Series) -> pd.Series:
    """Ánh xạ giờ giao dịch (0–23h) thành 4 khung giờ có ý nghĩa nghiệp vụ rõ rệt."""
    h = hour_series.astype(int)
    conditions = [
        (h >= 22) | (h <= 3),
        (h >= 4) & (h <= 8),
        (h >= 9) & (h <= 17),
        (h >= 18) & (h <= 21),
    ]
    choices = [
        "gio=DemKhuya(22h-03h)",
        "gio=SangSom(04h-08h)",
        "gio=HanhChinh(09h-17h)",
        "gio=Toi(18h-21h)",
    ]
    return pd.Series(np.select(conditions, choices, default="gio=Khac"), index=hour_series.index)


def _map_age_group(age_series: pd.Series) -> pd.Series:
    """Chia độ tuổi chủ thẻ thành 4 nhóm rõ ràng."""
    bins = [-np.inf, 30, 45, 60, np.inf]
    labels = ["tuoi=<30", "tuoi=30-45", "tuoi=46-60", "tuoi=>60"]
    return pd.cut(age_series.astype(float), bins=bins, labels=labels).astype(str)


def discretize_for_rules(train_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Rời rạc hóa dữ liệu thành bảng nhị phân (CHỈ tính ngưỡng trên tập train).

    Các nhóm thuộc tính rời rạc hóa:
        1. Số tiền (amt): 5 mức theo phân vị [50%, 75%, 90%, 97%] của tập train để tách tốt vùng tiền gian lận (~$300 & ~$900).
        2. Khung giờ giao dịch (hour): 4 khung nghiệp vụ (nhấn mạnh đêm khuya 22h–03h).
        3. Nhóm tuổi chủ thẻ (age): <30, 30–45, 46–60, >60.
        4. Danh mục hàng hóa (category): từng nhóm ngành hàng.
        5. Cờ hành vi quá khứ (tùy chọn nếu có từ TV2): chi tiêu đột biến (> phân vị 95% train) và tần suất 1h >= 2 GD.
    """
    amt_col = config["data"]["amount_col"]
    time_col = config["data"]["time_col"]
    target_col = config["data"]["target_col"]

    df = train_df.copy()

    # 1. Rời rạc hóa số tiền (amt) thành 5 tầng theo phân vị CHỈ tính trên train
    q50, q75, q90, q97 = df[amt_col].quantile([0.50, 0.75, 0.90, 0.97]).tolist()
    amt_bins = [-np.inf, q50, q75, q90, q97, np.inf]
    if len(set(amt_bins)) < len(amt_bins):
        amt_cat = "amt=" + pd.qcut(df[amt_col], q=4, duplicates="drop").astype(str)
    else:
        amt_labels = [
            f"amt=Thap(<=${q50:.0f})",
            f"amt=TrungBinh(${q50:.0f}-${q75:.0f})",
            f"amt=Cao(${q75:.0f}-${q90:.0f})",
            f"amt=RatCao(${q90:.0f}-${q97:.0f})",
            f"amt=CucCao(>${q97:.0f})",
        ]
        amt_cat = pd.cut(df[amt_col], bins=amt_bins, labels=amt_labels).astype(str)

    # 2. Khung giờ giao dịch
    if "hour" in df.columns:
        hour_s = df["hour"]
    else:
        hour_s = pd.to_datetime(df[time_col], errors="coerce").dt.hour
    time_cat = _map_time_slot(hour_s)

    # 3. Nhóm tuổi chủ thẻ
    if "age" in df.columns:
        age_s = df["age"]
    elif "dob" in df.columns and time_col in df.columns:
        dt_tx = pd.to_datetime(df[time_col], errors="coerce")
        dt_dob = pd.to_datetime(df["dob"], errors="coerce")
        age_s = (dt_tx - dt_dob).dt.days / 365.25
    else:
        age_s = pd.Series(np.nan, index=df.index)
    age_cat = _map_age_group(age_s.fillna(age_s.median() if age_s.notna().any() else 40.0))

    # 4. Danh mục hàng hóa
    cat_s = "cat=" + df["category"].astype(str)

    discrete_df = pd.DataFrame(
        {
            "amt_group": amt_cat,
            "time_slot": time_cat,
            "age_group": age_cat,
            "category": cat_s,
        },
        index=df.index,
    )
    bin_df = pd.get_dummies(discrete_df, prefix="", prefix_sep="", dtype=bool)

    # 5. Bổ sung 2 cờ hành vi quá khứ (nếu đã có từ 02_features.py) — ngưỡng fit CHỈ trên train
    if "amt_to_past_mean_ratio" in df.columns:
        ratio_q95 = float(df["amt_to_past_mean_ratio"].quantile(0.95))
        bin_df[f"chi_tieu_dot_bien(>{ratio_q95:.1f}x)"] = (
            df["amt_to_past_mean_ratio"] > ratio_q95
        ).to_numpy(dtype=bool)

    if "tx_count_1h" in df.columns:
        bin_df["tan_suat_1h(>=2GD)"] = (df["tx_count_1h"] >= 2).to_numpy(dtype=bool)

    # Cột mục tiêu vế phải
    bin_df[FRAUD_ITEM] = (df[target_col].astype(int) == 1).to_numpy(dtype=bool)
    return bin_df


def _chi2_and_zhang(
    n_total: int, n_x: int, n_y: int, n_xy: int
) -> tuple[float, float, float]:
    """Tính thống kê kiểm định Chi-square (p-value) và chỉ số Zhang cho luật X => Y.

    Bảng chéo 2x2:
        [[n_xy,          n_x - n_xy],
         [n_y - n_xy,    n_total - n_x - n_y + n_xy]]
    """
    a = max(0, n_xy)
    b = max(0, n_x - n_xy)
    c = max(0, n_y - n_xy)
    d = max(0, n_total - a - b - c)

    table = np.array([[a, b], [c, d]], dtype=float)
    if table.min() < 0 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
        chi2_stat, p_val = 0.0, 1.0
    else:
        chi2_stat, p_val, _, _ = stats.chi2_contingency(table, correction=True)

    # Chỉ số Zhang thuộc [-1, 1]: đo độ kết hợp bất đối xứng chuẩn hóa, bền vững khi lớp Y hiếm
    p_x = n_x / max(1, n_total)
    p_y = n_y / max(1, n_total)
    p_xy = n_xy / max(1, n_total)
    num = p_xy - p_x * p_y
    denom = max(p_xy * (1.0 - p_y), p_y * (p_x - p_xy))
    zhang = (num / denom) if denom > 0 else 0.0
    return float(chi2_stat), float(p_val), float(zhang)


def _compute_confidence_improvement(rules_raw: pd.DataFrame) -> np.ndarray:
    """Tính Confidence Improvement (Bayardo et al., 1999) để phát hiện luật dư thừa.

    Với mỗi luật X => Y:
        improvement(X => Y) = conf(X => Y) - max_{S ⊂ X, S ≠ ∅} conf(S => Y)
    Nếu improvement <= 0 nghĩa là thêm điều kiện vào vế trái KHÔNG làm tăng độ tin cậy so với luật con ngắn hơn.
    """
    conf_lookup: dict[frozenset[str], float] = {
        ant: float(conf) for ant, conf in zip(rules_raw["antecedents"], rules_raw["confidence"])
    }
    improvements: list[float] = []
    for ant, conf in zip(rules_raw["antecedents"], rules_raw["confidence"]):
        sub_confs = [
            sub_conf
            for sub_ant, sub_conf in conf_lookup.items()
            if len(sub_ant) < len(ant) and sub_ant.issubset(ant)
        ]
        best_sub = max(sub_confs) if sub_confs else 0.0
        improvements.append(float(conf) - best_sub)
    return np.asarray(improvements, dtype=float)


def _format_rule_explanation(
    antecedents: str,
    support: float,
    confidence: float,
    lift: float,
    fraud_count: int,
    antecedent_count: int,
    p_val: float,
) -> str:
    """Sinh câu diễn giải tiếng Việt chuẩn định lượng + ý nghĩa thống kê cho từng luật gian lận."""
    sig_text = "có ý nghĩa thống kê rất cao (p < 0.001)" if p_val < 1e-3 else f"p = {p_val:.4f}"
    return (
        f"Khi giao dịch thỏa [{antecedents}] ({antecedent_count:,} GD trên train, trong đó {fraud_count:,} ca gian lận), "
        f"xác suất gian lận đạt {confidence * 100:.2f}% — cao gấp {lift:.2f} lần tỷ lệ gian lận nền "
        f"(support = {support * 100:.3f}%, kiểm định Chi-square {sig_text})."
    )


def mine_fraud_rules(bin_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Chạy FP-growth/Apriori (mlxtend), lọc luật có vế phải là gian lận, kiểm định thống kê & xếp theo lift."""
    rules_cfg = config.get("rules", {})
    algorithm = str(rules_cfg.get("algorithm", "fpgrowth")).lower()
    min_support = float(rules_cfg.get("min_support", 0.001))
    min_confidence = float(rules_cfg.get("min_confidence", 0.1))
    min_lift = float(rules_cfg.get("min_lift", 1.5))

    if FRAUD_ITEM not in bin_df.columns:
        raise ValueError(f"Bảng nhị phân thiếu cột mục tiêu `{FRAUD_ITEM}`.")

    n_total = len(bin_df)
    n_fraud_total = int(bin_df[FRAUD_ITEM].sum())

    if algorithm == "apriori":
        freq_items = apriori(bin_df, min_support=min_support, use_colnames=True, max_len=4)
    else:
        freq_items = fpgrowth(bin_df, min_support=min_support, use_colnames=True, max_len=4)

    out_cols = [
        "antecedents",
        "consequents",
        "antecedent_count",
        "fraud_count",
        "support",
        "confidence",
        "lift",
        "zhangs_metric",
        "confidence_improvement",
        "is_non_redundant",
        "chi2_stat",
        "chi2_pvalue",
        "leverage",
        "conviction",
        "dien_giai",
    ]
    if freq_items.empty:
        return pd.DataFrame(columns=out_cols)

    all_rules = association_rules(
        freq_items, metric="confidence", min_threshold=min_confidence
    )
    if all_rules.empty:
        return pd.DataFrame(columns=out_cols)

    # Lọc chính xác luật có vế phải là {is_fraud=1} và lift >= min_lift
    target_set = frozenset({FRAUD_ITEM})
    fraud_rules = all_rules.loc[
        (all_rules["consequents"] == target_set) & (all_rules["lift"] >= min_lift)
    ].copy()

    if fraud_rules.empty:
        return pd.DataFrame(columns=out_cols)

    # Tính số lượng tuyệt đối, kiểm định Chi-square, Zhang's metric và Confidence Improvement
    ant_counts = np.rint(fraud_rules["antecedent support"].to_numpy() * n_total).astype(int)
    fraud_counts = np.rint(fraud_rules["support"].to_numpy() * n_total).astype(int)

    chi2_list, pval_list, zhang_list = [], [], []
    for nx, nxy in zip(ant_counts, fraud_counts):
        c2, pv, zh = _chi2_and_zhang(n_total, int(nx), n_fraud_total, int(nxy))
        chi2_list.append(c2)
        pval_list.append(pv)
        zhang_list.append(zh)

    fraud_rules["antecedent_count"] = ant_counts
    fraud_rules["fraud_count"] = fraud_counts
    fraud_rules["chi2_stat"] = chi2_list
    fraud_rules["chi2_pvalue"] = pval_list
    fraud_rules["zhangs_metric"] = zhang_list
    fraud_rules["confidence_improvement"] = _compute_confidence_improvement(fraud_rules)
    fraud_rules["is_non_redundant"] = fraud_rules["confidence_improvement"] > 0.01

    # Sắp xếp ưu tiên: luật không dư thừa + lift cao + confidence cao + support cao
    fraud_rules = fraud_rules.sort_values(
        ["is_non_redundant", "lift", "confidence", "support"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    fraud_rules["antecedents"] = fraud_rules["antecedents"].apply(
        lambda s: " & ".join(sorted(s))
    )
    fraud_rules["consequents"] = FRAUD_ITEM
    fraud_rules["dien_giai"] = [
        _format_rule_explanation(ant, sup, conf, lift, fc, ac, pv)
        for ant, sup, conf, lift, fc, ac, pv in zip(
            fraud_rules["antecedents"],
            fraud_rules["support"],
            fraud_rules["confidence"],
            fraud_rules["lift"],
            fraud_rules["fraud_count"],
            fraud_rules["antecedent_count"],
            fraud_rules["chi2_pvalue"],
        )
    ]

    keep_cols = [c for c in out_cols if c in fraud_rules.columns]
    return fraud_rules[keep_cols]


def analyze_and_plot_correlations(
    train_df: pd.DataFrame,
    fig_out_path: Path,
    table_out_path: Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Tính tương quan song song Pearson & Spearman trên tập train, xuất CSV và vẽ hình 2 khung."""
    target_col = config["data"]["target_col"]
    preferred_cols = [
        "amt",
        "log_amt",
        "tx_sum_1h",
        "tx_count_1h",
        "tx_sum_24h",
        "tx_count_24h",
        "amt_to_past_mean_ratio",
        "past_amt_mean",
        "past_tx_count",
        "time_since_prev_tx_sec",
        "hour",
        "hour_cos",
        "age",
        "geo_distance_km",
        "log_city_pop",
        target_col,
    ]
    num_cols = [c for c in preferred_cols if c in train_df.columns]
    if len(num_cols) < 3:
        forbidden = set(config["data"].get("forbidden_feature_cols", [])) - {target_col}
        num_cols = [
            c
            for c in train_df.select_dtypes(include=[np.number]).columns
            if c not in forbidden and not c.startswith("ohe_")
        ][:15]
        if target_col in train_df.columns and target_col not in num_cols:
            num_cols.append(target_col)

    sub_df = train_df[num_cols].copy()
    pearson_mat = sub_df.corr(method="pearson", numeric_only=True)
    spearman_mat = sub_df.corr(method="spearman", numeric_only=True)

    # Tạo bảng so sánh Pearson vs Spearman giữa từng đặc trưng và nhãn is_fraud
    feat_cols = [c for c in num_cols if c != target_col]
    y_arr = sub_df[target_col].to_numpy(dtype=float)
    rows = []
    for col in feat_cols:
        x_arr = sub_df[col].to_numpy(dtype=float)
        valid = np.isfinite(x_arr) & np.isfinite(y_arr)
        if valid.sum() > 2 and np.std(x_arr[valid]) > 0 and np.std(y_arr[valid]) > 0:
            p_r, p_pval = stats.pearsonr(x_arr[valid], y_arr[valid])
            s_r, s_pval = stats.spearmanr(x_arr[valid], y_arr[valid])
        else:
            p_r, p_pval, s_r, s_pval = 0.0, 1.0, 0.0, 1.0
        rows.append(
            {
                "feature": col,
                "pearson_r": float(p_r),
                "pearson_pvalue": float(p_pval),
                "spearman_rho": float(s_r),
                "spearman_pvalue": float(s_pval),
                "abs_max_corr": max(abs(float(p_r)), abs(float(s_r))),
            }
        )
    corr_summary = (
        pd.DataFrame(rows)
        .sort_values("abs_max_corr", ascending=False)
        .reset_index(drop=True)
    )
    table_out_path.parent.mkdir(parents=True, exist_ok=True)
    corr_summary.to_csv(table_out_path, index=False, encoding="utf-8-sig")

    # Vẽ hình 2 khung: (Trái) Ma trận tương quan Pearson; (Phải) So sánh Pearson vs Spearman với is_fraud
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    sns.heatmap(
        pearson_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.35,
        annot_kws={"size": 7.5},
        ax=axes[0],
    )
    axes[0].set_title("A. Ma trận tương quan Pearson giữa các đặc trưng số (tập Train)")
    axes[0].set_xlabel("Đặc trưng")
    axes[0].set_ylabel("Đặc trưng")

    plot_c = corr_summary.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot_c))
    h = 0.38
    axes[1].barh(y_pos + h / 2, plot_c["pearson_r"], height=h, color="#2b6cb0", label="Pearson r (tuyến tính)")
    axes[1].barh(y_pos - h / 2, plot_c["spearman_rho"], height=h, color="#c53030", alpha=0.85, label="Spearman ρ (đơn điệu / phi tham số)")
    axes[1].axvline(0.0, color="#4a5568", linewidth=1.0)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(plot_c["feature"])
    axes[1].set_title("B. So sánh tương quan Pearson vs Spearman với nhãn is_fraud")
    axes[1].set_xlabel("Hệ số tương quan (r / ρ)")
    axes[1].set_ylabel("Đặc trưng")
    axes[1].legend(loc="lower right")

    fig.suptitle("Phân tích tương quan đặc trưng trên tập Train (Pearson & Spearman)", y=1.01, fontweight="bold")
    fig_out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return corr_summary


def plot_top_rules(rules_df: pd.DataFrame, out_path: Path, top_k: int = 10) -> None:
    """Vẽ biểu đồ 2 khung: Top K luật không dư thừa theo Lift & phân tán Support–Confidence–Lift."""
    if rules_df.empty:
        return

    # Ưu tiên hiển thị luật không dư thừa trong Panel A
    non_red = rules_df.loc[rules_df["is_non_redundant"]] if "is_non_redundant" in rules_df.columns else rules_df
    top_source = non_red if len(non_red) >= 3 else rules_df
    top = top_source.head(top_k).iloc[::-1].reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, max(5.2, 0.52 * len(top) + 1.8)), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Top K luật theo Lift
    bars = axes[0].barh(top["antecedents"], top["lift"], color="#c53030", alpha=0.88)
    axes[0].axvline(1.0, color="#4a5568", linestyle="--", linewidth=1.2, label="Mốc độc lập (Lift = 1.0)")
    for bar, conf, supp, fc in zip(bars, top["confidence"], top["support"], top["fraud_count"]):
        lift_val = bar.get_width()
        axes[0].text(
            lift_val + top["lift"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"Lift={lift_val:.1f} | Conf={conf * 100:.1f}% | n={int(fc):,}",
            va="center",
            fontsize=8.2,
        )
    axes[0].set_xlim(0, top["lift"].max() * 1.48)
    axes[0].set_title(f"A. Top {len(top)} luật gian lận (ưu tiên không dư thừa) xếp theo Lift")
    axes[0].set_xlabel("Chỉ số Lift (lần so với tỷ lệ gian lận nền)")
    axes[0].set_ylabel("Tập điều kiện vế trái (Antecedents)")
    axes[0].legend(loc="lower right")

    # Panel B: Biểu đồ phân tán Support (%) vs Confidence (%) tô màu theo Lift
    sizes = np.clip(rules_df["fraud_count"].to_numpy(dtype=float), 20.0, None)
    size_scaled = 35.0 + 260.0 * (sizes / max(1.0, sizes.max()))
    sc = axes[1].scatter(
        rules_df["support"] * 100.0,
        rules_df["confidence"] * 100.0,
        s=size_scaled,
        c=rules_df["lift"],
        cmap="YlOrRd",
        edgecolors="#2d3748",
        linewidth=0.6,
        alpha=0.85,
    )
    cbar = fig.colorbar(sc, ax=axes[1])
    cbar.set_label("Chỉ số Lift")
    axes[1].set_title("B. Phân bố toàn bộ luật gian lận: Support vs Confidence vs Lift")
    axes[1].set_xlabel("Support (% trên tổng giao dịch tập Train)")
    axes[1].set_ylabel("Confidence (% xác suất gian lận khi thỏa điều kiện)")

    fig.suptitle("Khai phá luật kết hợp dẫn đến gian lận (FP-growth, CHỈ trên tập Train)", y=1.01, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Khai phá luật kết hợp, kiểm định thống kê & phân tích tương quan trên tập train."""
    config = load_config()
    ensure_dirs(config)

    clean_dir = resolve_path(config["paths"]["clean_dir"])
    tables_dir = resolve_path(config["paths"]["tables_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])

    train_feat_path = clean_dir / "train_feat.parquet"
    if not train_feat_path.exists():
        print(
            f"[04_rules] THIẾU ĐẦU VÀO: Không tìm thấy `{train_feat_path}`.\n"
            "  Vui lòng chạy pipeline TV2 (`python -m src.01_clean` và `python -m src.02_features`) trước.\n"
            "  Lưu ý: Tuyệt đối không dùng tập validation hay test để rời rạc hóa hay khai phá luật."
        )
        return

    print(f"[04_rules] Đang đọc tập train: {train_feat_path}")
    train_df = pd.read_parquet(train_feat_path)

    print("[04_rules] Bước 1/3: Rời rạc hóa dữ liệu (ngưỡng fit CHỈ trên train)...")
    bin_df = discretize_for_rules(train_df, config)

    print("[04_rules] Bước 2/3: Chạy khai phá luật kết hợp, kiểm định Chi-square & lọc dư thừa...")
    rules_df = mine_fraud_rules(bin_df, config)
    rules_out = tables_dir / "rules.csv"
    rules_df.to_csv(rules_out, index=False, encoding="utf-8-sig")
    n_non_red = int(rules_df["is_non_redundant"].sum()) if "is_non_redundant" in rules_df.columns else 0
    print(f"[04_rules] Đã lưu {len(rules_df)} luật gian lận ({n_non_red} luật không dư thừa) vào {rules_out}")

    if not rules_df.empty:
        print("\n--- Top 5 luật kết hợp gian lận tiêu biểu (ưu tiên không dư thừa, theo Lift) ---")
        for i, row in rules_df.head(5).iterrows():
            print(f"{i + 1}. {row['antecedents']} => is_fraud=1")
            print(f"   {row['dien_giai']}")
            print(
                f"   Zhang={row['zhangs_metric']:.3f} | Conf_Improvement={row['confidence_improvement']:+.3f} | "
                f"Non-redundant={row['is_non_redundant']}"
            )

    print("\n[04_rules] Bước 3/3: Tính tương quan Pearson & Spearman + xuất biểu đồ...")
    corr_fig_out = figures_dir / "rules_correlation_matrix.png"
    corr_tbl_out = tables_dir / "feature_correlations.csv"
    analyze_and_plot_correlations(train_df, corr_fig_out, corr_tbl_out, config)

    top_rules_out = figures_dir / "rules_top_lift.png"
    plot_top_rules(rules_df, top_rules_out)
    print(f"[04_rules] Hoàn tất! Kết quả lưu tại {rules_out}, {corr_tbl_out}, {corr_fig_out}, {top_rules_out}.")


if __name__ == "__main__":
    main()
