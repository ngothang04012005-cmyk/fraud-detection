"""TV1 (Ngô Văn Thắng) — B1: Đọc, xử lý trùng lặp, EDA và chia dữ liệu theo thời gian (60/20/20).

Yêu cầu Đề 1:
    - Sắp xếp theo `Time` (không xáo trộn); 60% đầu = train, 20% tiếp = val, 20% cuối = test.
    - Kiểm tra và xử lý các dòng trùng lặp hoàn toàn, không để hai bản trùng nằm ở hai tập khác nhau.
    - Chuẩn hóa Z-score CHỈ khớp (fit) trên tập train rồi áp dụng cho val và test.
    - Xuất từ điển dữ liệu, bảng tổng hợp tập chia, đặc tả bài toán/chi phí và >= 4 hình EDA.
    - Dùng `SEED = 2045` cho mọi bước ngẫu nhiên.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import DATA_DIR, DEFAULT_SEED, RESULTS_FIGURES_DIR, RESULTS_TABLES_DIR, ensure_result_dirs  # noqa: E402

FEATURE_COLUMNS: list[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COLUMN: str = "Class"
EXPECTED_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]
PROCESSED_SPLITS_PATH: Path = DATA_DIR / "processed_splits.npz"


def _validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra đủ 31 cột chuẩn ULB, không thiếu giá trị và chuẩn hóa kiểu nhãn Class."""
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu cột bắt buộc trong bộ dữ liệu ULB: {missing_cols}")

    out = df[EXPECTED_COLUMNS].copy()
    na_total = int(out.isna().sum().sum())
    if na_total > 0:
        raise ValueError(f"Phát hiện {na_total} giá trị thiếu (NaN) trong dữ liệu đầu vào.")

    out[TARGET_COLUMN] = pd.to_numeric(out[TARGET_COLUMN], errors="raise").astype(np.int64)
    unique_classes = set(out[TARGET_COLUMN].unique().tolist())
    if not unique_classes.issubset({0, 1}):
        raise ValueError(f"Nhãn Class chứa giá trị ngoài {{0, 1}}: {sorted(unique_classes)}")
    return out


def inspect_raw_and_clean(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Đọc tệp gốc, thống kê số dòng trùng lặp chính xác và trả về bản đã làm sạch."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu tại `{data_path}`. "
            "Hãy chạy `python data/download_data.py` trước."
        )

    df_raw = _validate_schema(pd.read_csv(data_path))
    n_raw = int(len(df_raw))
    n_fraud_raw = int((df_raw[TARGET_COLUMN] == 1).sum())
    dup_mask = df_raw.duplicated(keep="first")
    n_duplicates = int(dup_mask.sum())
    n_dup_fraud = int((df_raw.loc[dup_mask, TARGET_COLUMN] == 1).sum())

    df_clean = df_raw.drop_duplicates(keep="first").reset_index(drop=True)
    meta: dict[str, Any] = {
        "n_raw": n_raw,
        "n_fraud_raw": n_fraud_raw,
        "n_duplicates_removed": n_duplicates,
        "n_dup_fraud_removed": n_dup_fraud,
        "n_clean": int(len(df_clean)),
        "n_fraud_clean": int((df_clean[TARGET_COLUMN] == 1).sum()),
    }
    return df_raw, df_clean, meta


def load_and_clean(data_path: Path) -> pd.DataFrame:
    """Đọc data/creditcard.csv, kiểm tra giá trị thiếu và loại bỏ bản ghi trùng lặp hoàn toàn."""
    _, df_clean, _ = inspect_raw_and_clean(data_path)
    return df_clean


def _cross_split_duplicate_count(a: pd.DataFrame, b: pd.DataFrame) -> int:
    """Đếm số bản ghi trùng lặp chính xác cùng xuất hiện ở cả hai tập dữ liệu."""
    hashes_a = set(pd.util.hash_pandas_object(a[EXPECTED_COLUMNS], index=False).tolist())
    hashes_b = set(pd.util.hash_pandas_object(b[EXPECTED_COLUMNS], index=False).tolist())
    return len(hashes_a & hashes_b)


def split_temporal_60_20_20(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sắp xếp tăng dần theo `Time` và chia không xáo trộn theo tỉ lệ 60% / 20% / 20%."""
    if len(df) < 5:
        raise ValueError("Cần ít nhất 5 bản ghi để chia 60/20/20.")

    df_sorted = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(0.60 * n)
    n_val = int(0.20 * n)

    train_df = df_sorted.iloc[:n_train].reset_index(drop=True)
    val_df = df_sorted.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = df_sorted.iloc[n_train + n_val :].reset_index(drop=True)

    assert float(train_df["Time"].max()) <= float(val_df["Time"].min()), (
        "Rò rỉ thời gian: max(Time_train) > min(Time_val)."
    )
    assert float(val_df["Time"].max()) <= float(test_df["Time"].min()), (
        "Rò rỉ thời gian: max(Time_val) > min(Time_test)."
    )

    overlap_tv = _cross_split_duplicate_count(train_df, val_df)
    overlap_tt = _cross_split_duplicate_count(train_df, test_df)
    overlap_vt = _cross_split_duplicate_count(val_df, test_df)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, (
        f"Phát hiện trùng lặp bắc cầu giữa các tập: tv={overlap_tv}, tt={overlap_tt}, vt={overlap_vt}."
    )
    return train_df, val_df, test_df


def fit_transform_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_npz_path: Path = PROCESSED_SPLITS_PATH,
) -> dict[str, np.ndarray]:
    """Khớp chuẩn hóa Z-score (ddof=0) CHỈ trên tập train và lưu mảng đã chia ra tệp .npz."""
    X_train_raw = train_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    X_val_raw = val_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    X_test_raw = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)

    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    scaler_mean = np.mean(X_train_raw, axis=0)
    scaler_std = np.std(X_train_raw, axis=0, ddof=0)
    scaler_std = np.where(scaler_std > 1e-12, scaler_std, 1.0)

    X_train_scaled = (X_train_raw - scaler_mean) / scaler_std
    X_val_scaled = (X_val_raw - scaler_mean) / scaler_std
    X_test_scaled = (X_test_raw - scaler_mean) / scaler_std

    payload: dict[str, np.ndarray] = {
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_test_scaled": X_test_scaled,
        "X_train_raw": X_train_raw,
        "X_val_raw": X_val_raw,
        "X_test_raw": X_test_raw,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "scaler_mean": scaler_mean,
        "scaler_std": scaler_std,
        "feature_names": np.array(FEATURE_COLUMNS),
    }

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz_path, **payload)
    return payload


def _describe_column(col: str) -> tuple[str, str]:
    """Trả về vai trò và mô tả nghiệp vụ cho từng cột trong bộ dữ liệu ULB."""
    if col == "Time":
        return "feature", "Số giây trôi qua kể từ giao dịch đầu tiên trong tập dữ liệu (48 giờ)."
    if col == "Amount":
        return "feature", "Giá trị giao dịch tính bằng EUR (cần cho hàm chi phí bất đối xứng R2)."
    if col == TARGET_COLUMN:
        return "target", "Nhãn mục tiêu nhị phân: 1 = gian lận (fraud), 0 = hợp lệ (legitimate)."
    return "feature", f"Thành phần chính ẩn danh {col} thu được sau biến đổi PCA từ dữ liệu thẻ gốc."


def _export_tables(
    df_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    meta: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int,
) -> list[Path]:
    """Xuất bảng từ điển dữ liệu, thống kê các tập chia và đặc tả bài toán/chi phí."""
    dict_rows: list[dict[str, Any]] = []
    for col in EXPECTED_COLUMNS:
        role, desc = _describe_column(col)
        series = train_df[col]
        dict_rows.append(
            {
                "column": col,
                "dtype": str(df_clean[col].dtype),
                "role": role,
                "missing_count": int(df_raw[col].isna().sum()),
                "train_mean": round(float(series.mean()), 6),
                "train_std": round(float(series.std(ddof=0)), 6),
                "train_min": round(float(series.min()), 6),
                "train_median": round(float(series.median()), 6),
                "train_max": round(float(series.max()), 6),
                "description": desc,
            }
        )
    path_dict = RESULTS_TABLES_DIR / "table_1_0_data_dictionary.csv"
    pd.DataFrame(dict_rows).to_csv(path_dict, index=False, encoding="utf-8-sig")

    split_specs = [
        ("raw", df_raw, 0, 0),
        ("deduplicated", df_clean, meta["n_duplicates_removed"], 0),
        ("train_60pct", train_df, 0, 0),
        ("val_20pct", val_df, 0, 0),
        ("test_20pct", test_df, 0, 0),
    ]
    split_rows: list[dict[str, Any]] = []
    for name, part, dups_removed, overlap in split_specs:
        n_rows = int(len(part))
        n_fraud = int((part[TARGET_COLUMN] == 1).sum())
        fraud_amt_sum = float(part.loc[part[TARGET_COLUMN] == 1, "Amount"].sum())
        split_rows.append(
            {
                "split": name,
                "n_rows": n_rows,
                "n_fraud": n_fraud,
                "fraud_rate_pct": round(100.0 * n_fraud / max(n_rows, 1), 6),
                "time_min_s": round(float(part["Time"].min()), 2),
                "time_max_s": round(float(part["Time"].max()), 2),
                "amount_fraud_sum": round(fraud_amt_sum, 2),
                "exact_duplicates_removed": dups_removed,
                "cross_split_overlap": overlap,
            }
        )
    path_split = RESULTS_TABLES_DIR / "table_1_1_split_summary.csv"
    pd.DataFrame(split_rows).to_csv(path_split, index=False, encoding="utf-8-sig")

    problem_rows = [
        {
            "item": "task_type",
            "specification": "Phân loại nhị phân (1 = giao dịch gian lận, 0 = hợp lệ) trên dữ liệu cực mất cân bằng.",
        },
        {
            "item": "dataset",
            "specification": "ULB Credit Card Fraud Detection (OpenML data_id=1597), 284.807 dòng gốc, 30 đặc trưng + Class.",
        },
        {
            "item": "temporal_split_contract",
            "specification": "Loại trùng lặp hoàn toàn trước khi chia 60/20/20 tăng dần theo Time; chuẩn hóa fit chỉ trên train.",
        },
        {
            "item": "cost_formula_R2",
            "specification": "Chi phí(tau) = sum(Amount_FN) + c * N_alert với c thuộc {2, 5, 10} (EUR); chọn tau* chỉ trên val.",
        },
        {
            "item": "primary_metric_R1",
            "specification": "Average Precision (AP / PR-AUC) là chỉ số chính; kèm ROC-AUC và Precision/Recall@0.1%, 0.5%, 1.0%.",
        },
        {
            "item": "reproducibility_seed",
            "specification": f"SEED = 2026 + 19 = {seed}; tập test chỉ đánh giá duy nhất 1 lần ở giai đoạn cuối.",
        },
    ]
    path_spec = RESULTS_TABLES_DIR / "table_1_2_problem_and_cost_spec.csv"
    pd.DataFrame(problem_rows).to_csv(path_spec, index=False, encoding="utf-8-sig")
    return [path_dict, path_split, path_spec]


def _fisher_scores_v_features(train_df: pd.DataFrame) -> list[tuple[str, float]]:
    """Tính Fisher score trên tập train để chọn top đặc trưng V1–V28 cho trực quan hóa EDA."""
    y = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    pos_mask = y == 1
    neg_mask = ~pos_mask
    scores: list[tuple[str, float]] = []
    for i in range(1, 29):
        col = f"V{i}"
        vals = train_df[col].to_numpy(dtype=np.float64)
        mu1 = float(np.mean(vals[pos_mask]))
        mu0 = float(np.mean(vals[neg_mask]))
        var1 = float(np.var(vals[pos_mask], ddof=0))
        var0 = float(np.var(vals[neg_mask], ddof=0))
        fisher = ((mu1 - mu0) ** 2) / (var1 + var0 + 1e-12)
        scores.append((col, fisher))
    scores.sort(key=lambda item: item[1], reverse=True)
    return scores


def _export_eda_figures(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> list[Path]:
    """Xuất 4 hình EDA chuẩn vào results/figures/ chỉ dùng thống kê trên train/các tập chia hợp lệ."""
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.25})
    created: list[Path] = []

    # Hình 1.1: Mất cân bằng lớp trên 3 tập chia (thang log)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    labels = ["Train (60%)", "Validation (20%)", "Test (20%)"]
    splits = [train_df, val_df, test_df]
    legit_counts = [int((s[TARGET_COLUMN] == 0).sum()) for s in splits]
    fraud_counts = [int((s[TARGET_COLUMN] == 1).sum()) for s in splits]
    x = np.arange(len(labels))
    width = 0.36
    b0 = ax.bar(x - width / 2, legit_counts, width, label="Hợp lệ (Class = 0)", color="#2b6cb0")
    b1 = ax.bar(x + width / 2, fraud_counts, width, label="Gian lận (Class = 1)", color="#c53030")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Số giao dịch (thang log10)")
    ax.set_title("Hình 1.1 — Phân phối mất cân bằng lớp trên các tập chia theo thời gian")
    ax.legend()
    for rect, cnt in zip(b0, legit_counts):
        ax.text(rect.get_x() + rect.get_width() / 2, cnt * 1.12, f"{cnt:,}", ha="center", va="bottom", fontsize=8.5)
    for rect, cnt, part in zip(b1, fraud_counts, splits):
        rate = 100.0 * cnt / len(part)
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            cnt * 1.15,
            f"{cnt}\n({rate:.3f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#9b2c2c",
        )
    ax.set_ylim(1, max(legit_counts) * 4.5)
    fig.tight_layout()
    p1 = RESULTS_FIGURES_DIR / "fig_1_1_class_imbalance.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # Hình 1.2: Phân phối Amount và log1p(Amount) trên tập Train
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    legit_amt = train_df.loc[train_df[TARGET_COLUMN] == 0, "Amount"].to_numpy(dtype=np.float64)
    fraud_amt = train_df.loc[train_df[TARGET_COLUMN] == 1, "Amount"].to_numpy(dtype=np.float64)
    q99 = float(np.percentile(train_df["Amount"], 99))
    axes[0].hist(
        np.clip(legit_amt, 0.0, q99), bins=50, density=True, alpha=0.6, label="Hợp lệ (Class = 0)", color="#2b6cb0"
    )
    axes[0].hist(
        np.clip(fraud_amt, 0.0, q99), bins=50, density=True, alpha=0.65, label="Gian lận (Class = 1)", color="#c53030"
    )
    axes[0].set_xlabel(f"Giá trị Amount (EUR, cắt ngưỡng phân vị 99% = {q99:.1f})")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].set_title("Phân phối Amount thô (Train)")
    axes[0].legend()

    axes[1].hist(np.log1p(legit_amt), bins=50, density=True, alpha=0.6, label="Hợp lệ (Class = 0)", color="#2b6cb0")
    axes[1].hist(np.log1p(fraud_amt), bins=35, density=True, alpha=0.65, label="Gian lận (Class = 1)", color="#c53030")
    axes[1].set_xlabel("log(1 + Amount)")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].set_title("Phân phối log1p(Amount) (Train)")
    axes[1].legend()
    fig.suptitle("Hình 1.2 — So sánh phân phối giá trị giao dịch (Amount) giữa hai lớp trên tập Train", fontsize=11.5)
    fig.tight_layout()
    p2 = RESULTS_FIGURES_DIR / "fig_1_2_amount_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # Hình 1.3: Mật độ giao dịch theo Time (48 giờ) và ranh giới chia 60/20/20
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    hours = all_df["Time"].to_numpy(dtype=np.float64) / 3600.0
    is_fraud = all_df[TARGET_COLUMN].to_numpy(dtype=np.int64) == 1
    bins = np.linspace(0.0, 48.0, 49)
    total_per_h, _ = np.histogram(hours, bins=bins)
    fraud_per_h, _ = np.histogram(hours[is_fraud], bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])

    ax1.bar(centers, total_per_h, width=0.82, alpha=0.45, color="#4a5568", label="Tổng giao dịch / giờ")
    ax1.set_xlabel("Thời gian từ giao dịch đầu tiên (giờ, tổng ~48 giờ)")
    ax1.set_ylabel("Tổng giao dịch / giờ", color="#2d3748")
    ax2 = ax1.twinx()
    ax2.plot(centers, fraud_per_h, color="#c53030", marker="o", linewidth=1.8, markersize=4, label="Số gian lận / giờ")
    ax2.set_ylabel("Số giao dịch gian lận / giờ", color="#c53030")

    t_val_boundary = float(val_df["Time"].min()) / 3600.0
    t_test_boundary = float(test_df["Time"].min()) / 3600.0
    ax1.axvline(t_val_boundary, color="#2b6cb0", linestyle="--", linewidth=1.6, label=f"Mốc Train|Val ({t_val_boundary:.2f}h)")
    ax1.axvline(t_test_boundary, color="#2f855a", linestyle="-.", linewidth=1.6, label=f"Mốc Val|Test ({t_test_boundary:.2f}h)")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)
    ax1.set_title("Hình 1.3 — Mật độ giao dịch theo thời gian (48h) và ranh giới chia 60% / 20% / 20%")
    fig.tight_layout()
    p3 = RESULTS_FIGURES_DIR / "fig_1_3_time_density.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # Hình 1.4: Phân phối & ngoại lai Top-8 đặc trưng V1-V28 có Fisher score cao nhất trên Train
    top_v = _fisher_scores_v_features(train_df)[:8]
    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.4))
    y_tr = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    for ax, (col, fscore) in zip(axes.ravel(), top_v):
        vals = train_df[col].to_numpy(dtype=np.float64)
        bp = ax.boxplot(
            [vals[y_tr == 0], vals[y_tr == 1]],
            tick_labels=["Hợp lệ", "Gian lận"],
            patch_artist=True,
            flierprops={"marker": ".", "markersize": 2.2, "alpha": 0.25},
        )
        bp["boxes"][0].set_facecolor("#90cdf4")
        bp["boxes"][1].set_facecolor("#feb2b2")
        ax.set_title(f"{col} (Fisher={fscore:.3f})", fontsize=9.5)
        ax.tick_params(axis="both", labelsize=8)
    fig.suptitle("Hình 1.4 — Phân phối và ngoại lai Top-8 đặc trưng V1–V28 theo Fisher score (Train)", fontsize=11.5)
    fig.tight_layout()
    p4 = RESULTS_FIGURES_DIR / "fig_1_4_v_features_outliers.png"
    fig.savefig(p4)
    plt.close(fig)
    created.append(p4)

    return created


def run(seed: int = DEFAULT_SEED, data_path: Path | None = None) -> None:
    """Điểm vào chạy bước B1 (làm sạch, chia 60/20/20 theo Time, chuẩn hóa trên train, xuất EDA)."""
    ensure_result_dirs()
    src_path = data_path if data_path is not None else (DATA_DIR / "creditcard.csv")

    df_raw, df_clean, meta = inspect_raw_and_clean(src_path)
    train_df, val_df, test_df = split_temporal_60_20_20(df_clean)
    payload = fit_transform_splits(train_df, val_df, test_df, out_npz_path=PROCESSED_SPLITS_PATH)
    tables = _export_tables(df_raw, df_clean, meta, train_df, val_df, test_df, seed=seed)
    figures = _export_eda_figures(train_df, val_df, test_df)

    print(
        f"[data_prep] Gốc: {meta['n_raw']:,} (gian lận={meta['n_fraud_raw']}), "
        f"loại trùng lặp: {meta['n_duplicates_removed']:,} (gian lận trùng={meta['n_dup_fraud_removed']}), "
        f"còn lại: {meta['n_clean']:,} (gian lận={meta['n_fraud_clean']})."
    )
    print(
        f"[data_prep] Train={len(train_df):,} (fraud={int(payload['y_train'].sum())}) | "
        f"Val={len(val_df):,} (fraud={int(payload['y_val'].sum())}) | "
        f"Test={len(test_df):,} (fraud={int(payload['y_test'].sum())})."
    )
    print(f"[data_prep] Đã lưu splits chuẩn hóa & thô tại: {PROCESSED_SPLITS_PATH}")
    print(f"[data_prep] Đã xuất {len(tables)} bảng và {len(figures)} hình EDA vào results/.")


if __name__ == "__main__":
    run()
