"""TV2 (Đặng Trần Hà) — Agent `tien-xu-ly`: Làm sạch dữ liệu và lập từ điển dữ liệu.

Sản phẩm:
- src/01_clean.py
- data/clean/train.parquet, data/clean/test.parquet
- outputs/tables/data_dictionary.csv
- outputs/tables/cleaning_summary.csv

Lưu ý:
- Tuyệt đối không sửa dữ liệu gốc trong data/raw/.
- Không tự ý xóa ngoại lai số tiền (amt) vì giao dịch lớn rất có thể là gian lận thật.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path

# Phân loại thang đo theo chuẩn thống kê cho từ điển dữ liệu
MEASUREMENT_SCALES: dict[str, str] = {
    "Unnamed: 0": "Thứ bậc (chỉ số dòng CSV gốc - loại bỏ)",
    "trans_date_trans_time": "Khoảng (thời điểm giao dịch)",
    "cc_num": "Định danh (số thẻ đã ẩn danh)",
    "merchant": "Định danh (tên cửa hàng)",
    "category": "Định danh (danh mục hàng hóa)",
    "amt": "Tỷ lệ (số tiền giao dịch, USD)",
    "first": "Định danh (tên chủ thẻ - cấm dùng làm đặc trưng)",
    "last": "Định danh (họ chủ thẻ - cấm dùng làm đặc trưng)",
    "gender": "Định danh (giới tính chủ thẻ)",
    "street": "Định danh (địa chỉ đường - cấm dùng làm đặc trưng)",
    "city": "Định danh (thành phố)",
    "state": "Định danh (tiểu bang)",
    "zip": "Định danh (mã bưu chính)",
    "lat": "Khoảng (vĩ độ chủ thẻ, độ)",
    "long": "Khoảng (kinh độ chủ thẻ, độ)",
    "city_pop": "Tỷ lệ (dân số thành phố)",
    "job": "Định danh (nghề nghiệp)",
    "dob": "Khoảng (ngày sinh chủ thẻ)",
    "trans_num": "Định danh (mã giao dịch - cấm dùng làm đặc trưng)",
    "unix_time": "Khoảng (timestamp Unix, giây)",
    "merch_lat": "Khoảng (vĩ độ cửa hàng, độ)",
    "merch_long": "Khoảng (kinh độ cửa hàng, độ)",
    "is_fraud": "Định danh nhị phân (nhãn mục tiêu: 0/1)",
}

COLUMN_DESCRIPTIONS: dict[str, str] = {
    "Unnamed: 0": "Cột chỉ số tự động khi xuất CSV gốc",
    "trans_date_trans_time": "Thời gian phát sinh giao dịch (YYYY-MM-DD HH:MM:SS)",
    "cc_num": "Số thẻ tín dụng của khách hàng (mô phỏng)",
    "merchant": "Tên đơn vị chấp nhận thẻ / cửa hàng",
    "category": "Nhóm ngành hàng của giao dịch",
    "amt": "Giá trị giao dịch tính bằng USD",
    "first": "Tên chủ thẻ",
    "last": "Họ chủ thẻ",
    "gender": "Giới tính chủ thẻ (F/M)",
    "street": "Địa chỉ đường phố của chủ thẻ",
    "city": "Thành phố cư trú của chủ thẻ",
    "state": "Mã bang của chủ thẻ (2 ký tự)",
    "zip": "Mã vùng bưu chính của chủ thẻ",
    "lat": "Vĩ độ địa chỉ chủ thẻ",
    "long": "Kinh độ địa chỉ chủ thẻ",
    "city_pop": "Dân số thành phố nơi chủ thẻ cư trú",
    "job": "Nghề nghiệp của chủ thẻ",
    "dob": "Ngày sinh của chủ thẻ",
    "trans_num": "Mã định danh duy nhất cho từng giao dịch",
    "unix_time": "Thời điểm giao dịch dạng giây Unix",
    "merch_lat": "Vĩ độ vị trí cửa hàng",
    "merch_long": "Kinh độ vị trí cửa hàng",
    "is_fraud": "Nhãn gian lận (1 = gian lận, 0 = bình thường)",
}


def load_raw_data(path: Path) -> pd.DataFrame:
    """Đọc dữ liệu CSV gốc ở chế độ chỉ đọc (không chỉnh sửa data/raw/)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu gốc: {path}. "
            "Vui lòng đặt fraudTrain.csv và fraudTest.csv vào data/raw/."
        )
    df = pd.read_csv(path, low_memory=False)
    print(f"[load_raw_data] {path.name}: {df.shape[0]:,} dòng x {df.shape[1]} cột")
    return df


def _count_iqr_outliers(series: pd.Series) -> tuple[int, float, float]:
    """Đếm số ngoại lai theo quy tắc 1.5*IQR (chỉ thống kê, không xóa)."""
    clean = series.dropna()
    if clean.empty:
        return 0, np.nan, np.nan
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((clean < lower) | (clean > upper)).sum())
    return count, lower, upper


def build_data_dictionary(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Lập từ điển dữ liệu, phân loại thang đo và thống kê mô tả ra CSV."""
    rows: list[dict[str, Any]] = []
    n_rows = len(df)

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round(missing_count / n_rows * 100, 4) if n_rows else 0.0
        n_unique = int(s.nunique(dropna=True))

        record: dict[str, Any] = {
            "column": col,
            "dtype": str(s.dtype),
            "measurement_scale": MEASUREMENT_SCALES.get(col, "Chưa phân loại"),
            "description": COLUMN_DESCRIPTIONS.get(col, ""),
            "non_null_count": int(s.notna().sum()),
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "n_unique": n_unique,
            "sample_value": str(s.dropna().iloc[0]) if s.notna().any() else "",
            "min": "",
            "q25": "",
            "median": "",
            "mean": "",
            "std": "",
            "q75": "",
            "max": "",
            "iqr_outliers_count": "",
        }

        if pd.api.types.is_numeric_dtype(s) and col not in {"cc_num", "zip", "is_fraud"}:
            s_num = pd.to_numeric(s, errors="coerce")
            iqr_cnt, _, _ = _count_iqr_outliers(s_num)
            record.update(
                {
                    "min": round(float(s_num.min()), 4),
                    "q25": round(float(s_num.quantile(0.25)), 4),
                    "median": round(float(s_num.median()), 4),
                    "mean": round(float(s_num.mean()), 4),
                    "std": round(float(s_num.std()), 4),
                    "q75": round(float(s_num.quantile(0.75)), 4),
                    "max": round(float(s_num.max()), 4),
                    "iqr_outliers_count": iqr_cnt,
                }
            )
        elif col in {"trans_date_trans_time", "dob"}:
            dt = pd.to_datetime(s, errors="coerce")
            if dt.notna().any():
                record["min"] = str(dt.min())
                record["max"] = str(dt.max())
        elif col == "is_fraud":
            record["min"] = int(s.min())
            record["max"] = int(s.max())
            record["mean"] = round(float(s.mean()), 6)

        rows.append(record)

    dict_df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dict_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[build_data_dictionary] Đã lưu {out_path} ({len(dict_df)} cột)")
    return dict_df


def _quality_report(df: pd.DataFrame, config: dict[str, Any], stage: str, dataset_name: str) -> dict[str, Any]:
    """Ghi nhận bảng kiểm tra chất lượng dữ liệu trước/sau làm sạch."""
    time_col = config["data"]["time_col"]
    tx_id_col = config["data"]["tx_id_col"]
    amt_col = config["data"]["amount_col"]
    target_col = config["data"]["target_col"]
    card_col = config["data"]["card_col"]
    unix_col = config["data"]["unix_time_col"]

    dt = pd.to_datetime(df[time_col], errors="coerce")
    dob = pd.to_datetime(df["dob"], errors="coerce")
    amt_iqr_cnt, amt_low, amt_high = _count_iqr_outliers(df[amt_col])
    amt_fraud_outlier_cnt = int(
        ((df[amt_col] < amt_low) | (df[amt_col] > amt_high))[df[target_col] == 1].sum()
    )

    invalid_coords = int(
        (
            ~df["lat"].between(-90, 90)
            | ~df["long"].between(-180, 180)
            | ~df["merch_lat"].between(-90, 90)
            | ~df["merch_long"].between(-180, 180)
        ).sum()
    )
    invalid_amt = int((df[amt_col] <= 0).sum())
    invalid_dob = int((dob.isna() | (dob > dt)).sum())
    invalid_time = int(dt.isna().sum())
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    dup_tx_id = int(df[tx_id_col].duplicated().sum())
    dup_card_ts = int(df.duplicated(subset=[card_col, unix_col]).sum())
    fraud_count = int(df[target_col].sum())

    return {
        "dataset": dataset_name,
        "stage": stage,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "missing_cells": missing_cells,
        "dup_full_rows": dup_rows,
        "dup_trans_num": dup_tx_id,
        "dup_cc_num_unix_time": dup_card_ts,
        "invalid_time": invalid_time,
        "invalid_dob": invalid_dob,
        "invalid_amt_le_0": invalid_amt,
        "invalid_coords": invalid_coords,
        "amt_iqr_lower": round(amt_low, 2),
        "amt_iqr_upper": round(amt_high, 2),
        "amt_iqr_outliers_kept": amt_iqr_cnt,
        "fraud_in_amt_outliers": amt_fraud_outlier_cnt,
        "fraud_count": fraud_count,
        "fraud_rate_pct": round(fraud_count / len(df) * 100, 4) if len(df) else 0.0,
        "time_min": str(dt.min()),
        "time_max": str(dt.max()),
    }


def clean_transactions(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Làm sạch giao dịch: kiểm tra thiếu, trùng lặp, ngoại lai (IQR), giá trị vô lý.

    Quy tắc bắt buộc:
    - KHÔNG tự ý xóa ngoại lai số tiền (amt) vì nhiều giao dịch gian lận có số tiền rất cao.
    - Chuyển cột thời gian và sắp xếp tăng dần ổn định theo (trans_date_trans_time, unix_time, trans_num).
    """
    cleaned = df.copy()
    data_cfg = config["data"]
    time_col = data_cfg["time_col"]
    unix_col = data_cfg["unix_time_col"]
    tx_id_col = data_cfg["tx_id_col"]
    amt_col = data_cfg["amount_col"]
    drop_cols = [c for c in data_cfg.get("drop_cols", []) if c in cleaned.columns]

    # 1. Loại bỏ cột chỉ số thừa (Unnamed: 0)
    if drop_cols:
        cleaned = cleaned.drop(columns=drop_cols)

    # 2. Chuẩn hóa kiểu thời gian và ngày sinh
    cleaned[time_col] = pd.to_datetime(cleaned[time_col], errors="coerce")
    cleaned["dob"] = pd.to_datetime(cleaned["dob"], errors="coerce")

    # 3. Chuẩn hóa chuỗi (loại bỏ khoảng trắng thừa ở hai đầu)
    for col in ("merchant", "category", "gender", "city", "state", "job", tx_id_col):
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    # 4. Chuẩn hóa kiểu số để tiết kiệm bộ nhớ & nhất quán khi lưu Parquet
    cleaned["cc_num"] = pd.to_numeric(cleaned["cc_num"], errors="raise").astype("int64")
    cleaned["zip"] = pd.to_numeric(cleaned["zip"], errors="raise").astype("int32")
    cleaned["city_pop"] = pd.to_numeric(cleaned["city_pop"], errors="raise").astype("int64")
    cleaned[unix_col] = pd.to_numeric(cleaned[unix_col], errors="raise").astype("int64")
    cleaned[amt_col] = pd.to_numeric(cleaned[amt_col], errors="raise").astype("float64")
    for coord_col in ("lat", "long", "merch_lat", "merch_long"):
        cleaned[coord_col] = pd.to_numeric(cleaned[coord_col], errors="raise").astype("float64")
    cleaned[data_cfg["target_col"]] = pd.to_numeric(cleaned[data_cfg["target_col"]], errors="raise").astype("int8")

    # 5. Xử lý bản ghi trùng lặp mã giao dịch (nếu có) và giá trị vô lý (nếu có)
    n_before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=[tx_id_col], keep="first")
    n_removed_dup = n_before_dedup - len(cleaned)

    valid_mask = (
        cleaned[time_col].notna()
        & cleaned["dob"].notna()
        & (cleaned["dob"] <= cleaned[time_col])
        & (cleaned[amt_col] > 0)
        & cleaned["lat"].between(-90, 90)
        & cleaned["long"].between(-180, 180)
        & cleaned["merch_lat"].between(-90, 90)
        & cleaned["merch_long"].between(-180, 180)
    )
    n_removed_invalid = int((~valid_mask).sum())
    if n_removed_invalid > 0:
        cleaned = cleaned.loc[valid_mask].copy()

    # 6. Lưu ý: KHÔNG xóa ngoại lai amt; chỉ đánh dấu cờ thống kê để tham khảo khi EDA
    amt_iqr_cnt, amt_low, amt_high = _count_iqr_outliers(cleaned[amt_col])
    print(
        f"[clean_transactions] Xóa trùng trans_num: {n_removed_dup}, xóa giá trị vô lý: {n_removed_invalid}. "
        f"Giữ nguyên {amt_iqr_cnt:,} ngoại lai amt (ngoài [{amt_low:.2f}, {amt_high:.2f}])."
    )

    # 7. Sắp xếp tăng dần theo thời gian (tie-break bằng unix_time, trans_num để tái lập tuyệt đối)
    cleaned = cleaned.sort_values([time_col, unix_col, tx_id_col], ascending=True).reset_index(drop=True)
    return cleaned


def main() -> None:
    """Chạy tiền xử lý cho fraudTrain.csv và fraudTest.csv."""
    config = load_config()
    ensure_dirs(config)

    raw_train_path = resolve_path(config["paths"]["raw_train"])
    raw_test_path = resolve_path(config["paths"]["raw_test"])
    clean_dir = resolve_path(config["paths"]["clean_dir"])
    tables_dir = resolve_path(config["paths"]["tables_dir"])

    raw_train = load_raw_data(raw_train_path)
    raw_test = load_raw_data(raw_test_path)

    # Kiểm tra khớp tên cột giữa train và test trước khi xử lý
    if list(raw_train.columns) != list(raw_test.columns):
        raise ValueError(
            "Tên cột fraudTrain.csv và fraudTest.csv không khớp: "
            f"{list(raw_train.columns)} vs {list(raw_test.columns)}"
        )

    # 1. Lập từ điển dữ liệu trên tập train gốc (theo đúng schema thực tế)
    build_data_dictionary(raw_train, tables_dir / "data_dictionary.csv")

    # 2. Ghi nhận chất lượng TRƯỚC khi làm sạch
    summary_rows = [
        _quality_report(raw_train, config, stage="before_clean", dataset_name="train"),
        _quality_report(raw_test, config, stage="before_clean", dataset_name="test"),
    ]

    # 3. Làm sạch từng tập độc lập (không gộp train và test)
    clean_train = clean_transactions(raw_train, config)
    clean_test = clean_transactions(raw_test, config)

    # Kiểm tra tính đơn điệu thời gian & không chồng lấn giữa train và test
    time_col = config["data"]["time_col"]
    assert clean_train[time_col].max() < clean_test[time_col].min(), (
        "Phát hiện chồng lấn thời gian giữa fraudTrain và fraudTest!"
    )

    # 4. Ghi nhận chất lượng SAU khi làm sạch
    summary_rows.extend(
        [
            _quality_report(clean_train, config, stage="after_clean", dataset_name="train"),
            _quality_report(clean_test, config, stage="after_clean", dataset_name="test"),
        ]
    )
    summary_df = pd.DataFrame(summary_rows)
    summary_path = tables_dir / "cleaning_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"[main] Đã lưu bảng thống kê trước/sau làm sạch: {summary_path}")

    # 5. Lưu Parquet sạch
    train_out = clean_dir / "train.parquet"
    test_out = clean_dir / "test.parquet"
    clean_train.to_parquet(train_out, index=False)
    clean_test.to_parquet(test_out, index=False)
    print(f"[main] Đã lưu {train_out} ({len(clean_train):,} dòng)")
    print(f"[main] Đã lưu {test_out} ({len(clean_test):,} dòng)")

    # In bảng tóm tắt ngắn gọn ra terminal
    print("\n=== TÓM TẮT TRƯỚC / SAU LÀM SẠCH ===")
    cols_show = [
        "dataset",
        "stage",
        "rows",
        "cols",
        "missing_cells",
        "dup_trans_num",
        "invalid_amt_le_0",
        "invalid_coords",
        "amt_iqr_outliers_kept",
        "fraud_in_amt_outliers",
        "fraud_rate_pct",
    ]
    print(summary_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
