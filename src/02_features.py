"""TV2 (Đặng Trần Hà) — Agent `dac-trung`: Tạo đặc trưng chống rò rỉ và xử lý mất cân bằng.

Sản phẩm:
- src/02_features.py
- data/clean/train_feat.parquet, data/clean/val_feat.parquet, data/clean/test_feat.parquet
- outputs/tables/feature_selection_summary.csv
- outputs/tables/pca_variance.csv
- outputs/models/feature_preprocessor.joblib (bị .gitignore bỏ qua)

Nguyên tắc bắt buộc (CLAUDE.md):
- Chia train/validation theo thời gian (phần cuối của fraudTrain làm validation).
- Đặc trưng chuỗi thời gian theo từng thẻ (cc_num) CHỈ dùng giao dịch có unix_time < hiện tại
  (không bao gồm giao dịch hiện tại, không bao gồm giao dịch cùng giây, không dùng tương lai).
- Encoder, frequency map, scaler, feature selector, PCA và resampling CHỈ fit trên tập train.
- Không đưa first, last, street, trans_num, is_fraud vào tập đặc trưng huấn luyện.
"""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.utils import ensure_dirs, load_config, resolve_path, set_seed

# Các cột số do TV2 tạo ra (chưa chuẩn hóa) sẽ được dùng để scale, chọn lọc và PCA
NUMERIC_ENGINEERED_COLS: list[str] = [
    "amt",
    "log_amt",
    "city_pop",
    "log_city_pop",
    "age",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "geo_distance_km",
    "tx_count_1h",
    "tx_sum_1h",
    "tx_count_24h",
    "tx_sum_24h",
    "past_tx_count",
    "past_amt_mean",
    "amt_to_past_mean_ratio",
    "time_since_prev_tx_sec",
    "state_freq_enc",
    "merchant_freq_enc",
]


def _haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Tính khoảng cách đường chim bay Haversine (km) giữa chủ thẻ và cửa hàng."""
    r = 6371.0088  # Bán kính trung bình Trái Đất (km)
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return r * c


def _compute_past_only_card_features(
    df: pd.DataFrame,
    card_col: str,
    unix_col: str,
    amt_col: str,
    tx_id_col: str,
    windows_hours: list[int],
) -> pd.DataFrame:
    """Tính đặc trưng quá khứ theo từng thẻ bằng thuật toán hai con trỏ O(N).

    Đảm bảo nghiêm ngặt: mọi giao dịch j được cộng dồn cho giao dịch i đều cùng thẻ cc_num
    và thỏa mãn:  t_i - window_sec <= t_j < t_i  (chặt '< t_i', không tự tính chính nó và
    không tính giao dịch trùng đúng giây unix_time).
    """
    n = len(df)
    if n == 0:
        empty = pd.DataFrame(index=df.index)
        for h in windows_hours:
            empty[f"tx_count_{h}h"] = np.array([], dtype=np.float32)
            empty[f"tx_sum_{h}h"] = np.array([], dtype=np.float32)
        empty["past_tx_count"] = np.array([], dtype=np.int32)
        empty["past_amt_mean"] = np.array([], dtype=np.float32)
        empty["amt_to_past_mean_ratio"] = np.array([], dtype=np.float32)
        empty["time_since_prev_tx_sec"] = np.array([], dtype=np.float32)
        return empty

    # Sắp xếp ổn định theo (cc_num, unix_time, trans_num) để gom từng thẻ liên tiếp
    sort_cols = [card_col, unix_col]
    if tx_id_col in df.columns:
        sort_cols.append(tx_id_col)
    order = (
        df[sort_cols]
        .assign(_orig_pos=np.arange(n))
        .sort_values(sort_cols, kind="mergesort")
    )
    sorted_pos = order["_orig_pos"].to_numpy()

    cc = df[card_col].to_numpy()[sorted_pos]
    ts = df[unix_col].to_numpy(dtype=np.int64)[sorted_pos]
    amt = df[amt_col].to_numpy(dtype=np.float64)[sorted_pos]

    # Xác định ranh giới từng nhóm thẻ liên tiếp
    change_idx = np.flatnonzero(cc[1:] != cc[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    win_secs = [int(h) * 3600 for h in windows_hours]
    win_counts = [np.zeros(n, dtype=np.float32) for _ in windows_hours]
    win_sums = [np.zeros(n, dtype=np.float32) for _ in windows_hours]
    past_count = np.zeros(n, dtype=np.int32)
    past_mean = np.zeros(n, dtype=np.float32)
    amt_ratio = np.ones(n, dtype=np.float32)
    time_since_prev = np.full(n, -1.0, dtype=np.float32)

    for s, e in zip(starts, ends):
        g_ts = ts[s:e]
        g_amt = amt[s:e]
        m = e - s

        # Mảng cộng dồn giúp truy vấn tổng [l, r) trong O(1)
        prefix_amt = np.empty(m + 1, dtype=np.float64)
        prefix_amt[0] = 0.0
        np.cumsum(g_amt, out=prefix_amt[1:])

        # r là số phần tử có timestamp STRICTLY < g_ts[i] (dùng side='left')
        r_idx = np.searchsorted(g_ts, g_ts, side="left")

        # Thống kê toàn bộ quá khứ trước thời điểm g_ts[i]
        p_cnt = r_idx
        p_sum = prefix_amt[r_idx]
        p_mean = np.divide(
            p_sum,
            p_cnt,
            out=np.zeros(m, dtype=np.float64),
            where=p_cnt > 0,
        )
        ratio = np.divide(
            g_amt,
            p_mean,
            out=np.ones(m, dtype=np.float64),
            where=(p_cnt > 0) & (p_mean > 0.0),
        )

        # Khoảng thời gian từ giao dịch quá khứ gần nhất (nếu chưa có thì -1)
        prev_idx = r_idx - 1
        delta_prev = np.full(m, -1.0, dtype=np.float64)
        has_prev = prev_idx >= 0
        delta_prev[has_prev] = (g_ts[has_prev] - g_ts[prev_idx[has_prev]]).astype(np.float64)

        past_count[s:e] = p_cnt.astype(np.int32)
        past_mean[s:e] = p_mean.astype(np.float32)
        amt_ratio[s:e] = ratio.astype(np.float32)
        time_since_prev[s:e] = delta_prev.astype(np.float32)

        # Cửa sổ trượt [g_ts[i] - w_sec, g_ts[i]) với searchsorted hoàn toàn vector hóa
        for k, w_sec in enumerate(win_secs):
            l_idx = np.searchsorted(g_ts, g_ts - w_sec, side="left")
            w_cnt = r_idx - l_idx
            w_sum = prefix_amt[r_idx] - prefix_amt[l_idx]
            win_counts[k][s:e] = w_cnt.astype(np.float32)
            win_sums[k][s:e] = w_sum.astype(np.float32)

    # Khôi phục đúng thứ tự gốc của df
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[sorted_pos] = np.arange(n)

    out = pd.DataFrame(index=df.index)
    for k, h in enumerate(windows_hours):
        out[f"tx_count_{h}h"] = win_counts[k][inv_order]
        out[f"tx_sum_{h}h"] = win_sums[k][inv_order]
    out["past_tx_count"] = past_count[inv_order]
    out["past_amt_mean"] = past_mean[inv_order]
    out["amt_to_past_mean_ratio"] = amt_ratio[inv_order]
    out["time_since_prev_tx_sec"] = time_since_prev[inv_order]
    return out


def split_train_val_temporal(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia fraudTrain thành train và validation (phần cuối theo thời gian).

    Đảm bảo mốc cắt không xé lẻ các giao dịch có cùng timestamp để tránh chồng lấn thời gian.
    """
    time_col = config["data"]["time_col"]
    split_cfg = config["split"]
    val_split_date = split_cfg.get("val_split_date")
    val_ratio = float(split_cfg.get("val_ratio", 0.2))

    ordered = df.sort_values([time_col, config["data"]["unix_time_col"], config["data"]["tx_id_col"]]).reset_index(
        drop=True
    )
    if val_split_date:
        cutoff_ts = pd.Timestamp(val_split_date)
    else:
        cut_idx = int(len(ordered) * (1.0 - val_ratio))
        cut_idx = min(max(cut_idx, 1), len(ordered) - 1)
        cutoff_ts = ordered[time_col].iloc[cut_idx]

    train_df = ordered.loc[ordered[time_col] < cutoff_ts].copy().reset_index(drop=True)
    val_df = ordered.loc[ordered[time_col] >= cutoff_ts].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty:
        raise ValueError(f"Mốc cắt thời gian {cutoff_ts} tạo tập rỗng (train={len(train_df)}, val={len(val_df)}).")

    assert train_df[time_col].max() < val_df[time_col].min(), (
        "Phát hiện chồng lấn thời gian giữa train và validation!"
    )
    return train_df, val_df


def build_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Tạo đặc trưng tĩnh, không gian và chuỗi thời gian quá khứ (không dùng dữ liệu tương lai).

    Lưu ý:
    - Hàm này chỉ thực hiện các phép biến đổi từng dòng và cửa sổ quá khứ chặt (t_j < t_i).
    - Không fit bất kỳ bộ mã hóa/chuẩn hóa toàn cục nào ở đây để an toàn tuyệt đối khi test anti-leakage.
    - Loại bỏ các cột định danh cá nhân bị cấm (first, last, street).
    """
    data_cfg = config["data"]
    feat_cfg = config.get("features", {})

    time_col = data_cfg["time_col"]
    unix_col = data_cfg["unix_time_col"]
    amt_col = data_cfg["amount_col"]
    card_col = data_cfg["card_col"]
    tx_id_col = data_cfg["tx_id_col"]
    windows_hours = list(feat_cfg.get("rolling_windows_hours", [1, 24]))

    feat = df.copy()
    dt = pd.to_datetime(feat[time_col])
    dob = pd.to_datetime(feat["dob"])

    # 1. Đặc trưng thời gian tĩnh & chu kỳ
    feat["hour"] = dt.dt.hour.astype("int8")
    feat["day_of_week"] = dt.dt.day_of_week.astype("int8")
    feat["is_weekend"] = (feat["day_of_week"] >= 5).astype("int8")
    feat["month"] = dt.dt.month.astype("int8")
    if feat_cfg.get("use_cyclical_time", True):
        feat["hour_sin"] = np.sin(2.0 * np.pi * feat["hour"] / 24.0).astype("float32")
        feat["hour_cos"] = np.cos(2.0 * np.pi * feat["hour"] / 24.0).astype("float32")
        feat["dow_sin"] = np.sin(2.0 * np.pi * feat["day_of_week"] / 7.0).astype("float32")
        feat["dow_cos"] = np.cos(2.0 * np.pi * feat["day_of_week"] / 7.0).astype("float32")

    # 2. Tuổi chủ thẻ tại thời điểm giao dịch và biến đổi log
    feat["age"] = ((dt - dob).dt.total_seconds() / (365.25 * 86400.0)).astype("float32")
    feat["log_amt"] = np.log1p(np.maximum(feat[amt_col].to_numpy(dtype=np.float64), 0.0)).astype("float32")
    feat["log_city_pop"] = np.log1p(np.maximum(feat["city_pop"].to_numpy(dtype=np.float64), 0.0)).astype("float32")

    # 3. Khoảng cách Haversine chủ thẻ - cửa hàng
    if feat_cfg.get("use_geo_distance", True):
        feat["geo_distance_km"] = _haversine_km(
            feat["lat"].to_numpy(dtype=np.float64),
            feat["long"].to_numpy(dtype=np.float64),
            feat["merch_lat"].to_numpy(dtype=np.float64),
            feat["merch_long"].to_numpy(dtype=np.float64),
        ).astype("float32")

    # 4. Đặc trưng chuỗi thời gian theo từng thẻ (chặt quá khứ t_j < t_i)
    past_df = _compute_past_only_card_features(
        feat,
        card_col=card_col,
        unix_col=unix_col,
        amt_col=amt_col,
        tx_id_col=tx_id_col,
        windows_hours=windows_hours,
    )
    for col in past_df.columns:
        feat[col] = past_df[col].to_numpy()

    # 5. Xóa thông tin cá nhân bị cấm để không thể lọt vào mô hình (giữ trans_num/cc_num/merchant để TV1/TV4 đối chiếu & kiểm thử)
    pii_drop = [c for c in ("first", "last", "street") if c in feat.columns]
    if pii_drop:
        feat = feat.drop(columns=pii_drop)

    return feat


def fit_transform_train_only_processors(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit mã hóa, chuẩn hóa, chọn lọc đặc trưng và PCA CHỈ trên train, sau đó transform sang val & test."""
    target_col = config["data"]["target_col"]
    seed = int(config["project"]["seed"])

    tr = train_df.copy()
    va = val_df.copy()
    te = test_df.copy()

    # 1. Frequency encoding cho state và merchant (fit CHỈ trên train; giá trị lạ ở val/test = 0.0)
    freq_maps: dict[str, dict[Any, float]] = {}
    for src_col, dst_col in (("state", "state_freq_enc"), ("merchant", "merchant_freq_enc")):
        freq_map = tr[src_col].value_counts(normalize=True).to_dict()
        freq_maps[src_col] = freq_map
        tr[dst_col] = tr[src_col].map(freq_map).fillna(0.0).astype("float32")
        va[dst_col] = va[src_col].map(freq_map).fillna(0.0).astype("float32")
        te[dst_col] = te[src_col].map(freq_map).fillna(0.0).astype("float32")

    # 2. One-Hot Encoding cho category và gender (fit CHỈ trên train; handle_unknown='ignore')
    ohe_cols = ["category", "gender"]
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    ohe.fit(tr[ohe_cols])
    ohe_names = [f"ohe_{name}" for name in ohe.get_feature_names_out(ohe_cols)]
    for part in (tr, va, te):
        encoded = ohe.transform(part[ohe_cols])
        for i, col_name in enumerate(ohe_names):
            part[col_name] = encoded[:, i]

    # 3. Chuẩn hóa StandardScaler (fit CHỈ trên train)
    num_cols = [c for c in NUMERIC_ENGINEERED_COLS if c in tr.columns]
    scaler = StandardScaler()
    scaler.fit(tr[num_cols].to_numpy(dtype=np.float64))
    scaled_names = [f"scaled_{c}" for c in num_cols]
    X_tr_scaled = scaler.transform(tr[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)
    X_va_scaled = scaler.transform(va[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)
    X_te_scaled = scaler.transform(te[num_cols].to_numpy(dtype=np.float64)).astype(np.float32)

    for i, col_name in enumerate(scaled_names):
        tr[col_name] = X_tr_scaled[:, i]
        va[col_name] = X_va_scaled[:, i]
        te[col_name] = X_te_scaled[:, i]

    # 4. Chọn lọc đặc trưng (ANOVA F-test, fit CHỈ trên train) -> xuất bảng xếp hạng cho báo cáo
    X_tr_sel = np.hstack([X_tr_scaled, ohe.transform(tr[ohe_cols])])
    all_model_names = num_cols + ohe_names
    y_tr = tr[target_col].to_numpy(dtype=np.int8)
    k_select = min(15, X_tr_sel.shape[1])
    selector = SelectKBest(score_func=f_classif, k=k_select)
    selector.fit(X_tr_sel, y_tr)
    selected_mask = selector.get_support()
    selection_df = (
        pd.DataFrame(
            {
                "feature": all_model_names,
                "f_score": selector.scores_,
                "p_value": selector.pvalues_,
                "selected_top_k": selected_mask,
            }
        )
        .sort_values("f_score", ascending=False)
        .reset_index(drop=True)
    )

    # 5. PCA giữ >= 90% phương sai trên đặc trưng số đã chuẩn hóa (fit CHỈ trên train)
    pca = PCA(n_components=0.90, random_state=seed)
    Z_tr = pca.fit_transform(X_tr_scaled).astype(np.float32)
    Z_va = pca.transform(X_va_scaled).astype(np.float32)
    Z_te = pca.transform(X_te_scaled).astype(np.float32)
    pca_names = [f"pca_{i + 1}" for i in range(Z_tr.shape[1])]
    for i, col_name in enumerate(pca_names):
        tr[col_name] = Z_tr[:, i]
        va[col_name] = Z_va[:, i]
        te[col_name] = Z_te[:, i]

    pca_df = pd.DataFrame(
        {
            "component": pca_names,
            "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 6),
            "cumulative_variance_ratio": np.round(np.cumsum(pca.explained_variance_ratio_), 6),
        }
    )

    artifacts: dict[str, Any] = {
        "freq_maps": freq_maps,
        "ohe_cols": ohe_cols,
        "ohe": ohe,
        "ohe_feature_names": ohe_names,
        "numeric_cols": num_cols,
        "scaled_feature_names": scaled_names,
        "scaler": scaler,
        "selector": selector,
        "selected_features": [f for f, keep in zip(all_model_names, selected_mask) if keep],
        "pca": pca,
        "pca_feature_names": pca_names,
    }
    return tr, va, te, artifacts, selection_df, pca_df


def compute_balanced_class_weights(y_train: Any) -> dict[int, float]:
    """Tính trọng số lớp cân bằng chỉ từ nhãn tập train."""
    y_arr = np.asarray(y_train)
    classes = np.unique(y_arr)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def resample_train_only(
    X_train: Any, y_train: Any, method: str = "class_weight", seed: int = 42
) -> tuple[Any, Any]:
    """Xử lý mất cân bằng CHỈ áp dụng cho tập train.

    Hỗ trợ:
    - 'none' / 'class_weight': giữ nguyên dữ liệu (khi huấn luyện dùng compute_balanced_class_weights(y_train)).
    - 'undersampling': RandomUnderSampler giảm lớp đa số bằng lớp thiểu số.
    - 'smote': SMOTE sinh mẫu tổng hợp cho lớp gian lận (yêu cầu dữ liệu đầu vào là số).
    """
    method_norm = method.strip().lower()
    if method_norm in {"none", "class_weight"}:
        return X_train, y_train
    if method_norm == "undersampling":
        sampler = RandomUnderSampler(random_state=seed)
        return sampler.fit_resample(X_train, y_train)
    if method_norm == "smote":
        sampler = SMOTE(random_state=seed)
        return sampler.fit_resample(X_train, y_train)
    raise ValueError(
        f"Phương pháp xử lý mất cân bằng không hợp lệ: '{method}'. "
        "Chỉ hỗ trợ: 'none', 'class_weight', 'undersampling', 'smote'."
    )


def main() -> None:
    """Tạo bộ đặc trưng chống rò rỉ và lưu data/clean/{train,val,test}_feat.parquet."""
    config = load_config()
    ensure_dirs(config)
    set_seed(int(config["project"]["seed"]))

    clean_dir = resolve_path(config["paths"]["clean_dir"])
    tables_dir = resolve_path(config["paths"]["tables_dir"])
    models_dir = resolve_path(config["paths"]["models_dir"])
    time_col = config["data"]["time_col"]
    target_col = config["data"]["target_col"]

    train_clean_path = clean_dir / "train.parquet"
    test_clean_path = clean_dir / "test.parquet"
    if not train_clean_path.exists() or not test_clean_path.exists():
        raise FileNotFoundError(
            "Thiếu data/clean/train.parquet hoặc test.parquet. Hãy chạy `python -m src.01_clean` trước."
        )

    full_train = pd.read_parquet(train_clean_path)
    test_raw = pd.read_parquet(test_clean_path)

    # 1. Chia fraudTrain thành train và validation theo thời gian
    train_part, val_part = split_train_val_temporal(full_train, config)
    print(
        f"[split] train: {len(train_part):,} dòng ({train_part[time_col].min()} -> {train_part[time_col].max()}, "
        f"fraud={train_part[target_col].mean() * 100:.4f}%)"
    )
    print(
        f"[split] val:   {len(val_part):,} dòng ({val_part[time_col].min()} -> {val_part[time_col].max()}, "
        f"fraud={val_part[target_col].mean() * 100:.4f}%)"
    )
    print(
        f"[split] test:  {len(test_raw):,} dòng ({test_raw[time_col].min()} -> {test_raw[time_col].max()}, "
        f"fraud={test_raw[target_col].mean() * 100:.4f}%)"
    )

    # 2. Tạo đặc trưng chuỗi thời gian quá khứ trên dòng thời gian nối tiếp train -> val -> test
    #    (Mỗi giao dịch CHỈ nhìn thấy các giao dịch có unix_time < nó, hoàn toàn nhân quả.)
    combined = pd.concat(
        [
            train_part.assign(_split_tag="train"),
            val_part.assign(_split_tag="val"),
            test_raw.assign(_split_tag="test"),
        ],
        ignore_index=True,
    )
    combined_feat = build_features(combined, config)

    train_feat = combined_feat.loc[combined_feat["_split_tag"] == "train"].drop(columns=["_split_tag"]).reset_index(drop=True)
    val_feat = combined_feat.loc[combined_feat["_split_tag"] == "val"].drop(columns=["_split_tag"]).reset_index(drop=True)
    test_feat = combined_feat.loc[combined_feat["_split_tag"] == "test"].drop(columns=["_split_tag"]).reset_index(drop=True)

    # 3. Fit mã hóa, chuẩn hóa, chọn lọc đặc trưng và PCA CHỈ trên tập train
    train_feat, val_feat, test_feat, artifacts, selection_df, pca_df = fit_transform_train_only_processors(
        train_feat, val_feat, test_feat, config
    )

    # 4. Lưu kết quả
    selection_path = tables_dir / "feature_selection_summary.csv"
    pca_path = tables_dir / "pca_variance.csv"
    preprocessor_path = models_dir / "feature_preprocessor.joblib"

    selection_df.to_csv(selection_path, index=False, encoding="utf-8-sig")
    pca_df.to_csv(pca_path, index=False, encoding="utf-8-sig")
    joblib.dump(artifacts, preprocessor_path)

    train_out = clean_dir / "train_feat.parquet"
    val_out = clean_dir / "val_feat.parquet"
    test_out = clean_dir / "test_feat.parquet"
    train_feat.to_parquet(train_out, index=False)
    val_feat.to_parquet(val_out, index=False)
    test_feat.to_parquet(test_out, index=False)

    weights = compute_balanced_class_weights(train_feat[target_col])
    print(f"[main] Đã lưu {train_out} ({train_feat.shape[0]:,} x {train_feat.shape[1]})")
    print(f"[main] Đã lưu {val_out} ({val_feat.shape[0]:,} x {val_feat.shape[1]})")
    print(f"[main] Đã lưu {test_out} ({test_feat.shape[0]:,} x {test_feat.shape[1]})")
    print(f"[main] Đã lưu {selection_path}, {pca_path}, {preprocessor_path}")
    print(f"[main] PCA giữ {len(artifacts['pca_feature_names'])} thành phần (>=90% phương sai)")
    print(f"[main] Trọng số lớp cân bằng (tính trên train): {weights}")
    print("\n=== TOP 10 ĐẶC TRƯNG (ANOVA F-TEST TRÊN TRAIN) ===")
    print(selection_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
