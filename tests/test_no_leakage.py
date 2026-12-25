"""Bộ kiểm thử chống rò rỉ dữ liệu (Anti-Leakage Tests)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, resolve_path  # noqa: E402

features_mod = importlib.import_module("src.02_features")


def test_config_contract_exists() -> None:
    """Xác minh configs/config.yaml giữ các khóa chống rò rỉ theo CLAUDE.md."""
    config = load_config()
    assert config["project"]["seed"] == 42
    assert config["split"]["strategy"] == "temporal"
    assert config["graph"]["fit_on_train_only"] is True
    assert config["data"]["target_col"] == "is_fraud"
    for col in ("trans_num", "first", "last", "street", "is_fraud"):
        assert col in config["data"]["forbidden_feature_cols"]


def test_temporal_split_no_overlap() -> None:
    """Đảm bảo fraudTrain (train + val phần cuối) và fraudTest không chồng lấn thời gian."""
    config = load_config()
    clean_dir = resolve_path(config["paths"]["clean_dir"])
    train_p = clean_dir / "train_feat.parquet"
    val_p = clean_dir / "val_feat.parquet"
    test_p = clean_dir / "test_feat.parquet"
    if not (train_p.exists() and val_p.exists() and test_p.exists()):
        pytest.skip("Chưa có bộ *_feat.parquet; hãy chạy src/01_clean.py và src/02_features.py trước.")

    time_col = config["data"]["time_col"]
    unix_col = config["data"]["unix_time_col"]
    tx_col = config["data"]["tx_id_col"]

    tr = pd.read_parquet(train_p, columns=[time_col, unix_col, tx_col])
    va = pd.read_parquet(val_p, columns=[time_col, unix_col, tx_col])
    te = pd.read_parquet(test_p, columns=[time_col, unix_col, tx_col])

    assert tr[time_col].max() < va[time_col].min()
    assert va[time_col].max() < te[time_col].min()
    assert tr[unix_col].max() < va[unix_col].min()
    assert va[unix_col].max() < te[unix_col].min()

    tr_ids, va_ids, te_ids = set(tr[tx_col]), set(va[tx_col]), set(te[tx_col])
    assert tr_ids.isdisjoint(va_ids)
    assert tr_ids.isdisjoint(te_ids)
    assert va_ids.isdisjoint(te_ids)


def test_no_pii_columns_in_tv2_feature_files() -> None:
    """Đảm bảo các cột PII bị cấm (first, last, street) không còn trong *_feat.parquet."""
    config = load_config()
    clean_dir = resolve_path(config["paths"]["clean_dir"])
    for fname in ("train_feat.parquet", "val_feat.parquet", "test_feat.parquet"):
        path = clean_dir / fname
        if not path.exists():
            pytest.skip(f"Chưa có {fname}.")
        df_head = pd.read_parquet(path)
        for pii_col in ("first", "last", "street"):
            assert pii_col not in df_head.columns, f"Tìm thấy cột bị cấm '{pii_col}' trong {fname}"


def test_past_only_features_ignore_future_mutations() -> None:
    """Chứng minh đặc trưng chuỗi thời gian chỉ dùng quá khứ chặt (t_j < t_i), không rò rỉ tương lai hay chính nó."""
    config = load_config()
    base_ts = 1_600_000_000
    rows = [
        # Thẻ 1: t=0, t=0 (trùng giây), t=1800 (+30p), t=3600 (+1h), t=7200 (+2h - tương lai)
        (1001, base_ts + 0, "tx1", 10.0),
        (1001, base_ts + 0, "tx2", 90.0),
        (1001, base_ts + 1800, "tx3", 50.0),
        (1001, base_ts + 3600, "tx4", 200.0),
        (1001, base_ts + 7200, "tx5", 999.0),
        # Thẻ 2: tách biệt để chắc chắn không rò rỉ chéo giữa các thẻ
        (2002, base_ts + 100, "tx6", 5000.0),
    ]
    df_base = pd.DataFrame(
        [
            {
                "cc_num": cc,
                "unix_time": ts,
                "trans_date_trans_time": pd.to_datetime(ts, unit="s"),
                "trans_num": tx_id,
                "amt": amt,
                "dob": pd.Timestamp("1990-01-01"),
                "city_pop": 10000,
                "lat": 40.0,
                "long": -74.0,
                "merch_lat": 40.1,
                "merch_long": -74.1,
                "category": "grocery_pos",
                "gender": "M",
                "state": "NY",
                "merchant": "m1",
                "first": "A",
                "last": "B",
                "street": "123 St",
                "is_fraud": 0,
            }
            for cc, ts, tx_id, amt in rows
        ]
    )

    feat_base = features_mod.build_features(df_base, config)

    # Kiểm tra giá trị chính xác cho từng giao dịch của thẻ 1
    by_id = feat_base.set_index("trans_num")
    # tx1 và tx2 cùng giây base_ts+0: không được tự thấy chính nó lẫn nhau
    for tx_id in ("tx1", "tx2"):
        assert by_id.loc[tx_id, "past_tx_count"] == 0
        assert by_id.loc[tx_id, "tx_count_1h"] == 0.0
        assert by_id.loc[tx_id, "tx_sum_1h"] == 0.0
        assert by_id.loc[tx_id, "amt_to_past_mean_ratio"] == pytest.approx(1.0)
        assert by_id.loc[tx_id, "time_since_prev_tx_sec"] == -1.0

    # tx3 (+30p): phải thấy cả tx1 (10) và tx2 (90), tổng = 100, TB = 50, tỷ lệ = 50/50 = 1.0
    assert by_id.loc["tx3", "past_tx_count"] == 2
    assert by_id.loc["tx3", "tx_count_1h"] == 2.0
    assert by_id.loc["tx3", "tx_sum_1h"] == pytest.approx(100.0)
    assert by_id.loc["tx3", "amt_to_past_mean_ratio"] == pytest.approx(1.0)

    # tx4 (+1h): cửa sổ [t-3600, t) = [0, 3600) chứa tx1 (10), tx2 (90), tx3 (50) => 3 giao dịch, tổng 150
    assert by_id.loc["tx4", "past_tx_count"] == 3
    assert by_id.loc["tx4", "tx_count_1h"] == 3.0
    assert by_id.loc["tx4", "tx_sum_1h"] == pytest.approx(150.0)
    assert by_id.loc["tx4", "past_amt_mean"] == pytest.approx(50.0)
    assert by_id.loc["tx4", "amt_to_past_mean_ratio"] == pytest.approx(4.0)

    # Biến đổi mạnh dữ liệu TƯƠNG LAI (tx5) và chèn thêm giao dịch tương lai cực lớn
    df_mut = df_base.copy()
    df_mut.loc[df_mut["trans_num"] == "tx5", "amt"] = 1_000_000.0
    extra = df_mut.iloc[[0]].copy()
    extra["trans_num"] = "tx_future"
    extra["unix_time"] = base_ts + 7300
    extra["trans_date_trans_time"] = pd.to_datetime(base_ts + 7300, unit="s")
    extra["amt"] = 9_999_999.0
    df_mut = pd.concat([df_mut, extra], ignore_index=True)

    feat_mut = features_mod.build_features(df_mut, config)
    check_cols = [
        "tx_count_1h",
        "tx_sum_1h",
        "tx_count_24h",
        "tx_sum_24h",
        "past_tx_count",
        "past_amt_mean",
        "amt_to_past_mean_ratio",
        "time_since_prev_tx_sec",
    ]
    past_ids = ["tx1", "tx2", "tx3", "tx4", "tx6"]
    pd.testing.assert_frame_equal(
        feat_base.set_index("trans_num").loc[past_ids, check_cols],
        feat_mut.set_index("trans_num").loc[past_ids, check_cols],
    )


def test_scaler_and_encoders_fit_on_train_only() -> None:
    """Chứng minh scaler, frequency encoder và PCA KHÔNG bị ảnh hưởng khi thay đổi val/test."""
    config = load_config()
    rng = np.random.default_rng(42)

    def _make_part(n: int, start_ts: int, amt_scale: float, state_val: str) -> pd.DataFrame:
        ts = start_ts + np.arange(n) * 100
        return pd.DataFrame(
            {
                "cc_num": rng.integers(1000, 1005, size=n),
                "unix_time": ts,
                "trans_date_trans_time": pd.to_datetime(ts, unit="s"),
                "trans_num": [f"t_{start_ts}_{i}" for i in range(n)],
                "amt": rng.uniform(5.0, amt_scale, size=n),
                "dob": pd.Timestamp("1985-06-01"),
                "city_pop": rng.integers(1000, 50000, size=n),
                "lat": 40.0 + rng.normal(0, 0.1, size=n),
                "long": -74.0 + rng.normal(0, 0.1, size=n),
                "merch_lat": 40.0 + rng.normal(0, 0.2, size=n),
                "merch_long": -74.0 + rng.normal(0, 0.2, size=n),
                "category": rng.choice(["grocery_pos", "gas_transport"], size=n),
                "gender": rng.choice(["M", "F"], size=n),
                "state": [state_val] * n,
                "merchant": rng.choice(["m1", "m2"], size=n),
                "is_fraud": rng.choice([0, 1], size=n, p=[0.8, 0.2]).astype("int8"),
            }
        )

    tr = features_mod.build_features(_make_part(40, 1_600_000_000, 100.0, "NY"), config)
    va = features_mod.build_features(_make_part(20, 1_600_100_000, 100.0, "NY"), config)
    te = features_mod.build_features(_make_part(20, 1_600_200_000, 100.0, "NY"), config)

    # Thay đổi cực đoan val và test (cả giá trị số và nhãn state chưa từng thấy)
    va_mut = va.copy()
    va_mut["amt"] = va_mut["amt"] * 1_000.0
    va_mut["state"] = "ZZ_UNSEEN"
    te_mut = te.copy()
    te_mut["amt"] = te_mut["amt"] * 5_000.0
    te_mut["state"] = "XX_UNSEEN"

    tr1, _, _, art1, sel1, pca1 = features_mod.fit_transform_train_only_processors(tr, va, te, config)
    tr2, va2, _, art2, sel2, pca2 = features_mod.fit_transform_train_only_processors(tr, va_mut, te_mut, config)

    np.testing.assert_allclose(art1["scaler"].mean_, art2["scaler"].mean_)
    np.testing.assert_allclose(art1["scaler"].scale_, art2["scaler"].scale_)
    np.testing.assert_allclose(art1["pca"].components_, art2["pca"].components_)
    assert art1["freq_maps"] == art2["freq_maps"]
    pd.testing.assert_frame_equal(sel1, sel2)
    pd.testing.assert_frame_equal(pca1, pca2)
    pd.testing.assert_frame_equal(tr1, tr2)
    # State lạ ở validation phải được mã hóa tần suất bằng 0.0 (không rò rỉ từ val)
    assert (va2["state_freq_enc"] == 0.0).all()
    # Kiểm tra chuẩn hóa trên tập train: trung bình ~0, độ lệch chuẩn ~1 (với cột có phương sai > 0)
    for col in art1["numeric_cols"]:
        if tr1[col].std() > 0:
            assert abs(float(tr1[f"scaled_{col}"].mean())) < 1e-5
            assert abs(float(tr1[f"scaled_{col}"].std(ddof=0)) - 1.0) < 1e-5


def test_resample_train_only_methods() -> None:
    """Xác minh các hàm xử lý mất cân bằng hoạt động đúng và tái lập với seed=42."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 4))
    y = np.array([0] * 100 + [1] * 20)

    X_cw, y_cw = features_mod.resample_train_only(X, y, method="class_weight", seed=42)
    assert len(X_cw) == 120
    weights = features_mod.compute_balanced_class_weights(y_cw)
    assert weights[1] > weights[0]

    X_us, y_us = features_mod.resample_train_only(X, y, method="undersampling", seed=42)
    assert (y_us == 0).sum() == (y_us == 1).sum() == 20

    X_sm, y_sm = features_mod.resample_train_only(X, y, method="smote", seed=42)
    assert (y_sm == 0).sum() == (y_sm == 1).sum() == 100

    with pytest.raises(ValueError):
        features_mod.resample_train_only(X, y, method="invalid_method", seed=42)


def test_no_forbidden_columns_in_features() -> None:
    """Đảm bảo tên, địa chỉ, trans_num và is_fraud không lọt vào tập đặc trưng huấn luyện."""
    # TODO (TV4 - Tạ Huy Hoàng): Gọi get_feature_columns() và kiểm tra không chứa cột bị cấm.
    pytest.skip("TODO: Triển khai sau khi 05_models.py hoàn thiện get_feature_columns.")


def test_graph_features_past_only() -> None:
    """Xác minh đặc trưng đồ thị trong 07_graph.py chỉ tính từ dữ liệu quá khứ."""
    # TODO (TV1 - Ngô Văn Thắng): Kiểm tra thay đổi nhãn tương lai không làm thay đổi đặc trưng quá khứ.
    pytest.skip("TODO: Triển khai sau khi 07_graph.py hoàn thiện.")
