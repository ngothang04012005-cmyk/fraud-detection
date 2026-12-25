"""TV3 (Nguyễn Ngọc Bình) — Agent `luat-ket-hop`: Khai phá luật kết hợp và ma trận tương quan.

Sản phẩm: src/04_rules.py, outputs/tables/rules.csv, outputs/figures/rules_*.png.
Nguyên tắc: Chỉ tính trên tập train (train_feat.parquet).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def discretize_for_rules(train_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Rời rạc hóa số tiền, khung giờ, nhóm tuổi, danh mục thành bảng giao dịch nhị phân."""
    # TODO (Nguyễn Ngọc Bình): Rời rạc hóa chỉ trên tập train để tránh rò rỉ ngưỡng.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai discretize_for_rules.")


def mine_fraud_rules(bin_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Chạy FP-growth hoặc Apriori (mlxtend), lọc luật có vế phải là gian lận và xếp theo lift."""
    # TODO (Nguyễn Ngọc Bình): Dùng ngưỡng support thấp phù hợp dữ liệu mất cân bằng; trả về support, confidence, lift.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai mine_fraud_rules.")


def main() -> None:
    """Khai phá luật kết hợp, tính ma trận tương quan và lưu kết quả."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    # TODO (Nguyễn Ngọc Bình): Lưu outputs/tables/rules.csv (>=5 luật diễn giải) và outputs/figures/rules_*.png.
    print("TODO (TV3 - Nguyễn Ngọc Bình): Hoàn thiện pipeline 04_rules.py")


if __name__ == "__main__":
    main()
