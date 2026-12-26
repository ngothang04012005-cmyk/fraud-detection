"""TV3 (Nguyễn Ngọc Bình) — Khối D: Khai phá mẫu thường xuyên, luật kết hợp và tương quan (004759).

Sản phẩm dự kiến:
    - src/04_rules.py
    - outputs/tables/rules.csv (đủ support, confidence, lift; diễn giải ít nhất 5 luật)
    - outputs/tables/feature_correlations.csv
    - outputs/figures/rules_*.png
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def discretize_transactions(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Rời rạc hóa các thuộc tính thành bảng giao dịch nhị phân để khai phá tập mục thường xuyên."""
    # TODO (Nguyễn Ngọc Bình): Chỉ ước lượng ngưỡng rời rạc hóa trên tập huấn luyện.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai discretize_transactions.")


def mine_association_rules(bin_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Chạy Apriori hoặc FP-growth (mlxtend), sinh luật với support, confidence, lift."""
    # TODO (Nguyễn Ngọc Bình): Diễn giải ít nhất 5 luật tiêu biểu theo bài toán đã chọn.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai mine_association_rules.")


def main() -> None:
    """Chạy khai phá luật kết hợp và phân tích tương quan giữa các thuộc tính."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    print("TODO (TV3 - Nguyễn Ngọc Bình): Hoàn thiện pipeline 04_rules.py sau khi chốt dữ liệu.")


if __name__ == "__main__":
    main()
