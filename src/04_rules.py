"""TV3 — Bước 4: Xây dựng hệ luật nghiệp vụ phát hiện gian lận (Rule-Based Baseline)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def fit_rule_thresholds(train_df: pd.DataFrame, config: dict[str, Any]) -> dict[str, float]:
    """Ước lượng các ngưỡng luật (ví dụ quantile số tiền) chỉ trên tập train."""
    # TODO: Tính high_amount_threshold theo config['rules']['high_amount_quantile'].
    raise NotImplementedError("TODO (TV3): Triển khai fit_rule_thresholds.")


def apply_rules(df: pd.DataFrame, thresholds: dict[str, float], config: dict[str, Any]) -> pd.DataFrame:
    """Áp dụng tập luật nghiệp vụ và trả về cờ từng luật + điểm rủi ro tổng hợp."""
    # TODO:
    # 1. Luật giao dịch giá trị cao bất thường.
    # 2. Luật giao dịch ban đêm kết hợp nhóm merchant rủi ro.
    # 3. Luật khoảng cách địa lý xa / tần suất giao dịch ngắn hạn cao.
    raise NotImplementedError("TODO (TV3): Triển khai apply_rules.")


def main() -> None:
    """Chạy đánh giá hệ luật và xuất bảng kết quả vào outputs/tables/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    # TODO: Fit ngưỡng trên train -> đánh giá trên val/test -> lưu outputs/tables/rules_metrics.csv.
    print("TODO (TV3): Hoàn thiện pipeline 04_rules.py")


if __name__ == "__main__":
    main()
