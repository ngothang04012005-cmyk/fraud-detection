"""TV1 — Bước 7: Phân tích đồ thị giao dịch (Card–Merchant Graph) chống rò rỉ."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def build_transaction_graph(train_df: pd.DataFrame, config: dict[str, Any]) -> Any:
    """Xây dựng đồ thị hai phía (cc_num <-> merchant) chỉ từ dữ liệu tập train."""
    # TODO: Dùng networkx tạo đồ thị trọng số từ tập train (không đụng val/test).
    raise NotImplementedError("TODO (TV1): Triển khai build_transaction_graph.")


def extract_graph_features(
    df: pd.DataFrame, graph: Any, train_df: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Trích xuất đặc trưng đồ thị (degree, PageRank, smoothed risk score từ train)."""
    # TODO: Ánh xạ đặc trưng nút (card & merchant) cho train/val/test mà không rò rỉ nhãn val/test.
    raise NotImplementedError("TODO (TV1): Triển khai extract_graph_features.")


def main() -> None:
    """Chạy bước trích xuất đặc trưng đồ thị và lưu kết quả vào data/clean/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["clean_dir"])
    # TODO: Load train/val/test -> build_transaction_graph(train) -> extract_graph_features -> lưu parquet.
    print("TODO (TV1): Hoàn thiện pipeline 07_graph.py")


if __name__ == "__main__":
    main()
