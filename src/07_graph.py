"""TV1 (Ngô Văn Thắng) — Agent `do-thi`: Phân tích đồ thị có hướng từ thẻ đến cửa hàng.

Sản phẩm: src/07_graph.py, outputs/figures/graph_*.png, outputs/tables/graph_features.parquet.
Nguyên tắc: Đặc trưng đồ thị chỉ tính từ quá khứ; có bảng so sánh trước/sau khi thêm vào mô hình.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def build_directed_card_merchant_graph(train_df: pd.DataFrame, config: dict[str, Any]) -> Any:
    """Xây dựng đồ thị có hướng từ thẻ (cc_num) đến cửa hàng (merchant) bằng NetworkX."""
    # TODO (Ngô Văn Thắng): Dùng nx.DiGraph chỉ trên dữ liệu quá khứ/train; tính bậc vào, bậc ra, thành phần liên thông.
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai build_directed_card_merchant_graph.")


def extract_past_graph_features(
    df: pd.DataFrame, graph: Any, config: dict[str, Any]
) -> pd.DataFrame:
    """Trích xuất đặc trưng đồ thị không dùng nhãn/cạnh tương lai để ghép vào mô hình."""
    # TODO (Ngô Văn Thắng): So sánh nút liên quan gian lận với nút thường; xuất graph_features.parquet và vẽ graph_*.png.
    raise NotImplementedError("TODO (TV1 - Ngô Văn Thắng): Triển khai extract_past_graph_features.")


def main() -> None:
    """Chạy phân tích đồ thị và xuất bảng đặc trưng + biểu đồ mạng."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["tables_dir"])
    # TODO (Ngô Văn Thắng): Đọc *_feat.parquet -> build_directed_card_merchant_graph -> lưu graph_features.parquet.
    print("TODO (TV1 - Ngô Văn Thắng): Hoàn thiện pipeline 07_graph.py")


if __name__ == "__main__":
    main()
