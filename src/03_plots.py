"""TV3 (Nguyễn Ngọc Bình) — Khối C: Trực quan hóa dữ liệu khám phá và kết quả mô hình (004759).

Sản phẩm dự kiến:
    - src/03_plots.py
    - outputs/figures/*.png (ít nhất 8 biểu đồ thuộc 4 loại: phân bố, quan hệ, theo nhóm/thời gian, kết quả mô hình)
    - report/nhan_xet_bieu_do.md (nhận xét dựa trên số liệu thật)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def plot_exploratory_charts(df: pd.DataFrame, out_dir: Path, config: dict[str, Any]) -> None:
    """Vẽ các nhóm biểu đồ phân bố, quan hệ giữa các biến và so sánh theo nhóm/thời gian."""
    # TODO (Nguyễn Ngọc Bình): Mỗi biểu đồ có tiêu đề, nhãn trục, đơn vị, chú giải rõ ràng.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai plot_exploratory_charts.")


def plot_model_evaluation_charts(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """Vẽ biểu đồ kết quả mô hình (ma trận nhầm lẫn, cụm/chuỗi thời gian, so sánh các mô hình)."""
    # TODO (Nguyễn Ngọc Bình): Đọc kết quả từ outputs/tables/ và vẽ biểu đồ phục vụ báo cáo.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai plot_model_evaluation_charts.")


def main() -> None:
    """Sinh tối thiểu 8 biểu đồ thuộc đủ 4 loại vào outputs/figures/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["figures_dir"])
    print("TODO (TV3 - Nguyễn Ngọc Bình): Hoàn thiện pipeline 03_plots.py sau khi chốt dữ liệu.")


if __name__ == "__main__":
    main()
