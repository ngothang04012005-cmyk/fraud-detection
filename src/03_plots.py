"""TV3 (Nguyễn Ngọc Bình) — Agent `truc-quan-hoa`: Vẽ biểu đồ khám phá và kết quả mô hình.

Sản phẩm: src/03_plots.py, outputs/figures/*.png, report/nhan_xet_bieu_do.md.
Yêu cầu: Ít nhất 8 biểu đồ thuộc 4 loại (phân bố, quan hệ, theo nhóm/thời gian, kết quả mô hình).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def plot_distribution_and_time(df: pd.DataFrame, out_dir: Path) -> None:
    """Vẽ biểu đồ phân bố, quan hệ và biến động theo nhóm/thời gian (có tiêu đề, nhãn trục, đơn vị, chú giải)."""
    # TODO (Nguyễn Ngọc Bình): Sinh các biểu đồ EDA trên tập train và lưu ra outputs/figures/*.png.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai plot_distribution_and_time.")


def plot_model_results(metrics_df: pd.DataFrame, out_dir: Path) -> None:
    """Vẽ biểu đồ kết quả mô hình (PR curve, ROC curve, ma trận nhầm lẫn, so sánh mô hình)."""
    # TODO (Nguyễn Ngọc Bình): Đọc kết quả từ outputs/tables/ và vẽ hình phục vụ báo cáo.
    raise NotImplementedError("TODO (TV3 - Nguyễn Ngọc Bình): Triển khai plot_model_results.")


def main() -> None:
    """Sinh tối thiểu 8 biểu đồ thuộc 4 nhóm vào outputs/figures/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["figures_dir"])
    # TODO (Nguyễn Ngọc Bình): Đọc dữ liệu sạch / bảng kết quả và xuất đủ 8 biểu đồ.
    print("TODO (TV3 - Nguyễn Ngọc Bình): Hoàn thiện pipeline 03_plots.py")


if __name__ == "__main__":
    main()
