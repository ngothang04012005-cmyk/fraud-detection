"""TV3 — Bước 3: Trực quan hóa dữ liệu khám phá (EDA) và kết quả mô hình."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import ensure_dirs, load_config, resolve_path


def plot_class_balance(df: pd.DataFrame, target_col: str, out_path: Path) -> None:
    """Vẽ biểu đồ tỷ lệ mất cân bằng giữa giao dịch hợp lệ và gian lận."""
    # TODO: Dùng matplotlib/seaborn vẽ và lưu vào outputs/figures/class_balance.png.
    raise NotImplementedError("TODO (TV3): Triển khai plot_class_balance.")


def plot_fraud_patterns(df: pd.DataFrame, config: dict[str, Any], out_dir: Path) -> None:
    """Vẽ các biểu đồ tỷ lệ gian lận theo giờ, category và phân phối số tiền."""
    # TODO: Xuất các biểu đồ phục vụ phân tích EDA và báo cáo.
    raise NotImplementedError("TODO (TV3): Triển khai plot_fraud_patterns.")


def main() -> None:
    """Sinh bộ biểu đồ EDA lưu vào outputs/figures/."""
    config = load_config()
    ensure_dirs(config)
    _ = resolve_path(config["paths"]["figures_dir"])
    # TODO: Đọc dữ liệu sạch (chỉ tập train cho EDA) và gọi các hàm vẽ biểu đồ.
    print("TODO (TV3): Hoàn thiện pipeline 03_plots.py")


if __name__ == "__main__":
    main()
