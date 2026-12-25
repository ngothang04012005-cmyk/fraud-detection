"""TV1 (Ngô Văn Thắng) — Agent `bao-cao`: Ứng dụng Demo Streamlit cho đồ án."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config  # noqa: E402


def main() -> None:
    """Khởi chạy giao diện demo khung cho nhóm 4 thành viên."""
    st.set_page_config(page_title="Fraud Detection Demo", layout="wide")
    config = load_config()

    st.title("Phát hiện Giao dịch Gian lận Thẻ tín dụng")
    st.caption(
        f"Dự án: {config['project']['name']} | "
        "Nhóm: Ngô Văn Thắng, Đặng Trần Hà, Nguyễn Ngọc Bình, Tạ Huy Hoàng"
    )

    tab_overview, tab_scoring, tab_eval = st.tabs(
        ["Tổng quan & Biểu đồ", "Dự đoán giao dịch", "Đánh giá & Đồ thị"]
    )

    with tab_overview:
        st.info("TODO (TV1 & TV3 - Nguyễn Ngọc Bình): Hiển thị biểu đồ từ outputs/figures/ và luật từ outputs/tables/rules.csv.")

    with tab_scoring:
        st.info("TODO (TV1 & TV4 - Tạ Huy Hoàng): Tải model từ outputs/models/, chấm điểm giao dịch mẫu & giải thích SHAP.")

    with tab_eval:
        st.info("TODO (TV1 & TV4): Hiển thị bảng outputs/tables/metrics.csv và so sánh đặc trưng đồ thị (graph_features.parquet).")


if __name__ == "__main__":
    main()
