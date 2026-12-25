"""TV1 — Ứng dụng Demo Streamlit cho hệ thống phát hiện gian lận."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config  # noqa: E402


def main() -> None:
    """Khởi chạy giao diện demo khung cho nhóm tích hợp."""
    st.set_page_config(page_title="Fraud Detection Demo", layout="wide")
    config = load_config()

    st.title("Hệ thống Phát hiện Gian lận Giao dịch Thẻ (Skeleton)")
    st.caption(f"Dự án: {config['project']['name']} | Thước đo chính: {config['models']['primary_metric']}")

    tab_overview, tab_scoring, tab_eval = st.tabs(
        ["Tổng quan & EDA", "Dự đoán giao dịch", "So sánh mô hình"]
    )

    with tab_overview:
        st.info("TODO (TV1/TV3): Hiển thị thống kê tổng quan và biểu đồ từ outputs/figures/.")

    with tab_scoring:
        st.info("TODO (TV1/TV3/TV4): Nhập/chọn giao dịch mẫu, hiển thị cảnh báo Rule + xác suất ML + rủi ro Graph.")

    with tab_eval:
        st.info("TODO (TV4): Hiển thị bảng so sánh PR-AUC, Recall@FPR từ outputs/tables/.")


if __name__ == "__main__":
    main()
