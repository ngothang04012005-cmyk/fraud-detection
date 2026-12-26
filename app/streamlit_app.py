"""TV1 (Ngô Văn Thắng) — Khối H: Ứng dụng Demo Streamlit cho học phần 004759."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, resolve_path  # noqa: E402


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    """Đọc tệp CSV nếu tồn tại, trả về None nếu chưa có kết quả."""
    if not path.exists():
        return None
    return pd.read_csv(path)


def _render_sidebar(config: dict[str, Any]) -> None:
    """Hiển thị thông tin nhóm 4 thành viên và trạng thái các khối nội dung."""
    st.sidebar.header("Học phần 004759")
    st.sidebar.markdown(
        "**Môn học:** Phân tích và trực quan hóa dữ liệu\n\n"
        "**Thành viên nhóm:**\n"
        "- TV1: Ngô Văn Thắng *(Nhóm trưởng — Khối A, F, H)*\n"
        "- TV2: Đặng Trần Hà *(Khối B — Dữ liệu & Tiền xử lý)*\n"
        "- TV3: Nguyễn Ngọc Bình *(Khối C, D — Biểu đồ & Luật kết hợp)*\n"
        "- TV4: Tạ Huy Hoàng *(Khối E, G — Mô hình Chương 4 & Kiểm thử)*"
    )
    st.sidebar.divider()
    tables_dir = resolve_path(config["paths"]["tables_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    checks = {
        "Từ điển dữ liệu (`data_dictionary.csv`)": (tables_dir / "data_dictionary.csv").exists(),
        "Tối thiểu 8 biểu đồ (`outputs/figures/`)": len(list(figures_dir.glob("*.png"))) >= 8,
        "Luật kết hợp (`rules.csv`)": (tables_dir / "rules.csv").exists(),
        "Kết quả mô hình Chương 4 (`metrics.csv`)": (tables_dir / "metrics.csv").exists(),
        "Phân cụm / Chuỗi thời gian (`block_f_results.csv`)": (tables_dir / "block_f_results.csv").exists(),
        "Bảng ca kiểm thử (`test_cases.csv`)": (tables_dir / "test_cases.csv").exists(),
    }
    st.sidebar.subheader("Tiến độ đầu ra")
    for label, ready in checks.items():
        st.sidebar.write(f"{'✅' if ready else '⏳'} {label}")


def main() -> None:
    """Khởi chạy giao diện demo tổng hợp các khối B–H của học phần 004759."""
    st.set_page_config(
        page_title="Demo Phân tích và Trực quan hóa Dữ liệu (004759)",
        layout="wide",
    )
    config = load_config()
    _render_sidebar(config)

    st.title("Báo cáo Chuyên đề — Phân tích và Trực quan hóa Dữ liệu (004759)")
    st.caption(
        "Nhóm: Ngô Văn Thắng, Đặng Trần Hà, Nguyễn Ngọc Bình, Tạ Huy Hoàng | "
        "Dữ liệu đầu ra được nạp tự động từ `outputs/` và `report/`."
    )

    tables_dir = resolve_path(config["paths"]["tables_dir"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])

    t1, t2, t3, t4 = st.tabs(
        [
            "Khối B: Dữ liệu & Tiền xử lý (TV2)",
            "Khối C & D: Biểu đồ & Luật (TV3)",
            "Khối E & F: Mô hình & Cụm/Chuỗi (TV4, TV1)",
            "Khối G: Ca kiểm thử & Đánh giá (TV4)",
        ]
    )

    with t1:
        clean_df = _read_csv_if_exists(tables_dir / "cleaning_summary.csv")
        dict_df = _read_csv_if_exists(tables_dir / "data_dictionary.csv")
        if clean_df is not None:
            st.dataframe(clean_df, use_container_width=True)
        else:
            st.info("Chưa có `outputs/tables/cleaning_summary.csv` (chờ chốt dữ liệu & chạy `python -m src.01_clean`).")
        if dict_df is not None:
            with st.expander("Từ điển dữ liệu (`data_dictionary.csv`)"):
                st.dataframe(dict_df, use_container_width=True)

    with t2:
        pngs = sorted(figures_dir.glob("*.png"))
        if pngs:
            cols = st.columns(2)
            for idx, img in enumerate(pngs):
                cols[idx % 2].image(str(img), caption=img.name, use_container_width=True)
        else:
            st.info("Chưa có biểu đồ trong `outputs/figures/` (chạy `python -m src.03_plots`).")

        rules_df = _read_csv_if_exists(tables_dir / "rules.csv")
        if rules_df is not None:
            st.subheader("Luật kết hợp (`rules.csv`)")
            st.dataframe(rules_df, use_container_width=True)
        else:
            st.info("Chưa có `outputs/tables/rules.csv` (chạy `python -m src.04_rules`).")

    with t3:
        metrics_df = _read_csv_if_exists(tables_dir / "metrics.csv")
        block_f_df = _read_csv_if_exists(tables_dir / "block_f_results.csv")
        if metrics_df is not None:
            st.subheader("Kết quả mô hình Chương 4 (`metrics.csv`)")
            st.dataframe(metrics_df, use_container_width=True)
        else:
            st.info("Chưa có `outputs/tables/metrics.csv` (chạy `python -m src.05_models` & `06_eval`).")
        if block_f_df is not None:
            st.subheader("Kết quả Khối F — Phân cụm hoặc Chuỗi thời gian")
            st.dataframe(block_f_df, use_container_width=True)
        else:
            st.info("Chưa có `outputs/tables/block_f_results.csv` (chạy `python -m src.07_cluster_or_ts` sau khi giảng viên duyệt).")

    with t4:
        cases_df = _read_csv_if_exists(tables_dir / "test_cases.csv")
        if cases_df is not None:
            st.subheader("Bảng ca kiểm thử (`test_cases.csv`)")
            st.dataframe(cases_df, use_container_width=True)
        else:
            st.info("Chưa có `outputs/tables/test_cases.csv` (chạy `python -m src.06_eval`).")


if __name__ == "__main__":
    main()
