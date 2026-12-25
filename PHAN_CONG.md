# Phân công nhiệm vụ nhóm (PHAN_CONG.md)

> **TODO:** Điền đầy đủ Họ tên, MSSV, GitHub username của từng thành viên vào bảng bên dưới.

## 1. Bảng phân công tổng thể

| Mã TV | Họ và tên | MSSV | GitHub | Vai trò chính | Module / Thư mục phụ trách |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TV1** | *TODO* | *TODO* | `@ngothang04012005-cmyk` *(cập nhật nếu khác)* | Nhóm trưởng, Graph & Tích hợp Demo | `src/07_graph.py`, `src/utils.py`, `app/streamlit_app.py`, `docs/`, `report/` |
| **TV2** | *TODO* | *TODO* | *TODO* | Xử lý dữ liệu & Kỹ thuật đặc trưng | `src/01_clean.py`, `src/02_features.py`, phối hợp `tests/test_no_leakage.py` |
| **TV3** | *TODO* | *TODO* | *TODO* | EDA, Trực quan hóa & Hệ luật | `notebooks/eda.ipynb`, `src/03_plots.py`, `src/04_rules.py` |
| **TV4** | *TODO* | *TODO* | *TODO* | Mô hình Học máy & Đánh giá | `src/05_models.py`, `src/06_eval.py`, tối ưu siêu tham số |

## 2. Chi tiết đầu việc theo thành viên

### TV1 — Graph Analytics & Tích hợp hệ thống
- Thiết kế và triển khai `src/07_graph.py` (xây dựng đồ thị giao dịch thẻ–merchant / thực thể dùng chung, trích xuất đặc trưng mạng lưới không rò rỉ tương lai).
- Quản lý `configs/config.yaml`, `src/utils.py`, hợp nhất pipeline đầu cuối.
- Xây dựng giao diện demo `app/streamlit_app.py` và tổng hợp `docs/`, `report/`.

### TV2 — Data Cleaning & Feature Engineering
- Triển khai `src/01_clean.py`: kiểm tra schema, ép kiểu thời gian/số, xử lý trùng lặp/ngoại lệ mà không đụng `data/raw/`.
- Triển khai `src/02_features.py`: đặc trưng thời gian, tần suất/vận tốc giao dịch (velocity), khoảng cách địa lý (Haversine giữa chủ thẻ và merchant), tỷ lệ chi tiêu lịch sử (causal rolling).
- Phối hợp viết các ca kiểm thử chống rò rỉ trong `tests/test_no_leakage.py`.

### TV3 — EDA Plots & Rule-Based Engine
- Khám phá dữ liệu trên `notebooks/eda.ipynb` (phân phối nhãn `is_fraud`, khung thời gian, category, giờ giao dịch, vùng địa lý).
- Triển khai `src/03_plots.py` xuất biểu đồ chuẩn báo cáo vào `outputs/figures/`.
- Triển khai `src/04_rules.py` xây dựng tập luật nghiệp vụ (baseline giải thích được) và xuất bảng đánh giá vào `outputs/tables/`.

### TV4 — ML Modeling & Evaluation
- Triển khai `src/05_models.py`: Logistic Regression (baseline), LightGBM, XGBoost, xử lý mất cân bằng lớp và hiệu chỉnh xác suất (calibration).
- Triển khai `src/06_eval.py`: tính PR-AUC, ROC-AUC, Precision@K, Recall@FPR, chọn ngưỡng tối ưu chi phí và lưu bảng kết quả vào `outputs/tables/`.

## 3. Quy ước làm việc Git

- Mỗi thành viên làm việc trên nhánh riêng theo quy ước: `feat/tv<so>-<ten-viec>` (ví dụ: `feat/tv2-clean-pipeline`).
- Không push trực tiếp code chưa chạy qua `tests/test_no_leakage.py` lên `main`.
- Ghi nhận chi tiết đóng góp hàng tuần vào [`docs/DONG_GOP.md`](docs/DONG_GOP.md).
