# Theo dõi tiến độ dự án (`docs/TIEN_DO.md`)

> **TODO:** Cập nhật trạng thái từng mốc công việc theo tuần.

| Tuần | Mốc công việc | Phụ trách | Trạng thái | Ghi chú |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Khởi tạo khung repo, config, phân công, quy tắc agent | TV1 (cả nhóm) | Hoàn thành | Đã dựng cấu trúc chuẩn & `.claude/agents/` |
| 2 | EDA trên `notebooks/eda.ipynb`, chốt `val_split_date` | TV3, TV2 | Chưa bắt đầu | Đưa dữ liệu gốc vào `data/raw/` |
| 3 | Hoàn thiện `01_clean.py`, `02_features.py`, `test_no_leakage.py` | TV2 | Chưa bắt đầu | Đảm bảo không rò rỉ dữ liệu |
| 4 | Hoàn thiện `03_plots.py`, `04_rules.py`, `07_graph.py` | TV3, TV1 | Chưa bắt đầu | Xuất figures, tables & graph features |
| 5 | Huấn luyện & đánh giá (`05_models.py`, `06_eval.py`) | TV4 | Chưa bắt đầu | Tối ưu PR-AUC & Recall@FPR |
| 6 | Tích hợp `app/streamlit_app.py`, hoàn thiện `report/` | TV1 (cả nhóm) | Chưa bắt đầu | Kiểm thử toàn bộ pipeline |
