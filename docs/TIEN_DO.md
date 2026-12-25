# Phân chia 4 Task & Theo dõi Tiến độ (`docs/TIEN_DO.md`)

> Hai báo cáo tiến độ nộp cuối **tuần 2** và **tuần 3** (theo [`PHAN_CONG.md`](../PHAN_CONG.md)).

## 1. Danh sách 4 Task theo từng thành viên

| Task | Thành viên | Nhóm công việc (Subagent) | Phụ trách chính | Tài liệu chi tiết | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1** | **Ngô Văn Thắng** (TV1 — Nhóm trưởng) | `bao-cao` (tuần 1, 4) & `do-thi` (tuần 3) | Khung dự án, đồ thị `07_graph.py`, demo Streamlit, báo cáo & slide | [`TASK_TV1_NgoVanThang.md`](TASK_TV1_NgoVanThang.md) | Đang thực hiện (đã dựng khung repo) |
| **Task 2** | **Đặng Trần Hà** (TV2) | `tien-xu-ly` (tuần 1–2) & `dac-trung` (tuần 2) | Làm sạch `01_clean.py`, đặc trưng chống rò rỉ `02_features.py` | [`TASK_TV2_DangTranHa.md`](TASK_TV2_DangTranHa.md) | Chưa bắt đầu |
| **Task 3** | **Nguyễn Ngọc Bình** (TV3) | `truc-quan-hoa` (tuần 2, 4) & `luat-ket-hop` (tuần 2) | Tối thiểu 8 biểu đồ `03_plots.py`, FP-growth/Apriori `04_rules.py` | [`TASK_TV3_NguyenNgocBinh.md`](TASK_TV3_NguyenNgocBinh.md) | Chưa bắt đầu |
| **Task 4** | **Tạ Huy Hoàng** (TV4) | `phan-lop` (tuần 3) & `danh-gia-kiem-thu` (tuần 3) | Huấn luyện/SHAP `05_models.py`, đánh giá/test cases `06_eval.py` | [`TASK_TV4_TaHuyHoang.md`](TASK_TV4_TaHuyHoang.md) | Chưa bắt đầu |

## 2. Thứ tự phụ thuộc giữa 4 Task theo tuần

```text
Tuần 1: [Task 1 - Ngô Văn Thắng: kế hoạch, CRISP-DM, rủi ro]
        [Task 2 - Đặng Trần Hà: từ điển dữ liệu, 01_clean.py]
            │
            ▼
Tuần 2: [Task 2 - Đặng Trần Hà: 02_features.py -> *_feat.parquet]  (Nộp báo cáo tiến độ lần 1)
            ├──► [Task 3 - Nguyễn Ngọc Bình: 03_plots.py (EDA) + 04_rules.py]
            │
            ▼
Tuần 3: [Task 1 - Ngô Văn Thắng: 07_graph.py -> graph_features.parquet]  (Nộp báo cáo tiến độ lần 2)
        [Task 4 - Tạ Huy Hoàng: 05_models.py + 06_eval.py + rà rò rỉ]
            │
            ▼
Tuần 4: [Task 3 - Nguyễn Ngọc Bình: hoàn thiện biểu đồ kết quả mô hình]
        [Task 1 - Ngô Văn Thắng (+ cả nhóm): demo Streamlit, bao_cao.docx/.pdf, slide.pptx]
```

## 3. Tài liệu quản lý liên quan
- Ma trận rủi ro: [`RUI_RO.md`](RUI_RO.md)
- Nhật ký đóng góp từng thành viên: [`DONG_GOP.md`](DONG_GOP.md)
