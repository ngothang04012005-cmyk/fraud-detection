# Task 4 — Tạ Huy Hoàng (TV4: Mô hình & Đánh giá kiểm thử)

- **Vai trò:** Phụ trách huấn luyện, tinh chỉnh mô hình phân lớp (`phan-lop`) và đánh giá, kiểm thử, phân tích lỗi (`danh-gia-kiem-thu`).
- **Subagent phụ trách:** [`.claude/agents/phan-lop.md`](../.claude/agents/phan-lop.md), [`.claude/agents/danh-gia-kiem-thu.md`](../.claude/agents/danh-gia-kiem-thu.md)
- **Nhánh Git đề xuất:** `feat/tv4-phan-lop`, `feat/tv4-danh-gia-kiem-thu`
- **Thước đo bắt buộc:** Đọc [`CLAUDE.md`](../CLAUDE.md) trước khi code. `random_state=42`; **không dùng tập `test` để chọn mô hình hay ngưỡng**; ở vai trò kiểm thử chỉ báo lỗi, không tự sửa mã của thành viên khác.

---

## Phần A — Công việc `phan-lop` (Tuần 3)

### Đầu vào
- `data/clean/{train,val,test}_feat.parquet` (từ TV2)
- `outputs/tables/graph_features.parquet` (từ TV1 — để so sánh trước/sau khi thêm đặc trưng đồ thị)

### Đầu việc chi tiết
- [ ] **Xây dựng mốc cơ sở & Mô hình nền tảng (`src/05_models.py`):**
  - Mốc cơ sở (baseline đơn giản): luật ngưỡng số tiền chọn trên tập `train`.
  - Huấn luyện `Logistic Regression`, `Decision Tree`, `Random Forest`.
- [ ] **Xử lý mất cân bằng & Tinh chỉnh theo thời gian:**
  - So sánh hiệu năng khi **có** và **không** xử lý mất cân bằng (dùng hàm từ TV2 trên `train`).
  - Tinh chỉnh siêu tham số theo thời gian (validation theo thời gian / `TimeSeriesSplit`) → xuất `outputs/tables/tuning.csv`.
- [ ] **Phần Học máy nâng cao:**
  - Triển khai `XGBoost` và một mô hình phát hiện bất thường (`Isolation Forest` hoặc `Autoencoder` với `PyTorch`).
  - Chọn ngưỡng quyết định tối ưu trên tập `validation`.
  - Giải thích đóng góp đặc trưng cho mô hình tốt nhất bằng **SHAP**.
- [ ] **Lưu kết quả:**
  - Lưu model vào `outputs/models/` và dự đoán xác suất/nhãn ra `outputs/tables/predictions.parquet`.

---

## Phần B — Công việc `danh-gia-kiem-thu` (Tuần 3)

### Đầu vào
- `outputs/tables/predictions.parquet` và toàn bộ mã nguồn trong `src/`

### Đầu việc chi tiết
- [ ] **Tính chỉ số đánh giá (`src/06_eval.py`):**
  - Tính `Precision`, `Recall`, `F1`, ma trận nhầm lẫn, `ROC-AUC`, `PR-AUC` → lưu `outputs/tables/metrics.csv`.
  - Phối hợp TV1 bổ sung kết quả so sánh mô hình trước và sau khi ghép đặc trưng đồ thị (`07_graph.py`).
- [ ] **Lập bảng ca kiểm thử:**
  - Tạo `outputs/tables/test_cases.csv` gồm các cột: dữ liệu đầu vào, kết quả mong đợi, kết quả thực tế, nhận xét.
- [ ] **Phân tích lỗi:**
  - Phân tích các ca bỏ sót (`False Negative`) và ca cảnh báo nhầm (`False Positive`) vào `report/phan_tich_loi.md`.
  - Đề xuất hướng điều chỉnh ngưỡng/đặc trưng và gửi lại cho phần `phan-lop` thử nghiệm trên `validation`.
- [ ] **Rà soát rò rỉ dữ liệu:**
  - Kiểm tra rò rỉ dữ liệu trên toàn pipeline (`src/01`..`07`) và cập nhật [`tests/test_no_leakage.py`](../tests/test_no_leakage.py); **chỉ báo lỗi cho thành viên phụ trách, không tự sửa mã của người khác**.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Huấn luyện & SHAP | `src/05_models.py`, `outputs/models/`, `outputs/tables/predictions.parquet`, `outputs/tables/tuning.csv` | Không dùng `test` để chọn mô hình hay ngưỡng; có giải thích SHAP |
| Đánh giá & Kiểm thử | `src/06_eval.py`, `outputs/tables/metrics.csv`, `outputs/tables/test_cases.csv`, `report/phan_tich_loi.md` | Kết quả chạy lại giống hệt nhau (`random_state=42`); có bảng test cases và phân tích lỗi |

## Chuẩn bị vấn đáp (gợi ý)
1. Vì sao trong phát hiện gian lận lại ưu tiên `PR-AUC` và `Recall` hơn `Accuracy`?
2. Tại sao phải chọn ngưỡng xác suất trên `validation` trước khi chạy một lần cuối trên `test`?
3. Giải thích ý nghĩa biểu đồ `SHAP` của mô hình tốt nhất và khác biệt giữa mô hình có giám sát (`XGBoost`) với phát hiện bất thường (`Isolation Forest`/`Autoencoder`).
