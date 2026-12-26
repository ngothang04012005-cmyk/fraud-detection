# Task 4 — Tạ Huy Hoàng (TV4: Khối E & G — Mô hình Chương 4, Đánh giá & Kiểm thử)

- **Vai trò:** Phụ trách xây dựng mô hình phân lớp/dự đoán Chương 4 (Khối E) và đánh giá, bảng ca kiểm thử, phân tích lỗi (Khối G) cho học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**.
- **Nhánh Git đề xuất:** `feat/tv4-khoi-e-g`

---

## Phần A — Khối E: Mô hình Chương 4 (`src/05_models.py`, Tuần 3)

### Đầu vào
- Dữ liệu đã chuẩn bị từ TV2 trong `data/clean/`

### Đầu việc chi tiết
- [ ] **Cài đặt tối thiểu 2 mô hình đã học ở Chương 4:**
  - Ví dụ: **Cây quyết định (`DecisionTreeClassifier`)**, **Random Forest (`RandomForestClassifier`)** (có thể bổ sung `LogisticRegression` hoặc mô hình hồi quy/phân lớp phù hợp bài toán).
- [ ] **Chia tập hợp lý & Điều chỉnh tham số:**
  - Đảm bảo tách tập huấn luyện và kiểm tra hợp lý, không rò rỉ dữ liệu.
  - Điều chỉnh ít nhất **1 siêu tham số** (ví dụ `max_depth`, `n_estimators`, `min_samples_split`) và so sánh kết quả trước/sau điều chỉnh → lưu `outputs/tables/tuning.csv`.
- [ ] **Lưu mô hình & Dự đoán:**
  - Lưu mô hình tốt nhất vào `outputs/models/` và kết quả dự đoán vào `outputs/tables/predictions.parquet`.

---

## Phần B — Khối G: Đánh giá, Bảng ca kiểm thử & Phân tích lỗi (`src/06_eval.py`, Tuần 3)

### Đầu vào
- Mô hình & dự đoán từ `05_models.py` (và kết quả Khối F từ TV1)

### Đầu việc chi tiết
- [ ] **Tính độ đo đánh giá phù hợp (`outputs/tables/metrics.csv`):**
  - Chọn độ đo phù hợp cho từng kỹ thuật (ví dụ Precision, Recall, F1, Accuracy, ma trận nhầm lẫn cho phân lớp; MAE, RMSE, $R^2$ cho dự báo; Silhouette cho phân cụm) và lập bảng so sánh các mô hình.
- [ ] **Xây dựng bảng ca kiểm thử (`outputs/tables/test_cases.csv`):**
  - Theo mẫu Phụ lục D trong [`docs/HO_SO_NHOM.md`](HO_SO_NHOM.md): Mã ca, Mục tiêu kiểm thử, Dữ liệu kiểm thử, Kết quả mong đợi, Kết quả thực tế, Nhận xét và điều chỉnh.
- [ ] **Phân tích lỗi & Rà kiểm thử (`report/phan_tich_loi.md`, `tests/test_no_leakage.py`):**
  - Phân tích các trường hợp dự đoán sai và đề xuất điều chỉnh tham số/đặc trưng để cải thiện kết quả.
  - Hoàn thiện kiểm thử chống rò rỉ trong [`tests/test_no_leakage.py`](../tests/test_no_leakage.py).

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Mô hình Chương 4 (Khối E) | `src/05_models.py`, `outputs/models/`, `outputs/tables/predictions.parquet`, `tuning.csv` | >= 2 mô hình Chương 4; có điều chỉnh >= 1 tham số và bảng so sánh |
| Đánh giá & Kiểm thử (Khối G) | `src/06_eval.py`, `outputs/tables/metrics.csv`, `test_cases.csv`, `report/phan_tich_loi.md` | Có bảng ca kiểm thử đầy đủ; phân tích lỗi & đề xuất cải thiện; số liệu tái lập |
