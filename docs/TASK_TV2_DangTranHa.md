# Task 2 — Đặng Trần Hà (TV2: Khối B — Dữ liệu & Tiền xử lý)

- **Vai trò:** Phụ trách thu thập, mô tả dữ liệu, làm sạch và chuẩn bị thuộc tính (Khối B) cho học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**.
- **Nhánh Git đề xuất:** `feat/tv2-khoi-b`

---

## Phần A — Làm sạch & Từ điển dữ liệu (`src/01_clean.py`, Tuần 1–2)

### Đầu vào
- Tệp dữ liệu gốc trong `data/raw/` (chỉ đọc, không sửa đổi tệp gốc)

### Đầu việc chi tiết
- [ ] **Từ điển dữ liệu & Thống kê mô tả:**
  - Lập từ điển dữ liệu, phân loại thang đo (định danh, thứ bậc, khoảng, tỷ lệ) và thống kê mô tả → `outputs/tables/data_dictionary.csv`.
- [ ] **Làm sạch dữ liệu:**
  - Kiểm tra giá trị thiếu, ngoại lai, trùng lặp và giá trị không nhất quán.
  - Xuất bảng thống kê số liệu **trước và sau** làm sạch → `outputs/tables/cleaning_summary.csv`.
- [ ] **Lưu dữ liệu sạch:**
  - Lưu dữ liệu đã làm sạch ra tệp riêng dạng Parquet trong `data/clean/`.

---

## Phần B — Chuyển hóa, Chuẩn hóa & Giảm chiều (`src/02_features.py`, Tuần 2)

### Đầu vào
- Dữ liệu sạch trong `data/clean/`

### Đầu việc chi tiết
- [ ] **Chia tập huấn luyện và kiểm tra hợp lý:**
  - Chia theo thứ tự thời gian (nếu bài toán chuỗi thời gian) hoặc chia phân tầng (nếu phân lớp), không làm rò rỉ dữ liệu.
- [ ] **Tích hợp & Chuyển hóa dữ liệu:**
  - Thực hiện ít nhất một phép tích hợp hoặc chuyển hóa (chuẩn hóa, rời rạc hóa, mã hóa thuộc tính phân loại).
- [ ] **Giảm chiều hoặc Chọn thuộc tính:**
  - Thực hiện chọn thuộc tính hoặc giảm chiều (PCA), chỉ fit tham số trên tập huấn luyện rồi biến đổi sang tập kiểm tra.
  - Lưu bộ dữ liệu sau biến đổi vào `data/clean/` và bảng tóm tắt tại `outputs/tables/feature_selection_summary.csv`.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Làm sạch & Từ điển | `src/01_clean.py`, `data/clean/*.parquet`, `outputs/tables/data_dictionary.csv`, `cleaning_summary.csv` | Chạy lại từ dữ liệu gốc không lỗi; có số liệu trước và sau |
| Chuyển hóa & Giảm chiều | `src/02_features.py`, `data/clean/{train,test}_features.parquet`, `feature_selection_summary.csv` | Phép chuẩn hóa/PCA chỉ fit trên tập huấn luyện |
