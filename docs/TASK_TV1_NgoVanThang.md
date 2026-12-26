# Task 1 — Ngô Văn Thắng (TV1: Nhóm trưởng, Khối A, F & H)

- **Vai trò:** Nhóm trưởng — điều phối chung, phụ trách **Khối A** (bài toán & quy trình), **Khối F** (Phân cụm hoặc Chuỗi thời gian khi giảng viên duyệt) và **Khối H** (hồ sơ nhóm, demo, báo cáo & slide) cho học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**.
- **Nhánh Git đề xuất:** `feat/tv1-khoi-a-h`, `feat/tv1-khoi-f`

---

## Phần A — Khối A & Khối H (Tuần 1 và Tuần 4)

### Đầu việc chi tiết
- [ ] **Tuần 1 — Đăng ký đề tài, câu hỏi & quy trình phân tích (Khối A):**
  - Chốt đề tài & nguồn dữ liệu với giảng viên (đảm bảo tối thiểu 5.000 bản ghi và 8 thuộc tính).
  - Điền đầy đủ Phiếu đăng ký (Phụ lục A), kế hoạch 4 tuần & bảng rủi ro (Phụ lục B) trong [`docs/HO_SO_NHOM.md`](HO_SO_NHOM.md).
  - Mô tả bối cảnh, người dùng, ít nhất **3 câu hỏi phân tích** và giải thích cách áp dụng quy trình (**CRISP-DM**, KDD hoặc SEMMA).
- [ ] **Tuần 4 — Demo, Hồ sơ nhóm, Báo cáo & Slide (Khối H):**
  - Hoàn thiện giao diện demo chạy được tại [`app/streamlit_app.py`](../app/streamlit_app.py).
  - Biên soạn báo cáo thuyết minh **20–30 trang** A4 (`report/bao_cao.docx`, `report/bao_cao.pdf`) theo cấu trúc 7 chương + phụ lục.
  - Biên soạn slide **10–12 trang** (`report/slide.pptx`).
  - Tổng hợp Phụ lục C (bảng tự đánh giá đóng góp có xác nhận cả nhóm) và mục khai báo công cụ AI đã dùng.

---

## Phần B — Khối F: Phân cụm hoặc Chuỗi thời gian (Tuần 3, sau khi giảng viên duyệt)

### Đầu vào
- `data/clean/*.parquet` (từ TV2)

### Đầu việc chi tiết
- [ ] **Lựa chọn kỹ thuật Chương 5 phù hợp với dữ liệu (`src/07_cluster_or_ts.py`):**
  - Áp dụng **Phân cụm** (k-means / phân cụm phân cấp) hoặc **Chuỗi thời gian** (phân rã xu hướng/mùa vụ, trung bình trượt, dự báo) tùy theo đề tài được giảng viên duyệt.
  - Giải thích rõ cách chọn tham số (ví dụ: phương pháp khuỷu tay & hệ số silhouette cho số cụm $k$, hoặc độ dài cửa sổ thời gian).
- [ ] **Xuất kết quả & trực quan hóa Khối F:**
  - Xuất bảng kết quả sang `outputs/tables/block_f_results.csv` và biểu đồ vào `outputs/figures/block_f_*.png`.
  - Phối hợp TV4 bổ sung phần đánh giá kỹ thuật Khối F (và 1 nội dung mở rộng theo quy định nhóm 4 người).

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Khối A & Hồ sơ nhóm | `docs/HO_SO_NHOM.md`, `README.md`, `requirements.txt` | Đủ Phiếu đăng ký, >=3 câu hỏi, quy trình, kế hoạch, rủi ro, đóng góp 100% |
| Khối F (Cụm / Chuỗi thời gian) | `src/07_cluster_or_ts.py`, `outputs/tables/block_f_results.csv`, `outputs/figures/block_f_*.png` | Đúng kỹ thuật Chương 5 đã duyệt; có giải thích cách chọn tham số |
| Demo, Báo cáo & Slide | `app/streamlit_app.py`, `report/bao_cao.docx`, `report/bao_cao.pdf`, `report/slide.pptx` | Demo chạy không lỗi; báo cáo 20–30 trang, slide 10–12 trang, số liệu khớp mã nguồn |
