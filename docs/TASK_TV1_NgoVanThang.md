# Task 1 — Ngô Văn Thắng (TV1: Nhóm trưởng, `B1`, `B6`, `B10`)

- **Hồ sơ:** `HMNC_BCCD_N19_De1` (`G = 19`, `SEED = 2045`)
- **Module phụ trách:** [`src/data_prep.py`](../src/data_prep.py), [`src/features.py`](../src/features.py), [`run_all.py`](../run_all.py), [`README.md`](../README.md), [`report/`](../report/README.md)

## Đầu việc chi tiết

### 1. B1 — Bài toán, dữ liệu, EDA và chia tập 60/20/20 (`src/data_prep.py`)
- [ ] Chạy `python data/download_data.py` tải `data/creditcard.csv` (OpenML `data_id=1597`), ghi ngày tải, kích thước (bytes) và SHA-256 vào `README.md`.
- [ ] Phát biểu bài toán nghiệp vụ (B1.1): người dùng, chi phí sai lầm cụ thể, lý do chọn **AP** làm chỉ số chính (không dùng accuracy vì mẫu hợp lệ chiếm ~99,83%).
- [ ] Lập từ điển dữ liệu đầy đủ 31 biến và phối hợp TV3 vẽ $\ge 4$ hình EDA có nhận xét định lượng (B1.2, B1.3).
- [ ] Xử lý các bản ghi trùng lặp hoàn toàn (không để bản trùng nằm ở hai tập khác nhau), sắp xếp theo `Time` và chia 60/20/20 theo thời gian (`train` / `val` / `test`, không xáo trộn); chuẩn hóa z-score `Time`, `Amount` chỉ fit trên `train` (B1.4).

### 2. B6 — Đặc trưng mới, Fisher, PCA & LDA tự cài đặt (`src/features.py`)
- [ ] Phân tích thang đo và tính tiêu chí Fisher cho từng đặc trưng gốc; kiểm chứng `V1–V28` đúng là thành phần chính (trung bình ~0, tương quan gần đường chéo, phương sai giảm dần) (B6.1).
- [ ] Tạo $\ge 5$ đặc trưng mới (giờ `sin/cos` từ `Time` kèm kiểm chứng giả định mốc 0 giờ, `log(1 + Amount)`, cờ ban đêm, khoảng cách Mahalanobis của `V1–V28` đến tâm lớp hợp lệ fit trên `train`, mật độ giao dịch toàn hệ thống trong cửa sổ quá khứ), lập bảng Fisher trước/sau (B6.2).
- [ ] **Tự cài đặt bằng NumPy thuần** `PCA` (khớp `sklearn` đến $10^{-6}$, giải thích $\ge 2$ PC qua loadings, sai số tái tạo) và `LDA` hai lớp (B6.3, B6.4).
- [ ] Chọn đặc trưng theo $\ge 2$ họ (lọc / bọc / nhúng) và lập bảng so sánh 4 bộ đặc trưng trên cùng mô hình với khoảng tin cậy/độ lệch chuẩn (B6.5).

### 3. B2, B10 & Báo cáo tổng hợp
- [ ] Phối hợp viết Chương 2 Cơ sở lý thuyết (`B2.1`) và $\ge 1$ suy dẫn tự viết từng bước (`B2.2`, ví dụ hướng chiếu PCA hoặc gradient BCE có trọng số).
- [ ] Hoàn thiện `run_all.py --seed 2045` chạy lại toàn bộ trong $\le 60$ phút; ghép báo cáo `HMNC_BCCD_N19_De1.docx`/`.pdf` (thân `25–35` trang), slide $\le 15$ trang, Phụ lục B (có chữ ký), Phụ lục C (khai báo AI) và Phụ lục D (truy vết số liệu).
- [ ] *(Điểm thưởng +0,25đ, tùy chọn)* Tích hợp giao diện demo Streamlit/Gradio kèm chỉ số trôi dữ liệu PSI (Mục 6.5).
