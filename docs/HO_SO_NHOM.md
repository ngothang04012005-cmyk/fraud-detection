# Hồ sơ làm việc nhóm — Học phần 004759 (Phụ lục A–D)

Tài liệu quản lý theo chuẩn đề cương báo cáo chuyên đề học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**.

---

## Phụ lục A — Phiếu đăng ký nhóm và đề tài

| Mục | Thông tin |
| :--- | :--- |
| **Lớp và tên nhóm** | `[TODO: Điền lớp học phần và tên nhóm]` |
| **Đề tài chọn (1–5)** | `[TODO: Chốt đề tài với giảng viên (ví dụ Đề 1–5 trong đề cương 004759)]` |
| **Dữ liệu sử dụng và nguồn** | `[TODO: Ghi tên bộ dữ liệu công khai và nguồn trích dẫn đã được giảng viên duyệt]` |
| **Câu hỏi phân tích 1** | `[TODO: Đặt câu hỏi 1 bám sát dữ liệu đã chọn]` |
| **Câu hỏi phân tích 2** | `[TODO: Đặt câu hỏi 2 bám sát dữ liệu đã chọn]` |
| **Câu hỏi phân tích 3** | `[TODO: Đặt câu hỏi 3 bám sát dữ liệu đã chọn]` |

### Thành viên nhóm (4 sinh viên — làm thêm ít nhất 1 nội dung mở rộng theo quy định)

| STT | Họ và tên | Mã sinh viên | Vai trò trong nhóm |
| :---: | :--- | :---: | :--- |
| 1 | **Ngô Văn Thắng** | `[TODO]` | Nhóm trưởng — Khối A, Khối F (Phân cụm / Chuỗi thời gian) & Khối H (Báo cáo, Demo) |
| 2 | **Đặng Trần Hà** | `[TODO]` | Dữ liệu và tiền xử lý — Khối B (`01_clean.py`, `02_features.py`) |
| 3 | **Nguyễn Ngọc Bình** | `[TODO]` | Trực quan hóa và Luật kết hợp — Khối C & Khối D (`03_plots.py`, `04_rules.py`) |
| 4 | **Tạ Huy Hoàng** | `[TODO]` | Mô hình Chương 4, Đánh giá & Kiểm thử — Khối E & Khối G (`05_models.py`, `06_eval.py`) |

---

## Phụ lục B — Kế hoạch, phân công, tiến độ và rủi ro

### 1. Kế hoạch theo tuần

| Tuần | Công việc | Người phụ trách | Sản phẩm | Trạng thái |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Chốt đề tài, dữ liệu, >=3 câu hỏi phân tích; chọn quy trình phân tích (CRISP-DM / KDD / SEMMA); lập kế hoạch & bảng rủi ro (Khối A) | **Ngô Văn Thắng** (TV1) & cả nhóm | Phiếu đăng ký (Phụ lục A), Kế hoạch & Rủi ro (Phụ lục B) | Chưa chốt đề tài |
| **2** | Khối B, C, D: Từ điển dữ liệu, làm sạch, biến đổi (`01_clean.py`, `02_features.py`); >=8 biểu đồ khám phá (`03_plots.py`); Apriori/FP-growth & tương quan (`04_rules.py`); nộp báo cáo tiến độ lần 1 | **Đặng Trần Hà** (TV2), **Nguyễn Ngọc Bình** (TV3) | `data/clean/*.parquet`, `data_dictionary.csv`, `outputs/figures/*.png`, `rules.csv` | Chưa bắt đầu |
| **3** | Khối E, F, G: >=2 mô hình Chương 4 (`05_models.py`), Phân cụm hoặc Chuỗi thời gian (`07_cluster_or_ts.py`), độ đo, bảng ca kiểm thử & phân tích lỗi (`06_eval.py`); nộp báo cáo tiến độ lần 2 | **Tạ Huy Hoàng** (TV4), **Ngô Văn Thắng** (TV1) | `metrics.csv`, `tuning.csv`, `block_f_results.csv`, `test_cases.csv`, bản nháp báo cáo | Chưa bắt đầu |
| **4** | Hoàn thiện biểu đồ kết quả mô hình (`03_plots.py`), chạy demo Streamlit (`app/streamlit_app.py`), báo cáo 20–30 trang & slide 10–12 trang | **Ngô Văn Thắng** (TV1) & cả nhóm | `report/bao_cao.docx`, `.pdf`, `report/slide.pptx`, tệp nén sản phẩm cuối | Chưa bắt đầu |

### 2. Bảng quản lý rủi ro

| Rủi ro | Khả năng xảy ra | Mức ảnh hưởng | Biện pháp xử lý | Người theo dõi |
| :--- | :---: | :---: | :--- | :--- |
| Đề tài / bộ dữ liệu chưa được giảng viên duyệt kịp trong tuần 1 | Trung bình | Cao | Chốt sớm đề tài gợi ý trong đề cương `004759` trước khi viết mã cụ thể | Ngô Văn Thắng (TV1) |
| Rò rỉ dữ liệu khi chuẩn hóa, chọn thuộc tính hoặc chia tập | Trung bình | Cao | Chỉ fit bộ tiền xử lý trên tập huấn luyện; kiểm tra qua `tests/test_no_leakage.py` | Đặng Trần Hà (TV2) & Tạ Huy Hoàng (TV4) |
| Dữ liệu có kích thước lớn so với máy cá nhân | Cao | Trung bình | Lưu dạng Parquet, tối ưu kiểu dữ liệu hoặc lấy mẫu có phương pháp theo quy định | Đặng Trần Hà (TV2) |
| Số lượng hoặc định dạng biểu đồ chưa đủ 4 loại / thiếu đơn vị | Thấp | Trung bình | Rà soát theo checklist 8 biểu đồ (phân bố, quan hệ, nhóm/thời gian, mô hình) | Nguyễn Ngọc Bình (TV3) |

---

## Phụ lục C — Bảng tự đánh giá đóng góp (cập nhật khi hoàn thành)

> Tổng tỷ lệ đóng góp của cả nhóm bằng **100%** và có xác nhận của cả 4 thành viên.

| STT | Họ và tên | Phần việc đã làm | Minh chứng | Tỷ lệ đóng góp (%) | Xác nhận |
| :---: | :--- | :--- | :--- | :---: | :---: |
| 1 | **Ngô Văn Thắng** | `[TODO]` | `[TODO]` | `[TODO]` | `[ ]` |
| 2 | **Đặng Trần Hà** | `[TODO]` | `[TODO]` | `[TODO]` | `[ ]` |
| 3 | **Nguyễn Ngọc Bình** | `[TODO]` | `[TODO]` | `[TODO]` | `[ ]` |
| 4 | **Tạ Huy Hoàng** | `[TODO]` | `[TODO]` | `[TODO]` | `[ ]` |

---

## Phụ lục D — Mẫu bảng ca kiểm thử (`outputs/tables/test_cases.csv`)

| Mã ca | Mục tiêu kiểm thử | Dữ liệu kiểm thử | Kết quả mong đợi | Kết quả thực tế | Nhận xét và điều chỉnh |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `KT01` | `[Ví dụ theo đề: kiểm tra khả năng phân lớp hoặc chống rò rỉ]` | `[TODO]` | `[TODO]` | `[Chưa chạy]` | `[TODO]` |
