# Task 2 — Đặng Trần Hà (TV2: Dữ liệu & Đặc trưng)

- **Vai trò:** Phụ trách khảo sát, làm sạch dữ liệu (`tien-xu-ly`) và kỹ thuật đặc trưng + xử lý mất cân bằng (`dac-trung`).
- **Subagent phụ trách:** [`.claude/agents/tien-xu-ly.md`](../.claude/agents/tien-xu-ly.md), [`.claude/agents/dac-trung.md`](../.claude/agents/dac-trung.md)
- **Nhánh Git đề xuất:** `feat/tv2-tien-xu-ly`, `feat/tv2-dac-trung`
- **Thước đo bắt buộc:** Đọc [`CLAUDE.md`](../CLAUDE.md) trước khi code. Tuyệt đối không sửa `data/raw/*.csv`; mọi số liệu sinh từ mã; `random_state=42`.

---

## Phần A — Công việc `tien-xu-ly` (Tuần 1–2)

### Đầu vào
- `data/raw/fraudTrain.csv`, `data/raw/fraudTest.csv` (chỉ đọc)

### Đầu việc chi tiết
- [x] **Kiểm tra schema & Lập từ điển dữ liệu (`src/01_clean.py`):**
  - Kiểm tra tên cột thực tế trong `fraudTrain.csv` và `fraudTest.csv` trước khi viết mã.
  - Lập từ điển dữ liệu, phân loại thang đo (định danh, thứ bậc, khoảng, tỷ lệ) và thống kê mô tả → xuất `outputs/tables/data_dictionary.csv`.
- [x ] **Kiểm tra chất lượng & Làm sạch:**
  - Kiểm tra giá trị thiếu (missing), bản ghi trùng lặp (`trans_num`), ngoại lai (IQR) và giá trị vô lý (ví dụ tọa độ ngoài dải, `amt <= 0`, ngày sinh không hợp lệ).
  - Ghi nhận bảng thống kê số dòng/cột **trước và sau** làm sạch.
  - **Quy tắc quan trọng:** **Không tự ý xóa ngoại lai số tiền (`amt`)** vì giao dịch có số tiền lớn rất có thể là gian lận thật.
- [ x] **Xuất dữ liệu sạch:**
  - Chuyển kiểu thời gian (`trans_date_trans_time`), sắp xếp tăng dần theo thời gian và lưu dạng Parquet tại `data/clean/train.parquet` và `data/clean/test.parquet`.

---

## Phần B — Công việc `dac-trung` (Tuần 2)

### Đầu vào
- `data/clean/train.parquet`, `data/clean/test.parquet`

### Đầu việc chi tiết
- [ x] **Chia tập theo thời gian (Anti-Leakage):**
  - Tách `fraudTrain` thành `train` và `validation` (lấy phần cuối theo thời gian), giữ `fraudTest` làm `test`.
- [ x] **Tạo đặc trưng tĩnh & không gian:**
  - Giờ giao dịch, thứ trong tuần, tuổi chủ thẻ (tính tại thời điểm giao dịch từ `dob`), `log(amt)`.
  - Khoảng cách địa lý (Haversine) giữa vị trí chủ thẻ (`lat`, `long`) và cửa hàng (`merch_lat`, `merch_long`).
- [ x] **Tạo đặc trưng chuỗi thời gian theo từng thẻ (`cc_num`) — chỉ dùng quá khứ:**
  - Số giao dịch trong `1h` và `24h` **trước** giao dịch đang xét.
  - Tổng số tiền trong `1h` và `24h` **trước** giao dịch đang xét.
  - Tỷ lệ số tiền giao dịch hiện tại so với trung bình quá khứ của chính thẻ đó.
  - **Lưu ý:** Không bao gồm giao dịch hiện tại hay tương lai trong cửa sổ tính.
- [x ] **Biến đổi & Chọn lọc đặc trưng:**
  - Mã hóa biến phân loại, chuẩn hóa (`scaler`), chọn thuộc tính hoặc PCA (**chỉ fit trên `train`**, sau đó transform sang `val` và `test`).
  - **Không dùng** họ tên (`first`, `last`), địa chỉ (`street`), `trans_num` làm đặc trưng đầu vào mô hình.
- [ x] **Xử lý mất cân bằng lớp:**
  - Viết các hàm `class_weight`, `undersampling`, `SMOTE` (`random_state=42`) **chỉ áp dụng trên tập `train`**.
- [ x] **Xuất dữ liệu đặc trưng & Kiểm thử rò rỉ:**
  - Lưu `data/clean/train_feat.parquet`, `data/clean/val_feat.parquet`, `data/clean/test_feat.parquet`.
  - Bổ sung kiểm thử trong [`tests/test_no_leakage.py`](../tests/test_no_leakage.py) chứng minh đặc trưng không dùng dữ liệu tương lai.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Làm sạch & Từ điển | `src/01_clean.py`, `data/clean/{train,test}.parquet`, `outputs/tables/data_dictionary.csv` | Chạy lại từ dữ liệu gốc không lỗi; bảng trước/sau khớp số dòng |
| Đặc trưng & Mất cân bằng | `src/02_features.py`, `data/clean/{train,val,test}_feat.parquet`, `tests/test_no_leakage.py` | Có unit test chứng minh không rò rỉ dữ liệu tương lai và scaler chỉ fit trên `train` |

## Chuẩn bị vấn đáp (gợi ý)
1. Tại sao không dùng IQR để xóa các giao dịch có `amt` quá cao trong bài toán gian lận?
2. Làm thế nào để tính rolling 1h/24h mà không bị rò rỉ dữ liệu tương lai hoặc chính giao dịch hiện tại?
3. Vì sao chỉ được áp dụng SMOTE/undersampling trên tập `train` mà không làm trước khi chia `train/val`?
