# Task 1: Dữ liệu và Gradient Descent

- **Thành viên phụ trách:** **Ngô Văn Thắng** (TV1 — Nhóm trưởng)
- **Khối nội dung 004295:** `B1` (Bài toán & Dữ liệu), `B3` (Tối ưu & Mô hình tuyến tính), `B10` (Tái lập & Truy vết)
- **Phụ thuộc:** Hoàn thành phần tải và chia dữ liệu (`download_data.py`, `data_prep.py`) đầu tiên để mở khóa dữ liệu đầu vào cho Task 2, Task 3 và Task 4; hoàn thiện `optim_linear.py` song song với Giai đoạn 2.

---

## 1. Danh sách đầu việc kỹ thuật

- [x] **[Sửa]** Làm sạch dữ liệu ULB (`data_id=1597`), kiểm tra giá trị thiếu/bất thường, xử lý triệt để dòng trùng lặp chính xác (`exact duplicates`), tính và lưu mã kiểm tra `SHA-256` của tệp gốc, xuất ít nhất 4 hình EDA kỹ thuật vào `results/figures/` (tỉ lệ mất cân bằng lớp, phân phối `Amount`/`log1p(Amount)`, mật độ giao dịch theo `Time`, phân phối các biến ẩn danh `V1`–`V28` và ngoại lai).
- [x] **[Mới]** Chuẩn hóa phát biểu bài toán nhị phân, hàm chi phí sai lầm phụ thuộc `Amount` (bỏ sót gian lận mất `Amount`, cảnh báo nhầm tốn `c`), và từ điển dữ liệu đầy đủ 30 đặc trưng + nhãn `Class` (dạng bảng kỹ thuật trong `README.md` / `results/tables/`).
- [x] **[Sửa]** Chia dữ liệu 60% / 20% / 20% theo thứ tự thời gian (`Time`), kiểm chứng `0` dòng trùng lặp nằm chung giữa hai tập khác nhau; khớp chuẩn hóa Z-score (`StandardScaler`) duy nhất trên `train` rồi biến đổi cho `val` và `test` với `SEED = 2045`.
- [x] **[Sửa]** Tự cài đặt Hồi quy Logistic nhị phân bằng NumPy thuần trong `src/optim_linear.py` (sigmoid ổn định số chống tràn `exp`, hàm mất mát BCE có trọng số lớp `w_pos`, không chính quy hóa hệ số tự do `bias`).
- [x] **[Mới]** Tự cài đặt đầy đủ 4 thuật toán tối ưu: Batch Gradient Descent (`gd`), Stochastic Gradient Descent (`sgd`, xáo trộn theo `SEED = 2045`), Mini-batch GD (`minibatch`), và Momentum (`momentum`, có thể bổ sung Nesterov/Adam để phân tích sâu).
- [x] **[Mới]** Chạy thực nghiệm ma trận siêu tham số với ít nhất 4 tốc độ học `eta` (ví dụ `1e-3`, `1e-2`, `0.1`, `1.0` đến ngưỡng dao động/phân kỳ), so sánh trực tiếp giữa dữ liệu **có chuẩn hóa** vs **không chuẩn hóa**, khảo sát `L2`, xuất bảng và biểu đồ đường cong mất mát / `AP` theo vòng lặp.
- [x] **[Mới]** Cài đặt `check_logistic_gradient` bằng sai phân hữu hạn trên `float64` và chạy đối chứng với `sklearn.linear_model.LogisticRegression` cùng điều kiện trọng số / chính quy hóa.
- [x] **[Mới]** Ghim phiên bản thư viện trong `requirements.txt`, đồng bộ đường ống điều phối `run_all.py --seed 2045` và cập nhật bảng truy vết kỹ thuật (mã nguồn ↔ số liệu/hình/bảng ở `results/`) + thông số `SHA-256` trong `README.md` *(hoàn tất phần Task 1; phần truy vết của TV2–TV4 sẽ nối tiếp khi 3 task kia hoàn thành)*.

---

## 2. Sản phẩm đầu ra (Deliverables)

- `data/download_data.py`: Tải tập dữ liệu ULB từ OpenML/nội bộ, kiểm tra kích thước 284.807 × 31, in `SHA-256`.
- `src/data_prep.py`: Làm sạch, chia 60/20/20 theo `Time`, chuẩn hóa `fit` trên `train`, xuất `>= 4` hình EDA và bảng từ điển/thống kê mô tả vào `results/`.
- `src/optim_linear.py`: 4 bộ tối ưu NumPy (`gd`, `sgd`, `minibatch`, `momentum`), kiểm tra gradient, đối chứng `sklearn`, thực nghiệm `>= 4` learning rate + có/không chuẩn hóa.
- `run_all.py`, `requirements.txt`, `README.md`: Điều phối 1 lệnh `--seed 2045`, ghim môi trường và bảng truy vết kỹ thuật.

---

## 3. Kết quả nghiệm thu

| Hạng mục kiểm tra | Tiêu chí bắt buộc để đạt (PASS) | Cách kiểm chứng |
| :--- | :--- | :--- |
| **Dữ liệu gốc & SHA-256** | Đủ 284.807 dòng, 31 cột, 492 mẫu `Class = 1` (~0,1727%); chuỗi `SHA-256` thực tế được ghi vào `README.md`. | Chạy `python data/download_data.py` và đối chiếu stdout với `README.md`. |
| **Chia tập & Chống rò rỉ (`B1`)** | Chia 60/20/20 theo `Time` thỏa `max(Time_train) <= min(Time_val)` và `max(Time_val) <= min(Time_test)`; `0` dòng trùng lặp cắt ngang giữa 2 tập; scaler chỉ `fit` trên `train`. | Kiểm tra assert trong `src/data_prep.py` và chạy `pytest -v tests/test_core_algorithms.py`. |
| **EDA & Từ điển dữ liệu** | Có tối thiểu 4 hình EDA rõ đơn vị/trục lưu trong `results/figures/` và bảng từ điển dữ liệu + định nghĩa chi phí bài toán lưu ở `results/tables/` hoặc `README.md`. | Kiểm tra danh sách tệp sinh ra sau bước `data_prep`. |
| **Thuật toán tối ưu NumPy (`B3`)** | Không dùng solver thư viện cho phần lõi; đủ 4 chế độ `'gd'`, `'sgd'`, `'minibatch'`, `'momentum'`; không áp L2 lên `bias`; dùng `SEED = 2045`. | Rà soát `src/optim_linear.py` và log chạy bước `optim_linear`. |
| **Kiểm tra gradient (`B3.4`)** | Sai số tương đối `||g_analytic - g_fd|| / max(||g_analytic||, ||g_fd||)` trên `float64` đạt **`<= 1e-6`**. | Chạy `check_logistic_gradient` và bài kiểm thử gradient trong `pytest`. |
| **Đối chứng `sklearn` (`B3.4`)** | Chênh lệch `AP` trên tập `val` giữa Logistic NumPy hội tụ và `sklearn.linear_model.LogisticRegression` **`<= 0.005`** (hoặc kèm giải trình toán học rõ nguyên nhân). | Bảng so sánh xuất trong `results/tables/` khi chạy `optim_linear.run()`. |
| **Thí nghiệm `eta` & chuẩn hóa** | Có bảng/hình so sánh `>= 4` giá trị `eta` và 2 trạng thái "có chuẩn hóa" vs "không chuẩn hóa", chỉ rõ tốc độ hội tụ/ngưỡng phân kỳ. | Kiểm tra biểu đồ và bảng số liệu tại `results/figures/` và `results/tables/`. |
| **Tái lập pipeline (`B10`)** | `python run_all.py --seed 2045` chạy qua không lỗi (`exit code 0`), thời gian toàn bộ đường ống `<= 60` phút; bảng truy vết kỹ thuật khớp 100% tên tệp đầu ra. | Chạy lại trong `.venv` sạch và đo thời gian thực thi. |

### Kết quả thực đo nghiệm thu Task 1 (nhánh `feat/task1-data-gd`)
- **Dữ liệu & SHA-256:** `284.807 × 31` (`492` gian lận), `SHA-256 = 990eca3c0935d0dcc0161daf301a71ffad18b16d63f4bd336e0518d638f9e587`.
- **Làm sạch & chia 60/20/20:** Loại `1.081` dòng trùng lặp hoàn toàn (còn `283.726` dòng, `473` gian lận); chia không rò rỉ theo `Time` (`Train = 170.235`, `Val = 56.745`, `Test = 56.746`), `0` trùng lặp bắc cầu; `4` hình EDA + `3` bảng B1 đã xuất.
- **Gradient Check (`B3.4`):** Sai số tương đối sai phân hữu hạn tối đa = `2.257e-09` (`<= 1e-6` → **PASS**).
- **Đối chứng `sklearn` (`B3.4`):** Chênh lệch `|ΔAP|` trên `val` = `0.000000` (cả `pos_weight=1.0` và `pos_weight=10.0`, `<= 0.005` → **PASS**).
- **Thực nghiệm `eta` × chuẩn hóa & 6 Optimizer:** Đủ 6 tốc độ học (`1e-3` đến `50.0`), đối chứng có vs không chuẩn hóa (`val_ap = 0.7705` vs `0.0010`), `L2 = 1e-2` đạt `val_ap = 0.7742`, cùng 3 biểu đồ `fig_4_1`–`fig_4_3` và 4 bảng `table_4_1`–`table_4_4`.
