# Phân công nhiệm vụ nhóm 19 (`HMNC_BCCD_N19_De1`)

**Đề tài:** Đề 1 — Phát hiện giao dịch gian lận thẻ tín dụng (ULB Credit Card Fraud Detection, OpenML `data_id=1597`)  
**Học phần:** Học máy nâng cao (`004295`)

Thư mục `tasks/` thay thế thư mục `docs/` cũ, tập trung toàn bộ vào phần **kỹ thuật lập trình, thực nghiệm, đánh giá định lượng, kiểm thử và tiêu chuẩn nghiệm thu dự án** (đã lược bỏ toàn bộ đầu việc viết chương báo cáo và làm slide).

---

## Hằng số và ràng buộc bắt buộc toàn dự án

| Thông số / Quy ước | Giá trị / Ràng buộc bắt buộc | Nguồn kiểm soát |
| :--- | :--- | :--- |
| Mã nhóm & Hạt giống ngẫu nhiên | `GROUP_ID = 19`, `SEED = 2026 + 19 = 2045` | `src/__init__.py` |
| Dữ liệu chuẩn Đề 1 (ULB) | 284.807 giao dịch, 31 cột (`Time`, `V1`–`V28`, `Amount`, `Class`), 492 gian lận (~0,1727%) | `data/download_data.py` |
| Chia dữ liệu & Chống rò rỉ | Chia 60% / 20% / 20% tăng dần theo `Time`; `0` dòng trùng lặp giữa 2 tập; scaler/feature chỉ `fit` trên `train`; tập `test` chỉ chạm **1 lần** | `src/data_prep.py` |
| Thuật toán cốt lõi | `GD/SGD/Mini-batch/Momentum`, `PLA/Pocket`, `MLP`, `PCA/LDA` tự cài bằng **NumPy thuần** (không `autograd`, không thay lõi bằng `sklearn`) | `src/*.py` |
| Kiểm tra gradient | Sai số tương đối giữa giải tích và sai phân hữu hạn trên `float64` `<= 1e-6` | `src/optim_linear.py`, `src/mlp.py` |
| Đối chứng thư viện & Tính tay | `AP` Logistic vs `sklearn` lệch `<= 0.005`; trị riêng `PCA` lệch `<= 1e-6`; đối chiếu tính tay 6 mẫu làm tròn 4 chữ số thập phân lệch `<= 1e-4` | `tests/test_core_algorithms.py`, `src/hand_calc.py` |
| Đường ống tái lập | `python run_all.py --seed 2045` chạy thành công toàn bộ trên `venv` sạch, tổng thời gian `<= 60` phút | `run_all.py` |

---

## Bảng phân công 4 Task

> Chú giải trong từng task: **`[Mới]`** = đầu việc bổ sung mới theo đề bài 004295; **`[Sửa]`** = đầu việc cũ được điều chỉnh lại phạm vi/thuật toán.

| Task | Tên Task | Thành viên phụ trách | Mã nguồn / Tệp nộp | Khối đề 004295 | Chi tiết & Nghiệm thu |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Task 1** | Dữ liệu và Gradient Descent | **Ngô Văn Thắng** (TV1 — Nhóm trưởng) | `data/download_data.py`, `src/data_prep.py`, `src/optim_linear.py`, `run_all.py`, `requirements.txt`, `README.md` | `B1`, `B3`, `B10` | [TASK_1_NgoVanThang.md](TASK_1_NgoVanThang.md) |
| **Task 2** | Perceptron và Đặc trưng | **Đặng Trần Hà** (TV2) | `src/perceptron.py`, `src/features.py` | `B4`, `B6` | [TASK_2_DangTranHa.md](TASK_2_DangTranHa.md) |
| **Task 3** | Mạng neural và Mất cân bằng | **Nguyễn Ngọc Bình** (TV3) | `src/mlp.py`, `notebooks/eda.ipynb`, phần `R3` | `B5`, `R3` | [TASK_3_NguyenNgocBinh.md](TASK_3_NguyenNgocBinh.md) |
| **Task 4** | Đánh giá và Kết luận định lượng | **Tạ Huy Hoàng** (TV4) | `src/evaluate.py`, `src/hand_calc.py`, `tests/test_core_algorithms.py` | `R1`, `R2`, `R4`, `B7`, `B9` | [TASK_4_TaHuyHoang.md](TASK_4_TaHuyHoang.md) |

---

## Thứ tự triển khai và phụ thuộc

1. **Giai đoạn 1 — Khóa dữ liệu đầu vào (`Task 1`):**  
   **Ngô Văn Thắng** hoàn thiện `data/download_data.py` và `src/data_prep.py` trước để khóa bộ chia `train`/`val`/`test` (60/20/20 theo `Time`, `SEED = 2045`) cùng đối tượng chuẩn hóa Z-score `fit` trên `train`.
2. **Giai đoạn 2 — Triển khai song song (`Task 2` & `Task 3` cùng phần tối ưu `Task 1`):**  
   - **Ngô Văn Thắng** tiếp tục hoàn thiện `src/optim_linear.py` (GD, SGD, Mini-batch, Momentum), `run_all.py` và `requirements.txt`.  
   - **Đặng Trần Hà (`Task 2`)** triển khai song song `src/perceptron.py` (`B4`) và `src/features.py` (`B6`).  
   - **Nguyễn Ngọc Bình (`Task 3`)** triển khai song song `src/mlp.py` (`B5`), `notebooks/eda.ipynb` và cụm thực nghiệm mất cân bằng + hiệu chỉnh xác suất (`R3`).
3. **Giai đoạn 3 — Đánh giá, đối chiếu tính tay và tổng kết (`Task 4`):**  
   **Tạ Huy Hoàng** xây dựng khung hàm đánh giá `R1`, `R2`, `R4` trong `src/evaluate.py` và bộ test trong `tests/test_core_algorithms.py` ngay từ đầu; sau khi Tasks 1–3 cho ra đầu ra mô hình và đặc trưng trên `val`, tiến hành chạy đối chiếu tính tay 6 mẫu (`src/hand_calc.py`), chạy đánh giá `test` đúng 1 lần kèm Bootstrap 95%, phân tích lỗi và trả lời định lượng `R1`–`R4`.

---

## Nghiệm thu tổng thể trước khi hoàn thành dự án

- [ ] Tất cả các hạng mục nghiệm thu riêng trong 4 tệp `TASK_1` đến `TASK_4` đều đạt **Đạt (PASS)**.
- [ ] `pytest -v tests/test_core_algorithms.py` đạt **100% PASSED** (không còn test nào bị `skip` hay `fail`).
- [ ] `python run_all.py --seed 2045` chạy thông suốt từ bước 1 đến bước cuối (`exit code 0`), sinh đầy đủ các tệp hình ảnh trong `results/figures/` và bảng kết quả trong `results/tables/`.
- [ ] Toàn bộ mã nguồn không vi phạm ràng buộc NumPy thuần ở phần lõi và không có hiện tượng rò rỉ dữ liệu từ `val`/`test`.
