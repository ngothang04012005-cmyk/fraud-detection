# Task 4: Đánh giá và Kết luận định lượng

- **Thành viên phụ trách:** **Tạ Huy Hoàng** (TV4)
- **Khối nội dung 004295:** `R1`, `R2`, `R4` (Yêu cầu riêng Đề 1), `B7` (Đối chiếu tính tay Phụ lục A), `B9` (Phân tích lỗi & Tổng kết định lượng), Kiểm thử hệ thống (`tests/`)
- **Phụ thuộc:** Viết trước các hàm đánh giá (`R1`, `R2`, `R4`), bộ kiểm thử (`tests/test_core_algorithms.py`) và khung tính tay (`src/hand_calc.py`) ngay từ Giai đoạn 1; sau khi Tasks 1–3 hoàn thành chạy tối ưu và chọn siêu tham số trên `val`, thực thi đối chiếu tính tay và chạy đánh giá cuối trên `test` **đúng 1 lần**.

---

## 1. Danh sách đầu việc kỹ thuật

- [x] **[Sửa]** **R1 — Hệ thống chỉ số cho dữ liệu cực lệch** trong `src/evaluate.py`: đặt **Average Precision (`AP` / PR-AUC)** làm chỉ số xếp hạng chính; vẽ biểu đồ đường cong **Precision–Recall** và **ROC** gộp toàn bộ mô hình; báo cáo kèm `ROC-AUC` cùng `Precision` và `Recall` tại 3 ngưỡng ngân sách cảnh báo hàng đầu: **0,1%**, **0,5%** và **1,0%** giao dịch có điểm dự báo cao nhất.
- [x] **[Sửa]** **R2 — Ngưỡng quyết định tối ưu theo hàm chi phí phụ thuộc `Amount`**: cài đặt chính xác công thức $\text{Chi phí}(\tau) = \sum \text{Amount}_{\text{FN}} + c \cdot N_{\text{alert}}$ với cả 3 mức chi phí xử lý cảnh báo **$c \in \{2, 5, 10\}$**; tìm ngưỡng tối ưu $\tau^*$ **chỉ trên tập `val`**, áp dụng cố định lên `test` và so sánh với ngưỡng mặc định $\tau = 0.5$ cùng ngưỡng tối đa hóa $F_1$ (`tau_maxF1`).
- [x] **[Mới]** **R4 — Phát hiện bất thường bằng PCA & Khảo sát thiếu nhãn**:
  - Khớp mô hình PCA **chỉ trên các giao dịch hợp lệ (`Class = 0`)** của tập `train`, dùng **sai số tái tạo (reconstruction error)** để chấm điểm bất thường và tính `AP`, `ROC-AUC`, `Chi phí R2`.
  - Thực hiện thực nghiệm **giảm dần lượng nhãn gian lận** trên `train` (ví dụ 100%, 50%, 20%, 10%, 5% số nhãn gian lận) để định lượng mức độ ảnh hưởng đến mô hình có giám sát (`Logistic`/`MLP`) so với PCA bán giám sát / không nhãn.
- [x] **[Mới]** **Tính tay đối chiếu mã nguồn (`B7` / Phụ lục A)** trong `src/hand_calc.py` và suy dẫn công thức ngắn gọn:
  - Dùng `SEED = 2045` chọn đúng **6 mẫu** từ tập `train` *(theo đúng khung hàm gốc `select_hand_calc_indices(y_train, seed=2045)` để không chạm `test` trước khi đánh giá cuối)* — 3 gian lận + 3 hợp lệ theo thứ tự xen kẽ `[+, -, +, -, +, -]` trên đúng **2 đặc trưng z-score có Fisher score cao nhất trên `train`**.
  - Cài đặt và in đầy đủ các bước trung gian khớp phép tính tay + suy dẫn công thức cho: (1) 1 bước **Batch GD** (`eta = 0.1`, khởi tạo `w=(0,0), b=0`), (2) 1 vòng lặp **PLA** duyệt 6 mẫu, (3) 1 bước lan truyền thuận + ngược **MLP 2–2–1** (hàm kích hoạt `sigmoid`), (4) chiếu **PCA 2 → 1** từ ma trận hiệp phương sai của 6 mẫu.
- [x] **[Mới]** **Bảng kết quả tổng hợp cuối trên tập `test` kèm Bootstrap 95%**: chạy đánh giá tập `test` **duy nhất 1 lần** cho tất cả mô hình (bao gồm **mô hình cơ sở** Dummy/ngẫu nhiên, Logistic NumPy, PLA/Pocket, MLP NumPy, PCA bất thường) kèm khoảng tin cậy **Bootstrap 95%** (phân tầng hoặc tái lấy mẫu có hoàn lại `N >= 1000` lần trên `test` với `SEED = 2045`).
- [x] **[Mới]** **Phân tích lỗi định lượng & Trả lời 4 câu hỏi nghiên cứu (`B9`)**: trích xuất top giao dịch **False Negative** gây thiệt hại `Amount` cao nhất và **False Positive** điển hình theo dải `Amount` / `Time`; xuất bảng tóm tắt định lượng trả lời trực diện 4 câu hỏi `R1`–`R4`, nêu rõ hạn chế kỹ thuật (như thiếu ID thẻ/chuỗi lịch sử khách hàng trong ULB) và khuyến nghị ngưỡng vận hành theo từng mức `c`.
- [x] **[Mới]** Hoàn thiện toàn bộ bộ kiểm thử `tests/test_core_algorithms.py`, mở khóa và bảo đảm **tất cả các test** (SEED, chọn 6 mẫu tính tay, chống rò rỉ, sai phân hữu hạn `<= 1e-6` cho cả `optim_linear.py` và `mlp.py`) đều `PASSED`.

> **Ghi chú đồng bộ:** Đã gộp đầy đủ bộ kiểm thử (giữ nguyên toàn bộ test Task 1 + mở khóa test gradient MLP + test B7/R1/R2/R4/Bootstrap = **14/14 PASS**), sửa câu diễn đạt dòng `R3` trong `results/tables/table_6_7_r1_r4_summary.csv`, và chạy lại đồng bộ trên đúng bộ chia chuẩn `283.726` dòng (`30` đặc trưng: `Time`, `V1`–`V28`, `Amount`).

---

## 2. Sản phẩm đầu ra (Deliverables)

- `src/evaluate.py`: Toàn bộ bộ hàm đánh giá `R1`, `R2`, `R4`, Bootstrap 95%, phân tích lỗi FN/FP và xuất bảng tổng kết `test` + trả lời định lượng `R1`–`R4`.
- `src/hand_calc.py`: Chọn 6 mẫu chuẩn theo `SEED = 2045`, thực thi và xuất log chi tiết từng bước tính đối chiếu 4 thuật toán (`GD`, `PLA`, `MLP 2-2-1`, `PCA 2->1`).
- `tests/test_core_algorithms.py`: Bộ kiểm thử tự động đầy đủ cho hằng số, không rò rỉ dữ liệu, chọn 6 mẫu và kiểm tra gradient `<= 1e-6`.
- Các bảng tổng hợp & biểu đồ `R1`, `R2`, `R4`, `B7`, `B9` trong `results/figures/` và `results/tables/`.

---

## 3. Kết quả nghiệm thu

| Hạng mục kiểm tra | Tiêu chí bắt buộc để đạt (PASS) | Cách kiểm chứng |
| :--- | :--- | :--- |
| **Chỉ số R1 & Biểu đồ PR/ROC** | `AP` là chỉ số xếp hạng chính; có biểu đồ PR & ROC cho mọi mô hình; xuất đủ `Precision` và `Recall` tại top `0,1%`, `0,5%`, `1,0%` cảnh báo; có đối chứng mô hình cơ sở (random baseline `AP ~ 0.0017`). | Kiểm tra `results/figures/` và bảng chỉ số `R1` trong `results/tables/`. |
| **Tối ưu chi phí R2** | Cài đúng công thức `sum(Amount_FN) + c * N_alert` với đủ `c in {2, 5, 10}`; chọn `tau*` chỉ trên `val`; chứng minh bằng số liệu `test` rằng `tau*` giảm tổng chi phí so với `tau = 0.5` và `tau_maxF1`. | Bảng so sánh chi phí R2 tại 3 ngưỡng trên `val` và `test`. |
| **PCA bất thường & Giảm nhãn R4** | PCA huấn luyện chỉ trên `train[Class == 0]`; xuất được `AP`, `ROC-AUC` của sai số tái tạo; có đồ thị/bảng `AP` theo tỉ lệ nhãn gian lận (`100%` giảm xuống `<= 5%`), rút ra ngưỡng suy giảm định lượng. | Biểu đồ và bảng số liệu `R4` trong `results/figures/` và `results/tables/`. |
| **Đối chiếu tính tay (`B7`)** | Chọn đúng 6 mẫu xen kẽ (3 gian lận + 3 hợp lệ) theo `SEED = 2045` trên top-2 Fisher z-score; toàn bộ bước trung gian `GD`, `PLA`, `MLP 2-2-1`, `PCA 2->1` khớp kết quả tính tay (làm tròn 4 chữ số thập phân) với sai số **`<= 1e-4`**. | Chạy `src/hand_calc.py` và đối chiếu bảng số liệu xuất ra ở `results/tables/`. |
| **Tập `test` cuối & Bootstrap 95%** | Tập `test` chỉ được đánh giá **đúng 1 lần** sau khi chốt mô hình; bảng tổng hợp có đủ mô hình cơ sở + khoảng tin cậy Bootstrap 95% (`N >= 1000`, `SEED = 2045`). | Kiểm tra đường đi dữ liệu trong `src/evaluate.py` và bảng tổng kết `test`. |
| **Phân tích lỗi & Trả lời R1–R4 (`B9`)** | Xuất bảng phân tích top lỗi `FN`/`FP` theo `Amount` và `Time`; bảng tổng kết trả lời 4 câu hỏi nghiên cứu `R1`–`R4` dựa hoàn toàn trên số liệu thực chạy, nêu rõ hạn chế và khuyến nghị vận hành. | Kiểm tra tệp bảng lỗi & tổng kết định lượng trong `results/tables/`. |
| **Bộ kiểm thử `pytest`** | Chạy `pytest -v tests/test_core_algorithms.py` đạt **100% PASSED** (0 lỗi, 0 skip). | Thực thi trực tiếp `pytest -v tests/test_core_algorithms.py`. |
