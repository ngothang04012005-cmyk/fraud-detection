# Task 4 — Tạ Huy Hoàng (TV4: Tính tay `B7`, Yêu cầu riêng `B8 R1–R4`, Tổng hợp `B9`)

- **Hồ sơ:** `HMNC_BCCD_N19_De1` (`G = 19`, `SEED = 2045`)
- **Module phụ trách:** [`src/hand_calc.py`](../src/hand_calc.py), [`src/evaluate.py`](../src/evaluate.py), [`tests/test_core_algorithms.py`](../tests/test_core_algorithms.py)

## Đầu việc chi tiết

### 1. B7 — Tính tay đối chiếu với mã cho Phụ lục A (`src/hand_calc.py`)
- [ ] Chạy `select_hand_calc_indices(y_train, seed=2045)` để cố định **6 mẫu riêng của nhóm N19** (3 mẫu gian lận `+1`, 3 mẫu hợp lệ `-1` xen kẽ, dùng 2 đặc trưng có tiêu chí Fisher lớn nhất chuẩn hóa z-score trên `train`); làm tròn 4 chữ số thập phân, sai khác với mã $\le 10^{-4}$.
- [ ] **B7.1:** Trình bày tính tay từng bước + viết mã đối chiếu: (a) 1 bước GD theo lô hồi quy logistic không chính quy hóa ($\tilde{w}^{(0)}=0, \eta=0,1$); (b) 1 epoch PLA ($\tilde{w}^{(0)}=0$) ghi rõ $g, y\cdot g$, cập nhật hay không.
- [ ] **B7.2:** 1 bước lan truyền thuận/ngược cho mạng `2–2–1` (sigmoid ở tầng ẩn & ra, BCE, $\eta=0,5$, đúng ma trận khởi tạo đề bài) trên mẫu thứ nhất + kiểm chứng $\ge 1$ đạo hàm bằng sai phân hữu hạn.
- [ ] **B7.3:** PCA (trị riêng, véc tơ riêng đơn vị chuẩn dấu, tọa độ chiếu mẫu 1) và LDA 2 lớp trên cùng 6 mẫu.

### 2. B8 — Bốn yêu cầu riêng R1–R4 của Đề 1 (`src/evaluate.py`)
- [ ] **R1:** Vẽ đường cong `Precision–Recall` và `ROC` của mọi mô hình trên cùng 1 hình; báo cáo `AP`, `ROC-AUC`, `Precision/Recall` khi cảnh báo `0,1%`, `0,5%`, `1%` giao dịch điểm cao nhất; giải thích vì sao `ROC-AUC` cao khi `AP` thấp.
- [ ] **R2:** Tính ngưỡng theo chi phí phụ thuộc số tiền: $\text{Chi phí}(\tau) = \sum \text{Amount}_{\text{FN}} + c \times N_{\text{cảnh báo}}$ với $c \in \{2, 5, 10\}$; chọn $\tau^*$ trên `val`, báo cáo trên `test`; so sánh $\tau = 0,5$ và ngưỡng max-F1.
- [ ] **R3:** So sánh $\ge 3$ cách xử lý mất cân bằng (trọng số lớp BCE, undersampling tỉ lệ $\beta$, SMOTE/oversampling chỉ trên `train`); với undersampling phải hiệu chỉnh xác suất theo Dal Pozzolo [4] $p = \beta p_s / (\beta p_s - p_s + 1)$, vẽ reliability diagram và tính điểm Brier trước/sau hiệu chỉnh.
- [ ] **R4:** Phát hiện bất thường bằng PCA (học chỉ trên giao dịch hợp lệ của `train`, tính $T^2$ Hotelling & SPE $Q$ trên `test`, so sánh `AP` và `Recall@1%` với mô hình có giám sát); vẽ đường `AP` của MLP theo tỉ lệ nhãn gian lận (`10%`, `25%`, `50%`, `100%`, lặp $\ge 5$ hạt giống).

### 3. B9 — Đánh giá tổng hợp, Bootstrap & Phân tích lỗi (`src/evaluate.py`)
- [ ] Lập bảng tổng hợp mọi mô hình trên tập `test` (**chỉ dùng 1 lần ở cuối**) kèm mô hình cơ sở (đoán lớp đông nhất / chọn ngẫu nhiên, và mô hình tuyến tính trên biến gốc) + khoảng tin cậy **95% bootstrap ($\ge 1.000$ lần)** *(khuyến khích kiểm định ghép cặp McNemar/bootstrap `+0,25đ` Mục 6.5)*.
- [ ] Phân tích ít nhất **10 mẫu dự đoán sai** theo nhóm nguyên nhân, hạn chế nghiên cứu, khuyến nghị triển khai/giám sát trôi dữ liệu và trả lời đủ **4 câu hỏi nghiên cứu** của Đề 1 trong phần Kết luận.
