# Task 2 — Đặng Trần Hà (TV2: Tối ưu tuyến tính `B3` & Perceptron `B4`)

- **Hồ sơ:** `HMNC_BCCD_N19_De1` (`G = 19`, `SEED = 2045`)
- **Module phụ trách:** [`src/optim_linear.py`](../src/optim_linear.py), [`src/perceptron.py`](../src/perceptron.py)

## Đầu việc chi tiết

### 1. B3 — Tự cài đặt GD, SGD, Mini-batch, Momentum cho Hồi quy Logistic (`src/optim_linear.py`)
- [ ] **Tự cài đặt bằng NumPy thuần** (không autograd, không gọi thư viện phần lõi): hàm mất mát BCE có trọng số lớp + chính quy hóa L2 và gradient.
- [ ] Cài đặt đủ 4 biến thể: **Batch GD**, **SGD**, **Mini-batch GD**, **Momentum** *(khuyến khích cài thêm `Nesterov` hoặc `Adam` để lấy `+0,25đ` thưởng Mục 6.5)*.
- [ ] Thí nghiệm trên cùng điểm khởi tạo và cùng tốc độ học $\eta$: so sánh số lần cập nhật giữa GD thường và Momentum; thử $\ge 4$ giá trị $\eta$ theo thang log ($10^{-3}, 10^{-2}, 10^{-1}, 1$) và phân tích ảnh hưởng chuẩn hóa z-score đến tốc độ hội tụ (liên hệ độ cong / số điều kiện) (B3.2, B3.3).
- [ ] Kiểm tra gradient bằng sai phân hữu hạn trên mẫu con (sai số tương đối $\le 10^{-6}$ với `float64`) và đối chứng với `sklearn.linear_model.LogisticRegression` cùng hệ số L2 (chênh AP trên `val` $\le 0,005$) (B3.4).

### 2. B4 — Tự cài đặt PLA, Pocket & Kiểm tra khả tách tuyến tính (`src/perceptron.py`)
- [ ] **Tự cài đặt bằng NumPy thuần** thuật toán **PLA** và **Pocket** đúng quy ước bắt buộc: nhãn $\pm 1$ (`+1` = gian lận, `-1` = hợp lệ), $\tilde{x} = (x, 1)$, $\tilde{w}^{(0)} = 0$, mẫu sai khi $y \cdot g \le 0$ (B4.1).
- [ ] Kiểm tra khả tách tuyến tính của tập `train` bằng quy hoạch tuyến tính khả thi (`scipy.optimize.linprog`) hoặc chứng minh không hội tụ sau epoch đủ lớn (B4.2).
- [ ] Thí nghiệm số lỗi theo epoch của PLA & Pocket với $\ge 5$ hạt giống (`SEED = 2045 + ...`), kiểm chứng ảnh hưởng chuẩn hóa, thứ tự duyệt và tính bất biến theo $\eta$ khi $\tilde{w}_0 = 0$; phân tích vì sao PLA bị lớp đa số chi phối (B4.3).
- [ ] So sánh với Hồi quy Logistic (B3) và MLP (B5) trên cùng tập `val`, vẽ vùng quyết định 2D (trên 2 đặc trưng hoặc 2 PC đầu) (B4.4).
