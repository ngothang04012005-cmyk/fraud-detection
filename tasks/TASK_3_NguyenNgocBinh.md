# Task 3: Mạng Neural và Mất cân bằng

- **Thành viên phụ trách:** **Nguyễn Ngọc Bình** (TV3)
- **Khối nội dung 004295:** `B5` (Mạng Neural nhiều lớp & Lan truyền ngược), `R3` (Xử lý mất cân bằng & Hiệu chỉnh xác suất hậu nghiệm)
- **Phụ thuộc:** Dùng tập `train`/`val`/`test` từ `src/data_prep.py` (Task 1) và có thể kết hợp đặc trưng từ `src/features.py` (Task 2); chạy song song với Task 2; bàn giao mô hình MLP tốt nhất cùng bộ xác suất trước/sau hiệu chỉnh (`R3`) cho Task 4 tổng hợp `evaluate.py`.

---

## 1. Danh sách đầu việc kỹ thuật

- [ ] **[Mới]** Tự cài đặt **MLP** hoàn toàn bằng NumPy thuần trong `src/mlp.py` (KHÔNG dùng `autograd` hay PyTorch/TensorFlow/Keras): lan truyền thuận dạng lô ma trận (`forward`), lan truyền ngược theo `delta^(l)` đúng công thức `BP1`–`BP4` (`backward`), lấy mẫu **mini-batch phân tầng** (stratified mini-batch) bảo đảm mỗi lô đều chứa cả 2 lớp (`Class = 0` và `Class = 1`), tầng ra `sigmoid` + `BCE` có trọng số lớp.
- [ ] **[Mới]** Cài đặt **kiểm tra gradient bằng sai phân hữu hạn** (central finite differences trên `float64`) cho toàn bộ ma trận trọng số `W^(l)` và vector `b^(l)` trên ít nhất **2 kiến trúc khác nhau**, trong đó có ít nhất **1 kiến trúc `>= 2` tầng ẩn**.
- [ ] **[Mới]** Thực nghiệm tối thiểu **3 cấu hình kiến trúc** (thay đổi chiều sâu & độ rộng), so sánh khởi tạo **hằng số / bằng 0** (phá vỡ đối xứng) vs **Xavier / He**, hỗ trợ ít nhất **2 hàm kích hoạt ẩn** (`ReLU`, `tanh`, `sigmoid`), áp dụng chính quy hóa `L2` và dừng sớm (**early stopping**) theo `AP` trên tập `val`.
- [ ] **[Mới]** Đối chứng MLP tự cài đặt với `sklearn.neural_network.MLPClassifier` trên cùng kiến trúc, hàm kích hoạt và các siêu tham số tương đương (so sánh quỹ đạo/mức hội tụ và `AP` / `ROC-AUC` trên `val`).
- [ ] **[Sửa]** Triển khai đầy đủ yêu cầu **R3** (mọi kỹ thuật tái lấy mẫu **chỉ áp dụng trên tập `train`**, tuyệt đối giữ nguyên `val` và `test` phản ánh tỉ lệ mất cân bằng thực tế): so sánh có hệ thống 3 chiến lược:
  1. **Trọng số lớp** trong hàm mất mát BCE (`class_weight` / `pos_weight`);
  2. **Undersampling** lớp đa số theo tỉ lệ giữ `beta`;
  3. **Oversampling / SMOTE** (sinh mẫu tổng hợp chỉ từ `train`).
- [ ] **[Mới]** Triển khai **hiệu chỉnh xác suất hậu nghiệm** (trọng tâm công thức **Dal Pozzolo** $p = \frac{\beta p_s}{\beta p_s - p_s + 1}$ cho mô hình huấn luyện trên dữ liệu undersampling, có thể đối chứng thêm Platt Scaling / Isotonic Regression khớp trên `val`); vẽ **Reliability Diagram** (biểu đồ độ tin cậy) và tính **điểm Brier (Brier score)** trước vs sau hiệu chỉnh.
- [ ] **[Mới]** Bổ sung thử nghiệm phân tích phân phối điểm xác suất thô/hiệu chỉnh và quá trình huấn luyện vào `notebooks/eda.ipynb`.

---

## 2. Sản phẩm đầu ra (Deliverables)

- `src/mlp.py`: Toàn bộ lõi MLP NumPy (`forward`, `backward` BP1–BP4, stratified mini-batch, check gradient `<= 1e-6`, thí nghiệm kiến trúc/khởi tạo/activation/L2/early stopping, đối chứng `MLPClassifier`), cùng thực nghiệm `R3` (class weight vs undersampling vs SMOTE + hiệu chỉnh Dal Pozzolo + Reliability Diagram + Brier).
- `notebooks/eda.ipynb`: Phần phân tích bổ sung phân phối xác suất & cân bằng lớp trên `train`/`val`.
- Hình ảnh & bảng kết quả `B5` và `R3` lưu tại `results/figures/` và `results/tables/`, cùng dự đoán xác suất bàn giao cho `src/evaluate.py` (Task 4).

---

## 3. Kết quả nghiệm thu

| Hạng mục kiểm tra | Tiêu chí bắt buộc để đạt (PASS) | Cách kiểm chứng |
| :--- | :--- | :--- |
| **Lõi MLP thuần NumPy (`B5`)** | Không dùng `autograd` hay thư viện Deep Learning; truyền ngược đúng `BP1`–`BP4`; mini-batch phân tầng luôn chứa đủ 2 lớp trên mọi batch. | Rà soát `src/mlp.py` và kiểm chứng logic chia lô trong bộ chạy. |
| **Kiểm tra gradient `>= 2` kiến trúc (`B5.2`)** | Sai số tương đối giữa gradient `BP1`–`BP4` và sai phân hữu hạn trên `float64` đạt **`<= 1e-6`** cho toàn bộ trọng số ở ít nhất 2 kiến trúc (gồm 1 kiến trúc `>= 2` tầng ẩn). | Chạy kiểm tra gradient trong `src/mlp.py` và `pytest -v tests/test_core_algorithms.py`. |
| **Khảo sát kiến trúc, khởi tạo & chính quy (`B5.3`)** | Có bảng/hình so sánh `>= 3` cấu hình độ rộng/sâu, đối chiếu khởi tạo `0/hằng số` (chứng minh tắc nghẽn đối xứng) vs `Xavier`/`He`, `>= 2` hàm kích hoạt, có `L2` và `early stopping` theo `val`. | Bảng và biểu đồ đường cong loss/`AP` lưu tại `results/figures/` và `results/tables/`. |
| **Đối chứng `MLPClassifier` (`B5.4`)** | Có bảng so sánh `AP` và `ROC-AUC` trên `val` giữa MLP tự cài và `sklearn.neural_network.MLPClassifier` cùng cấu hình, kèm phân tích nguyên nhân chênh lệch (nếu có). | Bảng đối chứng xuất trong `results/tables/`. |
| **So sánh 3 chiến lược mất cân bằng (`R3`)** | Đủ 3 phương án (Trọng số lớp, Undersampling tỉ lệ `beta`, Oversampling/SMOTE) chỉ biến đổi trên `train`; giữ nguyên phân phối gốc của `val` & `test`; bảng đối chiếu `AP`, `ROC-AUC`, `Chi phí R2`, `Brier`. | Kiểm tra shape/tỉ lệ nhãn `val`/`test` trước đánh giá và bảng tổng hợp `R3`. |
| **Hiệu chỉnh xác suất & Brier (`R3`)** | Cài đúng công thức Dal Pozzolo [4] cho xác suất từ mô hình undersampling; có biểu đồ **Reliability Diagram** trước vs sau hiệu chỉnh; **điểm Brier sau hiệu chỉnh giảm rõ rệt** so với xác suất chưa hiệu chỉnh và bám sát đường chéo độ tin cậy. | Kiểm tra biểu đồ Reliability Diagram (`results/figures/`) và giá trị Brier trong `results/tables/`. |
| **Notebook bổ trợ** | `notebooks/eda.ipynb` có phần phân tích phân phối xác suất trước/sau hiệu chỉnh `R3`, chạy sạch không lỗi cú pháp/JSON. | Kiểm tra đọc/thực thi `notebooks/eda.ipynb`. |
