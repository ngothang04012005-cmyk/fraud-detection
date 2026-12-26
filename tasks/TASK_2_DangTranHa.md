# Task 2: Perceptron và Đặc trưng

- **Thành viên phụ trách:** **Đặng Trần Hà** (TV2)
- **Khối nội dung 004295:** `B4` (Perceptron & Khả tách tuyến tính), `B6` (Phân tích đặc trưng, PCA & LDA)
- **Phụ thuộc:** Dùng tập `train`/`val`/`test` đã chia 60/20/20 và chuẩn hóa từ `src/data_prep.py` (Task 1); triển khai song song với Task 3; cung cấp bộ đặc trưng đã chọn lọc/giảm chiều và đầu ra mô hình PLA/Pocket cho Task 4 (`evaluate.py`).

---

## 1. Danh sách đầu việc kỹ thuật

- [x] **[Mới]** Tự cài đặt **PLA** (Perceptron Learning Algorithm) và **Pocket Algorithm** bằng NumPy thuần trong `src/perceptron.py` (cập nhật theo từng mẫu vi phạm, lưu lại trọng số có số lỗi nhỏ nhất hoặc tổn thất có trọng số tốt nhất trong Pocket).
- [x] **[Mới]** Theo dõi và vẽ biểu đồ **số lỗi phân loại theo epoch** trên ít nhất **5 hạt giống ngẫu nhiên** (bắt nguồn xác định từ `SEED = 2045`); thực nghiệm thay đổi tốc độ học `eta` để chứng minh tính **bất biến của PLA theo `eta`** khi khởi tạo trọng số `0`.
- [x] **[Mới]** Kiểm tra tính **khả tách tuyến tính** của dữ liệu bằng quy hoạch tuyến tính (`scipy.optimize.linprog` hoặc bài toán khả thi trực tiếp trên không gian chuẩn hóa và 2D).
- [x] **[Mới]** So sánh định lượng **PLA/Pocket** với **Hồi quy Logistic** (Task 1) và **MLP** (Task 3) trên tập `val`; vẽ biểu đồ **vùng quyết định 2D** (decision boundary) trên cặp đặc trưng mạnh nhất hoặc không gian chiếu 2D của các mô hình.
- [x] **[Mới]** Phân tích đặc trưng gốc trong `src/features.py`: tính **chỉ số Fisher (Fisher score)** trên `train` cho 30 đặc trưng gốc (cần nhất quán top-2 Fisher `z-score` với `src/hand_calc.py`), ma trận tương quan với `Class`, và **kiểm chứng tính trực giao của `V1`–`V28`** (kiểm tra kỳ vọng và độ lệch ma trận tương quan trên `train` so với ma trận đơn vị).
- [x] **[Mới]** Tạo ít nhất **5 đặc trưng mới** hợp lệ (chỉ khớp tham số/phân vị trên `train`, không rò rỉ `val`/`test`), ví dụ: `log1p(Amount)`, giờ trong ngày / biến đổi chu kỳ `sin`/`cos` từ `Time`, chuẩn L2 các đặc trưng `V` có Fisher cao nhất, tỉ số `Amount` trên `median`/`IQR` của `train`, tương tác các biến nổi bật.
- [x] **[Mới]** Tự cài đặt `NumpyPCA` và `NumpyLDA` hoàn toàn bằng NumPy thuần trong `src/features.py`: PCA căn tâm theo `mean_train` và phân rã hiệp phương sai `(n-1)` / SVD; LDA tính ma trận phân tán nội lớp `S_W`, liên lớp `S_B` với chính quy hóa nhẹ tránh suy biến; đối chứng trị riêng PCA với `sklearn.decomposition.PCA`.
- [x] **[Mới]** Chọn lọc đặc trưng (ví dụ top-k theo Fisher score) và chạy thực nghiệm **so sánh các bộ đặc trưng** (tập gốc, gốc + đặc trưng mới, tập con chọn lọc, tập giảm chiều PCA/LDA) kèm biểu đồ phương sai tích lũy PCA.

---

## 2. Sản phẩm đầu ra (Deliverables)

- `src/perceptron.py`: Bộ cài đặt `PLA`, `Pocket`, kiểm tra khả tách tuyến tính (`linprog`), thí nghiệm 5 seed + bất biến `eta`, vẽ vùng quyết định và so sánh với Logistic/MLP.
- `src/features.py`: Tính Fisher score, kiểm chứng trực giao `V1`–`V28`, sinh `>= 5` đặc trưng mới không rò rỉ, lớp `NumpyPCA` & `NumpyLDA`, đối chứng PCA thư viện và so sánh hiệu năng giữa các bộ đặc trưng.
- Các bảng và biểu đồ đầu ra `B4` & `B6` lưu tại `results/figures/` và `results/tables/`.

---

## 3. Kết quả nghiệm thu

| Hạng mục kiểm tra | Tiêu chí bắt buộc để đạt (PASS) | Cách kiểm chứng |
| :--- | :--- | :--- |
| **Cài đặt PLA & Pocket (`B4`)** | Tự cài thuần NumPy; Pocket lưu được bộ trọng số có lỗi thấp nhất sau mỗi epoch; hỗ trợ tái lập theo seed truyền vào. | Rà soát mã nguồn `src/perceptron.py` và log chạy `perceptron.run()`. |
| **Số lỗi theo epoch & bất biến `eta`** | Đường cong số lỗi theo epoch với **`>= 5` hạt giống** và thực nghiệm `>= 3` giá trị `eta` chứng minh nghiệm hướng / quỹ đạo PLA bất biến khi khởi tạo `w = 0, b = 0`. | Hình vẽ và bảng thống kê lưu trong `results/figures/` và `results/tables/`. |
| **Kiểm tra khả tách tuyến tính** | Xuất kết luận định lượng từ `scipy.optimize.linprog` (trạng thái khả thi/vô nghiệm và độ lệch biên) trên không gian đặc trưng thực tế. | Bảng/log kết quả kiểm tra khả tách do `src/perceptron.py` xuất ra. |
| **Vùng quyết định & So sánh mô hình** | Có biểu đồ vùng quyết định 2D trực quan (PLA/Pocket vs Logistic vs MLP) và bảng so sánh định lượng trên `val`. | Kiểm tra tệp ảnh và bảng tại `results/figures/` và `results/tables/`. |
| **Phân tích Fisher & V1–V28 (`B6`)** | Xuất bảng xếp hạng Fisher score 30 đặc trưng gốc; cung cấp đúng cặp **top-2 Fisher** khớp tiêu chuẩn `hand_calc.py`; báo cáo độ lệch tối đa ngoài đường chéo của ma trận tương quan `V1`–`V28`. | Kết quả xuất của `src/features.py` và khớp với bước `hand_calc`. |
| **Đặc trưng mới (`>= 5` chiều)** | Tạo tối thiểu 5 đặc trưng mới; mọi tham số thống kê (`median`, `IQR`, `mean`, `std`) chỉ tính trên `train`, kiểm tra không `NaN`/`Inf` trên `val`/`test`. | Kiểm tra assert hình dạng/hợp lệ sau biến đổi tập `val` và `test`. |
| **NumpyPCA & NumpyLDA (`B6.3–6.4`)** | Tự cài bằng NumPy thuần; sai số trị riêng giữa `NumpyPCA` và `sklearn.decomposition.PCA` **`<= 1e-6`**; có đường cong phương sai tích lũy & phân tích số chiều LDA (`<= C - 1 = 1` thành phần). | Kết quả kiểm định trị riêng khi chạy `features.run()` hoặc unit test. |
| **So sánh bộ đặc trưng (`B6.5`)** | Bảng so sánh hiệu năng (`AP`, `ROC-AUC`, chỉ tiêu R2 trên `val`) giữa tối thiểu 4 bộ đặc trưng (gốc, gốc + mới, chọn lọc Fisher, PCA/LDA), xác định bộ tối ưu bàn giao cho Task 4. | Bảng tổng hợp trong `results/tables/`. |
