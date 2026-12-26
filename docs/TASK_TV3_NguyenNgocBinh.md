# Task 3 — Nguyễn Ngọc Bình (TV3: EDA & Mạng Neural Nhiều Lớp `B5`)

- **Hồ sơ:** `HMNC_BCCD_N19_De1` (`G = 19`, `SEED = 2045`)
- **Module phụ trách:** [`src/mlp.py`](../src/mlp.py), [`notebooks/eda.ipynb`](../notebooks/eda.ipynb)

## Đầu việc chi tiết

### 1. EDA khám phá dữ liệu (`notebooks/eda.ipynb`, phối hợp TV1 cho B1.3)
- [ ] Khám phá thống kê mô tả, phân bố lớp `Class` (`0,172%` gian lận), phân bố `Time` và `Amount` (thang log), trùng lặp dữ liệu; xuất ít nhất **4 hình EDA** có nhận xét định lượng vào `results/figures/` (B1.3).

### 2. B5 — Mạng Neural Nhiều Lớp & Lan truyền ngược tự cài đặt (`src/mlp.py`)
- [ ] **Tự cài đặt bằng NumPy thuần** (không dùng autograd/PyTorch cho phần lõi): lan truyền thuận dạng lô (ma trận), lan truyền ngược sai số theo $\delta^{(l)}$ (`BP1–BP4`), mini-batch **phân tầng** để mỗi lô luôn có đủ cả 2 lớp; tầng ra `sigmoid` + hàm mất mát BCE có trọng số lớp; hỗ trợ ít nhất 2 hàm kích hoạt ẩn (`sigmoid`, `tanh`, `ReLU`) (B5.1).
- [ ] Kiểm tra gradient bằng sai phân hữu hạn cho **toàn bộ tham số** trên $\ge 2$ kiến trúc (trong đó có ít nhất 1 kiến trúc $\ge 2$ tầng ẩn), lập bảng sai số tương đối theo từng ma trận trọng số đảm bảo $\le 10^{-6}$ (`float64`) (B5.2).
- [ ] Thực nghiệm kiến trúc và khởi tạo: thử $\ge 3$ cấu hình độ rộng/sâu; so sánh khởi tạo bằng `0` / hằng số với `Xavier`/`He` và $\ge 2$ hàm kích hoạt ẩn; giải thích hiện tượng đối xứng, bão hòa và gradient biến mất (B5.3).
- [ ] Thực nghiệm tối ưu và chính quy hóa: so sánh tối thiểu SGD mini-batch và momentum tự cài đặt; thử L2 và dừng sớm (early stopping, khuyến khích dropout); vẽ đường cong học `train – val` và chẩn đoán quá khớp/thiếu khớp (chọn siêu tham số chỉ trên `val`) (B5.4).
- [ ] Đối chứng kết quả cùng kiến trúc & siêu tham số với `sklearn.neural_network.MLPClassifier` (hoặc `PyTorch`) và giải thích nguyên nhân chênh lệch (B5.5).
