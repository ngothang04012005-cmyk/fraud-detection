# HMNC_BCCD_N19_De1 — Phát hiện giao dịch gian lận thẻ tín dụng

Đồ án Báo cáo Chuyên đề học phần **Học máy nâng cao** (`004295`, Trường Đại học Điện lực).  
- **Mã nhóm:** `G = 19` (`N19`)  
- **Hạt giống bắt buộc:** `SEED = 2026 + G = 2045`  
- **Đề tài:** Đề 1 — Phát hiện giao dịch gian lận thẻ tín dụng *(fintech)*

## Thành viên nhóm (4 thành viên)

| STT | Họ và tên | Vai trò & Khối phụ trách chính | Module mã nguồn |
| :---: | :--- | :--- | :--- |
| 1 | **Ngô Văn Thắng** | Nhóm trưởng — Dữ liệu & Gradient Descent (`B1`, `B3`, `B10`) | `data/download_data.py`, `src/data_prep.py`, `src/optim_linear.py`, `run_all.py`, `requirements.txt` |
| 2 | **Đặng Trần Hà** | Perceptron/Pocket & Đặc trưng, PCA/LDA (`B4`, `B6`) | `src/perceptron.py`, `src/features.py` |
| 3 | **Nguyễn Ngọc Bình** | Mạng neural nhiều lớp & Mất cân bằng (`B5`, `R3`) | `src/mlp.py`, `notebooks/eda.ipynb` |
| 4 | **Tạ Huy Hoàng** | Đánh giá `R1`, `R2`, `R4`, Tính tay & Phân tích lỗi (`B7`, `B9`) | `src/evaluate.py`, `src/hand_calc.py`, `tests/test_core_algorithms.py` |

## 1. Phiên bản Python và cài đặt thư viện

- **Phiên bản Python khuyến nghị:** Python 3.10 trở lên (môi trường kiểm thử trên máy: Python `3.14.10`).
- **Cài đặt môi trường và thư viện:**

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Nguồn dữ liệu và cách đặt tệp vào `data/`

- **Tên bộ dữ liệu:** Credit Card Fraud Detection — Machine Learning Group, Đại học Tự do Bruxelles (ULB) & Worldline (bài báo gốc: Dal Pozzolo et al., 2015 `[4]`).
- **Quy mô:** `284.807` giao dịch (`492` giao dịch gian lận = `0,172%`; 31 cột: `Time`, `V1`–`V28`, `Amount`, `Class`).
- **Giấy phép:** Database Contents License (DbCL) v1.0.
- **Đường dẫn gốc:**
  - OpenML (không cần đăng nhập): https://www.openml.org/d/1597 (`fetch_openml(data_id=1597)`)
  - Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Thông tin tệp dữ liệu đã dùng** *(chạy `python data/download_data.py` để tự động tải và in chính xác thông số)*:
  - **Ngày tải:** `[TODO: Tự điền từ output của download_data.py]`
  - **Đường dẫn cục bộ:** `data/creditcard.csv` *(thư mục `data/` để trống khi nộp)*
  - **Kích thước tệp (bytes):** `[TODO: Tự điền từ output của download_data.py]`
  - **Mã băm SHA-256:** `[TODO: Tự điền từ output của download_data.py]`

```bash
python data/download_data.py
```

## 3. Cấu trúc thư mục mã nguồn (theo Phụ lục 2)

```text
HMNC_BCCD_N19_De1/
├── README.md                     # Môi trường, cách tải dữ liệu, lệnh chạy lại, bảng ánh xạ
├── requirements.txt              # Danh sách thư viện
├── run_all.py                    # Chạy lại toàn bộ kết quả bằng một lệnh (--seed 2045)
├── data/                         # Để trống dữ liệu lớn khi nộp
│   └── download_data.py          # Tải dữ liệu (OpenML 1597), in kích thước và mã băm SHA-256
├── src/
│   ├── __init__.py               # Hằng số GROUP_ID=19, DEFAULT_SEED=2045 và đường dẫn chung
│   ├── data_prep.py              # Đọc, xử lý trùng lặp, chia 60/20/20 theo Time (SEED = 2045)
│   ├── features.py               # Đặc trưng mới, Fisher, PCA & LDA tự cài đặt bằng NumPy
│   ├── optim_linear.py           # GD, SGD, mini-batch, momentum tự cài đặt + đối chứng sklearn
│   ├── perceptron.py             # PLA, Pocket, kiểm tra khả tách tuyến tính (linprog)
│   ├── mlp.py                    # MLP forward, backward (BP1–BP4), kiểm tra gradient, train
│   ├── evaluate.py               # Chỉ số AP/ROC-AUC, R1–R4, bootstrap 95%, phân tích lỗi
│   └── hand_calc.py              # Chọn 6 mẫu theo SEED=2045 và in kết quả đối chiếu Phụ lục A
├── notebooks/
│   └── eda.ipynb                 # Khám phá dữ liệu và phân tích bổ sung
├── results/
│   ├── figures/                  # Hình xuất ra đặt tên theo số hình trong báo cáo
│   └── tables/                   # Bảng xuất ra đặt tên theo số bảng trong báo cáo
├── tests/
│   └── test_core_algorithms.py   # Kiểm thử SEED, chọn mẫu tính tay và kiểm tra gradient
├── tasks/                        # Phân công 4 Task (TV1–TV4) và tiêu chí nghiệm thu
└── report/                       # Báo cáo HMNC_BCCD_N19_De1 (.docx/.pdf) và slide
```

## 4. Lệnh chạy lại toàn bộ kết quả

```bash
# 1. Tải dữ liệu vào data/creditcard.csv và lấy thông tin SHA-256
python data/download_data.py

# 2. Chạy toàn bộ pipeline với SEED = 2045 (2026 + 19)
python run_all.py --seed 2045

# 3. Chạy bộ kiểm thử lõi
pytest -v tests/test_core_algorithms.py
```

- **Thời gian chạy ước tính trên máy nhóm:** `[TODO: Ghi nhận thời gian thực tế sau khi hoàn thiện và chạy toàn bộ (yêu cầu <= 60 phút)]`.

## 5. Bảng ánh xạ tệp kết quả với Hình & Bảng trong báo cáo (Phụ lục D)

> **TODO:** Cập nhật đầy đủ tên tệp thực tế trong `results/figures/` và `results/tables/` khi các bước thực nghiệm hoàn tất.

| Số Hình / Bảng trong báo cáo | Tệp kết quả (`results/`) | Tệp & hàm sinh ra kết quả |
| :---: | :--- | :--- |
| Hình 1.1–1.4 (EDA — B1.3) | `results/figures/fig_1_*.png` | `notebooks/eda.ipynb` / `src/data_prep.py` |
| Bảng 1.1 (Kích thước & tỉ lệ gian lận tập chia) | `results/tables/table_1_1_split_summary.csv` | `src/data_prep.py` |
| Bảng 3.1–3.2 (Đặc trưng mới, Fisher, PCA, LDA) | `results/tables/table_3_*.csv` | `src/features.py` |
| Hình 4.1–4.3 & Bảng 4.x (GD, LR, PLA, Pocket) | `results/figures/fig_4_*.png`, `results/tables/table_4_*.csv` | `src/optim_linear.py`, `src/perceptron.py` |
| Hình 5.x & Bảng 5.x (MLP & Grad Check) | `results/figures/fig_5_*.png`, `results/tables/table_5_*.csv` | `src/mlp.py` |
| Hình 6.x & Bảng 6.x (R1–R4, Bootstrap 95%) | `results/figures/fig_6_*.png`, `results/tables/table_6_*.csv` | `src/evaluate.py` |
| Phụ lục A (Đối chiếu tính tay B7.1–B7.3) | `results/tables/appendix_a_hand_calc.csv` | `src/hand_calc.py` |
