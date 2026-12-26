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
- **Thông tin tệp dữ liệu đã dùng** *(xuất tự động từ `python data/download_data.py`)*:
  - **Ngày kiểm / tải:** `2026-12-26 09:02:57 UTC`
  - **Đường dẫn cục bộ:** `data/creditcard.csv` *(tệp dữ liệu lớn bị bỏ qua qua `.gitignore`, không đẩy lên Git)*
  - **Kích thước tệp (bytes):** `151,255,191 bytes` (`144.25 MB`)
  - **Mã băm SHA-256:** `990eca3c0935d0dcc0161daf301a71ffad18b16d63f4bd336e0518d638f9e587`
- **Phát biểu bài toán & Chi phí sai lầm (Task 1 — `B1`):** Phân loại nhị phân (`Class = 1` gian lận, `Class = 0` hợp lệ); loại bỏ `1.081` bản ghi trùng lặp chính xác (còn `283.726` giao dịch, `473` gian lận) trước khi chia `60% / 20% / 20%` theo `Time` (`0` dòng trùng lặp bắc cầu); hàm chi phí bất đối xứng $\text{Chi phí}(\tau) = \sum \text{Amount}_{\text{FN}} + c \cdot N_{\text{alert}}$ với $c \in \{2, 5, 10\}$ (EUR) và từ điển 31 cột lưu tại `results/tables/table_1_0_data_dictionary.csv` và `table_1_2_problem_and_cost_spec.csv`.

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

- **Thời gian chạy thực tế trên máy nhóm:** `96.94 giây` (~1,62 phút) khi chạy bước 1–2 của Task 1 (`data_prep` + `optim_linear` bằng `python run_all.py --seed 2045`; ngưỡng yêu cầu tối đa `<= 60` phút; các bước 3–7 chờ TV2–TV4).

## 5. Bảng ánh xạ tệp kết quả với Hình & Bảng trong báo cáo (Phụ lục D)

> **Trạng thái cập nhật:** Đã hoàn tất truy vết toàn bộ hình/bảng của **Task 1 (`B1`, `B3`, `B10`)**; các phần của Task 2–4 sẽ bổ sung khi TV2–TV4 nộp code.

| Hạng mục / Số Hình & Bảng | Tệp kết quả (`results/`) | Tệp & hàm sinh ra kết quả |
| :---: | :--- | :--- |
| Hình 1.1–1.4 (EDA `B1`: mất cân bằng, `Amount`, `Time`, Top-8 `V` Fisher) | `results/figures/fig_1_1_class_imbalance.png`, `fig_1_2_amount_distribution.png`, `fig_1_3_time_density.png`, `fig_1_4_v_features_outliers.png` | `src/data_prep.py` (`_export_eda_figures`) |
| Bảng 1.0–1.2 (Từ điển dữ liệu 31 cột, chia 60/20/20 & chi phí bài toán) | `results/tables/table_1_0_data_dictionary.csv`, `table_1_1_split_summary.csv`, `table_1_2_problem_and_cost_spec.csv` | `src/data_prep.py` (`_export_tables`) |
| Bảng 3.1–3.2 (Đặc trưng mới, Fisher, PCA, LDA — Task 2) | `results/tables/table_3_*.csv` *(chờ TV2)* | `src/features.py` |
| Hình 4.1–4.3 & Bảng 4.1–4.4 (Grad Check, `eta` × Z-score, L2, 6 Optimizers, `sklearn` — Task 1 `B3`) | `results/figures/fig_4_1_lr_and_scaling.png`, `fig_4_2_optimizer_curves.png`, `fig_4_3_sklearn_pr_comparison.png`; `results/tables/table_4_1_gradient_check.csv`, `table_4_2_lr_scaling_l2.csv`, `table_4_3_optimizer_comparison.csv`, `table_4_4_sklearn_comparison.csv` | `src/optim_linear.py` (`run`) |
| Hình 4.x PLA/Pocket & Khả tách (Task 2) | `results/figures/fig_4_*.png`, `results/tables/table_4_*.csv` *(chờ TV2)* | `src/perceptron.py` |
| Hình 5.x & Bảng 5.x (MLP, Grad Check & R3 — Task 3) | `results/figures/fig_5_*.png`, `results/tables/table_5_*.csv` *(chờ TV3)* | `src/mlp.py` |
| Hình 6.x & Bảng 6.x (R1, R2, R4, Bootstrap 95%, Lỗi — Task 4) | `results/figures/fig_6_*.png`, `results/tables/table_6_*.csv` *(chờ TV4)* | `src/evaluate.py` |
| Phụ lục A (Đối chiếu tính tay B7.1–B7.3 — Task 4) | `results/tables/appendix_a_hand_calc.csv` *(chờ TV4)* | `src/hand_calc.py` |
