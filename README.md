# Đồ án Báo cáo Chuyên đề — Phân tích và Trực quan hóa Dữ liệu (004759)

Dự án thực hiện trọn vẹn 8 khối nội dung (Khối A–H) theo đề cương học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**, tập trung vào các kỹ thuật cốt lõi của học phần: tiền xử lý dữ liệu, trực quan hóa ít nhất 8 biểu đồ (4 nhóm), luật kết hợp & tương quan, ít nhất 2 mô hình Chương 4 (ví dụ Cây quyết định, Random Forest), phân cụm hoặc chuỗi thời gian (Khối F, chờ giảng viên duyệt), kiểm thử & hồ sơ làm việc nhóm.

## Thành viên nhóm (4 thành viên)

| Thành viên | Họ và tên | Vai trò chính | Khối & Module phụ trách |
| :--- | :--- | :--- | :--- |
| **TV1** | **Ngô Văn Thắng** | Nhóm trưởng, Khối A, F & H | `src/utils.py`, `src/07_cluster_or_ts.py`, `app/streamlit_app.py`, `docs/`, `report/` |
| **TV2** | **Đặng Trần Hà** | Khối B — Dữ liệu & Tiền xử lý | `src/01_clean.py`, `src/02_features.py` |
| **TV3** | **Nguyễn Ngọc Bình** | Khối C & D — Trực quan hóa & Luật kết hợp | `notebooks/eda.ipynb`, `src/03_plots.py`, `src/04_rules.py` |
| **TV4** | **Tạ Huy Hoàng** | Khối E & G — Mô hình Chương 4 & Kiểm thử | `src/05_models.py`, `src/06_eval.py`, `tests/test_no_leakage.py` |

Chi tiết phân công xem tại [`docs/`](docs/) và hồ sơ nhóm tại [`docs/HO_SO_NHOM.md`](docs/HO_SO_NHOM.md).

## Cấu trúc thư mục

```text
├── README.md                 # Hướng dẫn cài đặt và chạy
├── requirements.txt          # Thư viện Python cho học phần 004759
├── .gitignore                # Bỏ qua data/, outputs/models/, *.parquet, .venv/
├── configs/
│   └── config.yaml           # Đường dẫn, tham số chia tập và thuật toán
├── data/
│   ├── raw/                  # Dữ liệu gốc (chỉ đọc, không sửa)
│   └── clean/                # Dữ liệu đã làm sạch & biến đổi (.parquet)
├── notebooks/
│   └── eda.ipynb             # Khám phá và thử nghiệm dữ liệu
├── src/
│   ├── utils.py              # Đọc config, hàm dùng chung
│   ├── 01_clean.py           # Khối B: Làm sạch & từ điển dữ liệu (TV2)
│   ├── 02_features.py        # Khối B: Chuyển hóa, chuẩn hóa, chọn thuộc tính/PCA (TV2)
│   ├── 03_plots.py           # Khối C: Ít nhất 8 biểu đồ (4 nhóm) (TV3)
│   ├── 04_rules.py           # Khối D: Apriori / FP-growth & tương quan (TV3)
│   ├── 05_models.py          # Khối E: Mô hình Chương 4 (Decision Tree, Random Forest...) (TV4)
│   ├── 06_eval.py            # Khối G: Độ đo, bảng ca kiểm thử, phân tích lỗi (TV4)
│   └── 07_cluster_or_ts.py   # Khối F: Phân cụm hoặc chuỗi thời gian (TV1)
├── tests/
│   └── test_no_leakage.py    # Kiểm tra cấu hình và chống rò rỉ dữ liệu
├── app/
│   └── streamlit_app.py      # Demo chạy được (Khối H)
├── outputs/
│   ├── figures/              # Biểu đồ xuất ra (.png)
│   ├── tables/               # Bảng thống kê, luật, metrics, ca kiểm thử (.csv)
│   └── models/               # Mô hình đã huấn luyện (bị .gitignore)
├── report/                   # Báo cáo thuyết minh (20–30 trang), slide (10–12 trang)
└── docs/                     # Hồ sơ nhóm (Phụ lục A–D) và 4 task thành viên
```

## Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Quy trình chạy (sau khi chốt dữ liệu với giảng viên)

1. Đặt tệp dữ liệu gốc đã được duyệt vào `data/raw/` và khai báo tên tệp, cột mục tiêu trong `configs/config.yaml`.
2. Chạy lần lượt các bước:

```bash
python -m src.01_clean          # Khối B: Làm sạch & từ điển dữ liệu (TV2)
python -m src.02_features       # Khối B: Chuyển hóa, chuẩn hóa, chọn thuộc tính (TV2)
python -m src.03_plots          # Khối C: Sinh >= 8 biểu đồ thuộc 4 nhóm (TV3)
python -m src.04_rules          # Khối D: Luật kết hợp & ma trận tương quan (TV3)
python -m src.05_models         # Khối E: Mô hình Chương 4 & tinh chỉnh tham số (TV4)
python -m src.07_cluster_or_ts  # Khối F: Phân cụm hoặc chuỗi thời gian (TV1)
python -m src.06_eval           # Khối G: Đánh giá, bảng ca kiểm thử & phân tích lỗi (TV4)

pytest -v tests/test_no_leakage.py
streamlit run app/streamlit_app.py
```
