# Đồ án: Phát hiện giao dịch gian lận thẻ tín dụng

Dự án dùng chung cho 2 học phần:
- **Phân tích và trực quan hóa dữ liệu (004759)**
- **Học máy nâng cao**

Bộ dữ liệu sử dụng: Kaggle *Credit Card Transactions Fraud Detection* (Sparkov, dữ liệu mô phỏng: `fraudTrain.csv`, `fraudTest.csv`, nhãn mục tiêu `is_fraud`).

## Thành viên nhóm (4 thành viên)

| Thành viên | Họ và tên | Vai trò chính | Module phụ trách |
| :--- | :--- | :--- | :--- |
| **TV1** | **Ngô Văn Thắng** | Nhóm trưởng, Đồ thị & Tổng hợp báo cáo | `src/07_graph.py`, `src/utils.py`, `app/streamlit_app.py`, `report/`, `docs/` |
| **TV2** | **Đặng Trần Hà** | Tiền xử lý dữ liệu & Kỹ thuật đặc trưng | `src/01_clean.py`, `src/02_features.py` |
| **TV3** | **Nguyễn Ngọc Bình** | Trực quan hóa & Luật kết hợp | `notebooks/eda.ipynb`, `src/03_plots.py`, `src/04_rules.py` |
| **TV4** | **Tạ Huy Hoàng** | Mô hình phân lớp, Đánh giá & Kiểm thử | `src/05_models.py`, `src/06_eval.py`, `tests/test_no_leakage.py` |

Chi tiết đầu việc, sản phẩm và tiêu chí nghiệm thu xem tại [`PHAN_CONG.md`](PHAN_CONG.md). Quy tắc chung xem tại [`CLAUDE.md`](CLAUDE.md).

## Cấu trúc thư mục

```text
fraud-detection/
├── README.md                 # Hướng dẫn cài đặt và chạy
├── CLAUDE.md                 # Quy tắc chung cho các agent
├── PHAN_CONG.md              # Phân công 4 thành viên & 8 subagent
├── requirements.txt          # Thư viện Python
├── .gitignore                # Bỏ qua data/, outputs/models/, *.parquet
├── .claude/agents/           # 8 subagent (tien-xu-ly, dac-trung, truc-quan-hoa, luat-ket-hop, phan-lop, danh-gia-kiem-thu, do-thi, bao-cao)
├── configs/
│   └── config.yaml           # Đường dẫn, mốc chia, tham số
├── data/
│   ├── raw/                  # fraudTrain.csv, fraudTest.csv (không sửa)
│   └── clean/                # {train,test}.parquet, {train,val,test}_feat.parquet
├── notebooks/
│   └── eda.ipynb             # Khám phá, thử nghiệm
├── src/
│   ├── utils.py              # Đọc config, hàm dùng chung
│   ├── 01_clean.py           # TV2 (Đặng Trần Hà)
│   ├── 02_features.py        # TV2 (Đặng Trần Hà)
│   ├── 03_plots.py           # TV3 (Nguyễn Ngọc Bình)
│   ├── 04_rules.py           # TV3 (Nguyễn Ngọc Bình)
│   ├── 05_models.py          # TV4 (Tạ Huy Hoàng)
│   ├── 06_eval.py            # TV4 (Tạ Huy Hoàng)
│   └── 07_graph.py           # TV1 (Ngô Văn Thắng)
├── tests/
│   └── test_no_leakage.py    # Kiểm tra rò rỉ dữ liệu
├── app/
│   └── streamlit_app.py      # Demo Streamlit
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
├── report/                   # Báo cáo, slide
└── docs/                     # Phân chia 4 task (TV1–TV4), tiến độ, rủi ro, đóng góp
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

## Dữ liệu và Quy trình chạy

1. Đặt `fraudTrain.csv` và `fraudTest.csv` vào `data/raw/` (tuyệt đối không sửa tệp gốc).
2. Chạy lần lượt các bước khi nhóm hoàn thiện mã nguồn:

```bash
python -m src.01_clean      # TV2: Làm sạch -> data/clean/{train,test}.parquet, data_dictionary.csv
python -m src.02_features   # TV2: Đặc trưng -> data/clean/{train,val,test}_feat.parquet
python -m src.03_plots      # TV3: Xuất tối thiểu 8 biểu đồ -> outputs/figures/*.png
python -m src.04_rules      # TV3: Luật kết hợp -> outputs/tables/rules.csv
python -m src.07_graph      # TV1: Đồ thị thẻ-cửa hàng -> outputs/tables/graph_features.parquet
python -m src.05_models     # TV4: Huấn luyện mô hình -> outputs/models/, predictions.parquet, tuning.csv
python -m src.06_eval       # TV4: Đánh giá -> outputs/tables/metrics.csv, test_cases.csv

pytest -v tests/test_no_leakage.py
streamlit run app/streamlit_app.py
```
