# Fraud Detection — Dự án Học máy Nâng cao

Dự án phát hiện gian lận giao dịch thẻ tín dụng (Credit Card Fraud Detection) sử dụng dữ liệu `fraudTrain.csv` và `fraudTest.csv` (Sparkov dataset), kết hợp làm sạch dữ liệu chống rò rỉ (anti-leakage), đặc trưng hành vi/thời gian, luật nghiệp vụ (rule-based), mô hình học máy và phân tích đồ thị (graph).

> **Trạng thái hiện tại:** Khung dự án khởi tạo (skeleton + TODO) để các thành viên phát triển theo phân công.

## Cấu trúc thư mục

```text
fraud-detection/
├── README.md                 # Hướng dẫn cài đặt và chạy pipeline
├── CLAUDE.md                 # Quy tắc chung cho các agent & lập trình viên
├── PHAN_CONG.md              # Bảng phân công TV1–TV4
├── requirements.txt          # Thư viện Python cần thiết
├── .gitignore                # Bỏ qua data/, outputs/models/, cache...
├── .claude/agents/           # 8 subagent chuyên trách
├── configs/
│   └── config.yaml           # Đường dẫn, mốc chia thời gian, tham số
├── data/
│   ├── raw/                  # fraudTrain.csv, fraudTest.csv (KHÔNG SỬA)
│   └── clean/                # Dữ liệu sạch & đặc trưng (.parquet)
├── notebooks/
│   └── eda.ipynb             # Khám phá dữ liệu, thử nghiệm
├── src/
│   ├── utils.py              # Đọc config, hàm dùng chung
│   ├── 01_clean.py           # TV2: Làm sạch dữ liệu
│   ├── 02_features.py        # TV2: Kỹ thuật đặc trưng (temporal/velocity/geo)
│   ├── 03_plots.py           # TV3: Trực quan hóa EDA & kết quả
│   ├── 04_rules.py           # TV3: Hệ luật phát hiện gian lận
│   ├── 05_models.py          # TV4: Huấn luyện mô hình ML
│   ├── 06_eval.py            # TV4: Đánh giá, chọn ngưỡng, phân tích lỗi
│   └── 07_graph.py           # TV1: Phân tích đồ thị giao dịch
├── tests/
│   └── test_no_leakage.py    # Kiểm tra rò rỉ dữ liệu
├── app/
│   └── streamlit_app.py      # Ứng dụng demo
├── outputs/
│   ├── figures/              # Biểu đồ xuất ra
│   ├── tables/               # Bảng metric, báo cáo định lượng
│   └── models/               # Checkpoint mô hình (bị gitignore)
├── report/                   # Báo cáo, slide thuyết trình
└── docs/                     # Tiến độ, rủi ro, đóng góp
```

## Cài đặt môi trường

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt
```

## Chuẩn bị dữ liệu

1. Đặt hai tệp gốc `fraudTrain.csv` và `fraudTest.csv` vào `data/raw/`.
2. Tuyệt đối **không chỉnh sửa** dữ liệu trong `data/raw/`.
3. Kiểm tra và cập nhật tham số trong `configs/config.yaml` nếu cần.

## Quy trình chạy (Pipeline dự kiến)

```bash
# Bước 1–2 (TV2): Làm sạch & tạo đặc trưng
python -m src.01_clean
python -m src.02_features

# Bước 3–4 (TV3): Vẽ biểu đồ & chạy rule-based baseline
python -m src.03_plots
python -m src.04_rules

# Bước 7 (TV1): Tạo đặc trưng/điểm rủi ro đồ thị (fit trên tập train)
python -m src.07_graph

# Bước 5–6 (TV4): Huấn luyện & đánh giá mô hình
python -m src.05_models
python -m src.06_eval

# Kiểm tra chống rò rỉ dữ liệu
pytest -v tests/test_no_leakage.py

# Chạy demo Streamlit
streamlit run app/streamlit_app.py
```

## Ghi chú phát triển

- Đọc kỹ [`CLAUDE.md`](CLAUDE.md) và [`PHAN_CONG.md`](PHAN_CONG.md) trước khi code.
- Mọi thay đổi trên pipeline dữ liệu/đặc trưng cần đi kèm kiểm tra trong `tests/test_no_leakage.py`.
