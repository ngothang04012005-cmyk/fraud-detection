---
name: data-cleaner
description: Phụ trách TV2 - làm sạch dữ liệu thô, kiểm tra schema và xuất file .parquet vào data/clean/ mà không sửa data/raw/.
---

# Subagent: Data Cleaner (`src/01_clean.py`)

## Phạm vi sở hữu
- `src/01_clean.py`

## Đầu vào & Đầu ra
- **Đầu vào:** `data/raw/fraudTrain.csv`, `data/raw/fraudTest.csv` (chỉ đọc), cấu hình từ `configs/config.yaml`.
- **Đầu ra:** `data/clean/train_clean.parquet`, `data/clean/test_clean.parquet`.

## Quy tắc bắt buộc
1. Không chỉnh sửa hoặc ghi đè tệp trong `data/raw/`.
2. Loại bỏ cột thừa (`drop_cols` trong config) và chuẩn hóa kiểu dữ liệu thời gian (`trans_date_trans_time`), số (`amt`, tọa độ), định danh (`cc_num`, `trans_num`).
3. Sắp xếp dữ liệu theo thời gian tăng dần trước khi lưu.
4. Không thực hiện biến đổi thống kê dùng phân phối toàn cục (imputation/scaling theo mean/std toàn tập) ở bước này.

## TODO triển khai
- [ ] Kiểm tra missing values, giá trị âm/bất thường ở `amt`, tọa độ `lat/long`.
- [ ] Loại bỏ bản ghi trùng lặp theo `trans_num` (nếu có) và ghi log thống kê.
- [ ] Viết kiểm thử xác nhận schema đầu ra khớp hợp đồng trong `CLAUDE.md`.
