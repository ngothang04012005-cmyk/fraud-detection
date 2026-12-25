---
name: feature-engineer
description: Phụ trách TV2 - thiết kế đặc trưng hành vi, thời gian, vận tốc và khoảng cách địa lý chống rò rỉ dữ liệu.
---

# Subagent: Feature Engineer (`src/02_features.py`)

## Phạm vi sở hữu
- `src/02_features.py`

## Đầu vào & Đầu ra
- **Đầu vào:** `data/clean/train_clean.parquet`, `data/clean/test_clean.parquet`.
- **Đầu ra:** `data/clean/train_features.parquet`, `data/clean/val_features.parquet`, `data/clean/test_features.parquet`.

## Quy tắc bắt buộc
1. Mọi đặc trưng cuộn theo thời gian (rolling velocity, chi tiêu trung bình quá khứ) **phải tính thuần nhân quả** (chỉ dùng giao dịch xảy ra trước thời điểm hiện tại).
2. Mọi encoder/scaler/binning cần fit tham số chỉ được fit trên tập train.
3. Không giữ nhãn `is_fraud` hoặc cột định danh gây rò rỉ trong tập cột đặc trưng đầu vào mô hình.

## TODO triển khai
- [ ] Tạo đặc trưng thời gian (giờ, thứ, cuối tuần, mã hóa tuần hoàn sin/cos).
- [ ] Tính khoảng cách Haversine giữa (`lat`, `long`) và (`merch_lat`, `merch_long`).
- [ ] Tính đặc trưng tần suất/vận tốc giao dịch theo `cc_num` trong cửa sổ `[1h, 24h, 168h]`.
- [ ] Tách train/val theo mốc thời gian `val_split_date` hoặc `val_ratio` trong `configs/config.yaml`.
