---
name: rules-engine
description: Phụ trách TV3 - xây dựng hệ luật nghiệp vụ phát hiện gian lận làm baseline giải thích được.
---

# Subagent: Rules Engine (`src/04_rules.py`)

## Phạm vi sở hữu
- `src/04_rules.py`

## Đầu vào & Đầu ra
- **Đầu vào:** `data/clean/train_features.parquet`, `val_features.parquet`, `test_features.parquet`.
- **Đầu ra:** Bảng đánh giá hệ luật tại `outputs/tables/rules_metrics.csv` (hoặc `.json`) và điểm luật cho mỗi giao dịch.

## Quy tắc bắt buộc
1. Các ngưỡng quantile (ví dụ `high_amount_quantile`) chỉ được ước lượng trên tập train.
2. Mỗi luật phải giải thích được rõ ràng lý do kích hoạt (rule flags / reason codes) để hiển thị trong `app/streamlit_app.py`.

## TODO triển khai
- [ ] Thiết kế tập luật (giao dịch giá trị cao bất thường, đêm khuya + category rủi ro, khoảng cách địa lý xa, tần suất cao đột biến).
- [ ] Kết hợp điểm tổng hợp các luật và đánh giá Precision/Recall/F1 trên tập val/test.
- [ ] So sánh rule-based baseline với mô hình ML của TV4.
