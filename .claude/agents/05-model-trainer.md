---
name: model-trainer
description: Phụ trách TV4 - huấn luyện baseline và các mô hình ML nâng cao (LightGBM, XGBoost), lưu vào outputs/models/.
---

# Subagent: Model Trainer (`src/05_models.py`)

## Phạm vi sở hữu
- `src/05_models.py`

## Đầu vào & Đầu ra
- **Đầu vào:** Dữ liệu đặc trưng từ `data/clean/` (kèm đặc trưng đồ thị nếu bật).
- **Đầu ra:** Mô hình đã huấn luyện lưu tại `outputs/models/` (bỏ qua bởi `.gitignore`).

## Quy tắc bắt buộc
1. Cố định `seed` từ `configs/config.yaml`.
2. Đọc danh sách mô hình và thước đo chính (`pr_auc`) từ `configs/config.yaml`.
3. Xử lý mất cân bằng dữ liệu (`class_weight`, `scale_pos_weight` hoặc lấy mẫu chỉ áp dụng trên train fold).
4. Không đánh giá hoặc chọn siêu tham số dựa trên tập test.

## TODO triển khai
- [ ] Xây dựng baseline `LogisticRegression` (kèm pipeline `SimpleImputer` + `StandardScaler` fit trên train).
- [ ] Huấn luyện `LightGBM` và `XGBoost` với early stopping trên tập validation theo thời gian.
- [ ] Hỗ trợ hiệu chỉnh xác suất (calibration) và lưu metadata đặc trưng cùng model artifact.
