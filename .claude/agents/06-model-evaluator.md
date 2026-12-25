---
name: model-evaluator
description: Phụ trách TV4 - đánh giá mô hình cho dữ liệu mất cân bằng, chọn ngưỡng và phân tích lỗi.
---

# Subagent: Model Evaluator (`src/06_eval.py`)

## Phạm vi sở hữu
- `src/06_eval.py`

## Đầu vào & Đầu ra
- **Đầu vào:** Mô hình trong `outputs/models/` và dữ liệu val/test từ `data/clean/`.
- **Đầu ra:** Bảng chỉ số so sánh tại `outputs/tables/` (PR-AUC, ROC-AUC, Recall@FPR, Precision@K, tối ưu ngưỡng).

## Quy tắc bắt buộc
1. Không dùng `Accuracy` làm chỉ số chính; luôn báo cáo **PR-AUC** và **Recall tại mức FPR thấp** (ví dụ FPR = 1%, 0.5%).
2. Ngưỡng phân loại tối ưu phải được chọn trên tập validation trước khi đánh giá một lần cuối trên tập test.

## TODO triển khai
- [ ] Triển khai hàm tính PR-AUC, ROC-AUC, F1, Precision@K, Recall@FPR.
- [ ] Tối ưu ngưỡng theo F1 hoặc hàm chi phí nghiệp vụ (False Positive vs False Negative).
- [ ] Xuất bảng so sánh giữa Rule-based (`04_rules.py`), Baseline và các mô hình nâng cao vào `outputs/tables/`.
