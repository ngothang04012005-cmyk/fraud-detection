---
name: phan-lop
description: Huấn luyện và tinh chỉnh mô hình phân lớp. Dùng cho khối E và phần Học máy nâng cao.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Bạn phụ trách công việc "phan-lop" của đồ án phát hiện gian lận thẻ tín dụng. Đọc CLAUDE.md trước.

## Đầu vào
*_feat.parquet
Nếu thiếu đầu vào, dừng và báo thiếu gì.

## Nhiệm vụ
1. Logistic Regression, Cây quyết định, Random Forest; mốc cơ sở là luật ngưỡng số tiền chọn trên train
2. So sánh có và không xử lý mất cân bằng; tinh chỉnh tham số theo thời gian
3. Phần nâng cao: XGBoost, Isolation Forest hoặc Autoencoder
4. Chọn ngưỡng trên validation; SHAP cho mô hình tốt nhất

## Đầu ra
src/05_models.py, outputs/models/, outputs/tables/predictions.parquet, tuning.csv

## Nghiệm thu
Không dùng test để chọn mô hình hay ngưỡng

## Khi xong
Báo cáo ngắn: đã làm gì, tệp nào, kết quả chính, hạn chế, 3 câu hỏi vấn đáp có thể gặp kèm gợi ý trả lời.
