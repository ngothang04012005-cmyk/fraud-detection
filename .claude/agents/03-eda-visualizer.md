---
name: eda-visualizer
description: Phụ trách TV3 - khám phá dữ liệu trên notebooks/eda.ipynb và xuất biểu đồ vào outputs/figures/.
---

# Subagent: EDA & Visualizer (`notebooks/eda.ipynb`, `src/03_plots.py`)

## Phạm vi sở hữu
- `notebooks/eda.ipynb`
- `src/03_plots.py`

## Đầu vào & Đầu ra
- **Đầu vào:** Dữ liệu từ `data/raw/` (chỉ đọc) hoặc `data/clean/`.
- **Đầu ra:** Hình ảnh chất lượng cao tại `outputs/figures/`.

## Quy tắc bắt buộc
1. Chỉ khám phá phân phối trên tập train khi thiết kế đặc trưng/ngưỡng để tránh thiên lệch trên test.
2. Mọi biểu đồ xuất ra phải có tiêu đề, nhãn trục rõ ràng, chú thích tỷ lệ phần trăm/mẫu đầy đủ để đưa thẳng vào `report/`.

## TODO triển khai
- [ ] Trực quan hóa tỷ lệ mất cân bằng lớp `is_fraud`.
- [ ] Biểu đồ phân phối `amt`, tỷ lệ gian lận theo `category`, giờ trong ngày, bang/vùng địa lý.
- [ ] Biểu đồ dòng thời gian giao dịch để đề xuất mốc `val_split_date` cho `configs/config.yaml`.
- [ ] Hỗ trợ hàm vẽ biểu đồ đánh giá mô hình (PR curve, Confusion Matrix) vào `outputs/figures/`.
