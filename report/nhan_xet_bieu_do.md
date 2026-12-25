# Nhận xét Biểu đồ (TV3 — Nguyễn Ngọc Bình)

> **Trạng thái hiện tại:** **CHƯA CHẠY TRÊN DỮ LIỆU THẬT** (thư mục `data/raw/` và `data/clean/` hiện chưa có dữ liệu `fraudTrain.csv` / `train_feat.parquet`, và `outputs/tables/metrics.csv` của TV4 chưa được sinh).  
> Theo quy tắc trong `CLAUDE.md` (*"Không bịa kết quả. Chưa chạy được thì ghi rõ là chưa chạy"*), toàn bộ các con số định lượng (tỷ lệ, trung vị, KS-test, Mann–Whitney p-value, PR-AUC, TP/FP/FN...) sẽ được **`src/03_plots.py` tự động tính và ghi đè từ số liệu thật** ngay khi chạy lệnh `python -m src.03_plots`.

## Danh mục 12 biểu đồ chuẩn hóa thuộc đủ 4 nhóm

| STT | Tệp hình (`outputs/figures/`) | Nhóm biểu đồ | Câu hỏi trả lời | Nhận xét từ số liệu thật |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `01_dist_class_imbalance.png` | Phân bố | Mức độ mất cân bằng giữa giao dịch gian lận và hợp lệ nghiêm trọng đến đâu? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 2 | `02_dist_amt_log.png` | Phân bố | Số tiền giao dịch gian lận có khác biệt có ý nghĩa thống kê (KS, Mann–Whitney) so với giao dịch hợp lệ không? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 3 | `03_rel_distance_amt_fraud.png` | Quan hệ | Khoảng cách địa lý đơn lẻ có giúp tách biệt gian lận trên bộ dữ liệu Sparkov không? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 4 | `04_rel_tx_frequency_fraud.png` | Quan hệ | Bất thường hành vi chi tiêu quá khứ và tần suất quẹt thẻ 1h ảnh hưởng thế nào tới xác suất gian lận? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 5 | `05_group_fraud_by_hour.png` | Theo nhóm / Thời gian | Gian lận thẻ tín dụng tập trung vào khung giờ nào trong ngày? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 6 | `06_group_fraud_by_category.png` | Theo nhóm / Thời gian | Những danh mục hàng hóa nào có cả tỷ lệ rủi ro lẫn tỷ trọng gian lận cao nhất? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 7 | `07_interaction_category_hour_heatmap.png` | Theo nhóm / Thời gian | Sự tương tác phi tuyến giữa danh mục hàng hóa và khung giờ tạo ra điểm nóng gian lận nào? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 8 | `08_time_fraud_trend_and_split.png` | Theo nhóm / Thời gian | Dữ liệu có biến động mùa vụ / trôi dạt phân phối theo thời gian không và nên đặt mốc chia `train/val` ở đâu? | *(Chưa chạy — tự động cập nhật từ `src/03_plots.py`)* |
| 9 | `09_model_comparison_metrics.png` | Kết quả mô hình | Mô hình nào đạt hiệu năng tốt nhất theo `PR-AUC` và vượt mốc cơ sở bao nhiêu? | *(Chưa chạy — chờ `outputs/tables/metrics.csv` từ TV4)* |
| 10 | `10_model_pr_roc_curves.png` | Kết quả mô hình | Sự đánh đổi giữa `Precision` và `Recall` giữa các mô hình khác biệt ra sao so với mốc ngẫu nhiên (prevalence)? | *(Chưa chạy — chờ `outputs/tables/predictions.parquet` từ TV4)* |
| 11 | `11_model_confusion_matrix.png` | Kết quả mô hình | Mô hình tốt nhất phát hiện đúng bao nhiêu ca gian lận và tỷ lệ bỏ sót / báo nhầm là bao nhiêu? | *(Chưa chạy — chờ `outputs/tables/predictions.parquet` từ TV4)* |
| 12 | `12_model_threshold_calibration.png` | Kết quả mô hình | Ngưỡng quyết định ảnh hưởng thế nào tới cân bằng FN/FP và xác suất dự đoán có đáng tin cậy (calibration) không? | *(Chưa chạy — chờ `outputs/tables/predictions.parquet` từ TV4)* |

## Biểu đồ bổ sung từ phần Luật kết hợp & Tương quan (`src/04_rules.py`)
- `outputs/figures/rules_correlation_matrix.png`: Ma trận tương quan Pearson & so sánh Pearson $r$ vs Spearman $\rho$ với nhãn `is_fraud` trên tập train.
- `outputs/figures/rules_top_lift.png`: Top luật gian lận (ưu tiên luật không dư thừa theo Bayardo improvement) xếp theo `Lift` + biểu đồ phân tán `Support` vs `Confidence` tô màu theo `Lift`.
