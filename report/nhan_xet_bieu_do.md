# Nhận xét Biểu đồ (TV3 — Nguyễn Ngọc Bình)

Tệp này được sinh tự động bởi `src/03_plots.py` từ số liệu thực tế (tuân thủ `CLAUDE.md`, không bịa kết quả).

| STT | Tệp hình | Nhóm biểu đồ | Câu hỏi trả lời | Nhận xét từ số liệu thật |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `outputs/figures/01_dist_class_imbalance.png` | Phân bố | Mức độ mất cân bằng giữa giao dịch gian lận và hợp lệ nghiêm trọng đến đâu? | Trong 1,037,340 giao dịch tập train, chỉ có 5,968 giao dịch gian lận (0.575%, tỷ lệ mất cân bằng khoảng 1:172). Với độ lệch cực lớn này, một mô hình dự đoán toàn 0 vẫn đạt Accuracy ~99.4%, nên bắt buộc phải tối ưu PR-AUC, Recall và áp dụng xử lý mất cân bằng trên train. |
| 2 | `outputs/figures/02_dist_amt_log.png` | Phân bố | Số tiền giao dịch gian lận có khác biệt có ý nghĩa thống kê so với giao dịch hợp lệ không? | Số tiền gian lận có trung vị 397.84 USD (Q75 = 902.91 USD), cao gấp 8.4 lần giao dịch hợp lệ (trung vị 47.22 USD; kiểm định KS = 0.725, Mann–Whitney p < 1e-300). Đuôi phân bố bên phải chứa mật độ gian lận rất cao, khẳng định tuyệt đối không xóa ngoại lai amt theo IQR. |
| 3 | `outputs/figures/03_rel_distance_amt_fraud.png` | Quan hệ | Khoảng cách địa lý đơn lẻ có giúp tách biệt gian lận trên bộ dữ liệu Sparkov không? | Trung vị khoảng cách địa lý gần như đồng nhất giữa gian lận (77.9 km) và hợp lệ (78.2 km), với tỷ lệ gian lận theo các khoảng km dao động quanh mức nền 0.58% (các khoảng tin cậy Wilson 95% chồng lấn nhau). Điều này phản ánh đặc thù bộ dữ liệu mô phỏng Sparkov: khoảng cách đơn lẻ có sức phân tách yếu hơn nhiều so với số tiền và hành vi quá khứ. |
| 4 | `outputs/figures/04_rel_tx_frequency_fraud.png` | Quan hệ | Bất thường hành vi chi tiêu quá khứ và tần suất quẹt thẻ 1h ảnh hưởng thế nào tới xác suất gian lận? | Tỷ lệ gian lận tăng vọt khi giao dịch vượt xa mức chi tiêu quá khứ của chính thẻ đó (đạt 27.31% ở nhóm >10x) và khi xuất hiện chuỗi quẹt thẻ dồn dập trong 1 giờ (đạt 17.98% ở nhóm >=4 GD). Điều này chứng minh hiệu quả của kỹ thuật đặc trưng chuỗi thời gian quá khứ. |
| 5 | `outputs/figures/05_group_fraud_by_hour.png` | Theo nhóm / Thời gian | Gian lận thẻ tín dụng tập trung vào khung giờ nào trong ngày? | Tỷ lệ gian lận đạt đỉnh lúc 22h (2.83%) và thấp nhất lúc 06h (0.09%). Riêng khung đêm khuya 22h–03h chiếm tới 84.8% tổng số ca gian lận, chứng tỏ biến đổi tuần hoàn (hour_sin, hour_cos) là rất cần thiết. |
| 6 | `outputs/figures/06_group_fraud_by_category.png` | Theo nhóm / Thời gian | Những danh mục hàng hóa nào có cả tỷ lệ rủi ro lẫn tỷ trọng gian lận cao nhất? | Danh mục `shopping_net` dẫn đầu với tỷ lệ gian lận 1.76% (gấp 3.1 lần mức nền). Chỉ riêng 2 danh mục dẫn đầu (shopping_net, misc_net) đã đóng góp tới 35.3% tổng số ca gian lận. |
| 7 | `outputs/figures/07_interaction_category_hour_heatmap.png` | Theo nhóm / Thời gian | Sự tương tác phi tuyến giữa danh mục hàng hóa và khung giờ tạo ra điểm nóng gian lận nào? | Điểm nóng rủi ro cao nhất rơi vào `grocery_pos` lúc 23h với tỷ lệ gian lận lên tới 44.53% (gấp hàng chục lần mức nền), trong khi cùng danh mục đó vào ban ngày có rủi ro rất thấp. Tương tác mạnh giữa category × hour lý giải vì sao các mô hình phi tuyến (RF, XGBoost) vượt trội mô hình tuyến tính. |
| 8 | `outputs/figures/08_time_fraud_trend_and_split.png` | Theo nhóm / Thời gian | Dữ liệu có biến động mùa vụ / trôi dạt phân phối theo thời gian không và nên đặt mốc chia Train/Val ở đâu? | Toàn bộ fraudTrain trải qua 18 tháng (2019-01 đến 2020-06), tỷ lệ gian lận biến động từ 0.38% đến 1.04%. Mốc chia thời gian tại 2020-03-06 tách 80% đầu làm Train và 20% cuối làm Validation (khớp pipeline TV2), bảo toàn thứ tự thời gian và tránh rò rỉ tương lai. |

## Các biểu đồ Nhóm 4 (Kết quả mô hình) — Chờ đầu ra TV4

> **Trạng thái:** Chưa chạy biểu đồ `09`–`12` vì chưa có `outputs/tables/metrics.csv` và `outputs/tables/predictions.parquet` từ TV4 (`src/05_models.py`, `src/06_eval.py`). Khi TV4 hoàn thành, chỉ cần chạy lại `python -m src.03_plots` để tự động bổ sung nhận xét từ số liệu thật.

- `09_model_comparison_metrics.png`: So sánh hiệu năng các mô hình theo PR-AUC, ROC-AUC, F1, Recall, Precision.
- `10_model_pr_roc_curves.png`: Đường cong PR (kèm mốc Prevalence) và đường cong ROC.
- `11_model_confusion_matrix.png`: Ma trận nhầm lẫn của mô hình tốt nhất (số tuyệt đối + % chuẩn hóa theo hàng).
- `12_model_threshold_calibration.png`: Độ nhạy Precision/Recall/F1 theo ngưỡng quyết định & đường cong hiệu chuẩn xác suất.
