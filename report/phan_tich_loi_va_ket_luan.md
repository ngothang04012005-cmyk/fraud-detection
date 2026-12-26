# Phân tích lỗi & Tổng kết định lượng R1–R4 (Tạ Huy Hoàng)

- **Dự án:** `HMNC_BCCD_N19_De1` — Phát hiện giao dịch gian lận thẻ tín dụng
- **Hạt giống tái lập:** `SEED = 2045`
- **Mô hình tốt nhất trên `val`:** `MLP (NumPy)`
- **Nguyên tắc:** Tập `test` chỉ được đánh giá **đúng 1 lần** sau khi chốt mô hình và ngưỡng trên `val`.

## 1. Trả lời định lượng 4 câu hỏi nghiên cứu

### R1 — Hệ thống chỉ số xếp hạng cho dữ liệu cực lệch
- Mô hình tốt nhất `MLP (NumPy)` đạt trên `test`:
  - `AP (PR-AUC)` = **0.8148** (Bootstrap 95% CI: `[0.7287, 0.8963]`)
  - `ROC-AUC` = **0.9687** (Bootstrap 95% CI: `[0.9340, 0.9945]`)
- So với đường cơ sở ngẫu nhiên (`Random Baseline`): `AP` = **0.0013**, `ROC-AUC` = **0.5000**.
- Bảng đầy đủ `Precision`/`Recall` tại top `0,1%`, `0,5%`, `1,0%` xem tại `results/tables/table_6_1_r1_ranking_metrics.csv`.

### R2 — Ngưỡng quyết định tối ưu theo chi phí phụ thuộc `Amount`
- `c = 2`: `τ* = 0.0680` (tìm trên `val`) cho chi phí `test` = **2578.73** vs `τ=0.5` (**2797.17**, giảm 7.81%) vs `τ_maxF1` (**2797.17**, giảm 7.81%).
- `c = 5`: `τ* = 0.0680` (tìm trên `val`) cho chi phí `test` = **2872.73** vs `τ=0.5` (**2974.17**, giảm 3.41%) vs `τ_maxF1` (**2974.17**, giảm 3.41%).
- `c = 10`: `τ* = 0.0680` (tìm trên `val`) cho chi phí `test` = **3362.73** vs `τ=0.5` (**3269.17**, tăng nhẹ 2.86% do lệch phân phối giữa `val` và `test`) vs `τ_maxF1` (**3269.17**, tăng nhẹ 2.86%).

### R3 — Xử lý mất cân bằng và hiệu chỉnh xác suất
- Theo `table_5_4_r3_imbalance_calibration.csv` (Nguyễn Ngọc Bình): hiệu chỉnh **Dal Pozzolo** cho `Undersampling` giảm mạnh `Brier Score` trên `val` từ **0.002784** xuống **0.000359** (gần 7,8 lần); chi phí `R2` tại ngưỡng tối ưu `τ*` (`c=5`) cũng giảm từ **4631.90** xuống **4526.90** *(tại ngưỡng cố định `τ=0.5`, chi phí thay đổi từ **4646.90** lên **4720.86**)*.

### R4 — Phát hiện bất thường bằng PCA & thiếu nhãn gian lận
- `PCA Anomaly (SPE Q)` (khớp **chỉ trên `train[Class == 0]`**) đạt `test AP` = **0.6300**, `test ROC-AUC` = **0.8922**.
- Khi giảm nhãn gian lận trong `train` từ `100%` xuống `5%` (trung bình `5` hạt giống):
  - `MLP (NumPy)`: `val AP` từ **0.7295** ± 0.0114 xuống **0.6465** ± 0.0505.
  - `Logistic (NumPy)`: `val AP` từ **0.7057** ± 0.0064 xuống **0.3719** ± 0.0777.

## 2. Phân tích lỗi (`FN` / `FP`) & Hạn chế
- Đã trích xuất **10** ca `False Negative` thiệt hại lớn nhất và **10** ca `False Positive` điển hình tại `results/tables/table_6_6_error_analysis_fn_fp.csv`.
- **Hạn chế kỹ thuật của bộ dữ liệu ULB:** Không có mã thẻ (`cc_num`), mã cửa hàng (`merchant`) hay chuỗi lịch sử giao dịch theo từng khách hàng, nên mô hình không thể khai thác đặc trưng hành vi cá nhân hóa hay tần suất trượt theo chủ thẻ.
- **Khuyến nghị vận hành:** Dùng ngưỡng `τ*` tối ưu theo đúng chi phí xử lý cảnh báo `c` của đơn vị (ưu tiên `τ*` tìm trên `val` và hiệu chỉnh xác suất nếu dùng undersampling/class weight).
