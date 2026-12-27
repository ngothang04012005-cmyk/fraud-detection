# Phân tích lỗi & Tổng kết định lượng R1–R4 (Tạ Huy Hoàng)

- **Dự án:** `HMNC_BCCD_N19_De1` — Phát hiện giao dịch gian lận thẻ tín dụng
- **Hạt giống tái lập:** `SEED = 2045`
- **Bộ dữ liệu & chia tập:** `src.data_prep` — tổng `283,726` dòng sau loại trùng lặp, `30` đặc trưng (`train=170,235`, `val=56,745`, `test=56,746`).
- **Mô hình tốt nhất trên `val`:** `MLP (NumPy)`
- **Nguyên tắc:** Tập `test` chỉ được đánh giá **đúng 1 lần** sau khi chốt mô hình và ngưỡng trên `val`.

## 1. Trả lời định lượng 4 câu hỏi nghiên cứu

### R1 — Hệ thống chỉ số xếp hạng cho dữ liệu cực lệch
- Mô hình tốt nhất `MLP (NumPy)` đạt trên `test`:
  - `AP (PR-AUC)` = **0.8082** (Bootstrap 95% CI: `[0.7229, 0.8862]`)
  - `ROC-AUC` = **0.9869** (Bootstrap 95% CI: `[0.9762, 0.9951]`)
- So với đường cơ sở ngẫu nhiên (`Random Baseline`): `AP` = **0.0013**, `ROC-AUC` = **0.5000**.
- Bảng đầy đủ `Precision`/`Recall` tại top `0,1%`, `0,5%`, `1,0%` xem tại `results/tables/table_6_1_r1_ranking_metrics.csv`.

### R2 — Ngưỡng quyết định tối ưu theo chi phí phụ thuộc `Amount`
- `c = 2`: `τ* = 0.0295` (tìm trên `val`) cho chi phí `test` = **2648.73** vs `τ=0.5` (**4109.24**, giảm 35.54%) vs `τ_maxF1` (**3109.68**, giảm 14.82%).
- `c = 5`: `τ* = 0.0295` (tìm trên `val`) cho chi phí `test` = **3047.73** vs `τ=0.5` (**4256.24**, giảm 28.39%) vs `τ_maxF1` (**3265.68**, giảm 6.67%).
- `c = 10`: `τ* = 0.3287` (tìm trên `val`) cho chi phí `test` = **3525.68** vs `τ=0.5` (**4501.24**, giảm 21.67%) vs `τ_maxF1` (**3525.68**, giảm 0.00%).

### R3 — Xử lý mất cân bằng và hiệu chỉnh xác suất
- Theo `table_5_4_r3_imbalance_calibration.csv` (Nguyễn Ngọc Bình): hiệu chỉnh **Dal Pozzolo** cho `Undersampling` giảm `Brier Score` trên `val` từ **0.002784** xuống **0.000359**; chi phí `R2 (τ* tối ưu, c=5)` giảm từ **4631.90** xuống **4526.90** *(tại `τ=0.5`, chi phí thay đổi từ **4646.90** lên **4720.86**)*.

### R4 — Phát hiện bất thường bằng PCA & thiếu nhãn gian lận
- `PCA Anomaly (SPE Q)` (khớp **chỉ trên `train[Class == 0]`**) đạt `test AP` = **0.6351**, `test ROC-AUC` = **0.8562**.
- Khi giảm nhãn gian lận trong `train` từ `100%` xuống `5%` (trung bình `5` hạt giống):
  - `MLP (NumPy)`: `val AP` từ **0.7436** ± 0.0073 xuống **0.6641** ± 0.0354.
  - `Logistic (NumPy)`: `val AP` từ **0.7634** ± 0.0173 xuống **0.6551** ± 0.0891.

## 2. Phân tích lỗi (`FN` / `FP`) & Hạn chế
- Đã trích xuất **10** ca `False Negative` thiệt hại lớn nhất và **10** ca `False Positive` điển hình tại `results/tables/table_6_6_error_analysis_fn_fp.csv`.
  - Riêng 4 ca `FN` giá trị cao nhất (`1096.99, 634.30, 357.95, 187.11`) chiếm `2276.35 / 2382.73` (~95.5%) tổng thiệt hại do bỏ sót trên `test`.
- **Hạn chế kỹ thuật của bộ dữ liệu ULB:** Không có mã thẻ (`cc_num`), mã cửa hàng (`merchant`) hay chuỗi lịch sử giao dịch theo từng khách hàng, nên mô hình không thể khai thác đặc trưng hành vi cá nhân hóa hay tần suất trượt theo chủ thẻ.
- **Khuyến nghị vận hành:** Dùng ngưỡng `τ*` tối ưu theo đúng chi phí xử lý cảnh báo `c` của đơn vị (ưu tiên `τ*` tìm trên `val` và hiệu chỉnh xác suất nếu dùng undersampling/class weight).
- **Ghi chú phối hợp:** `src/hand_calc.py` chọn 6 mẫu từ **`train`** theo đúng khung hàm gốc (`select_hand_calc_indices(y_train, seed=2045)`) để tuyệt đối không chạm tập `test` trước bước đánh giá cuối.
