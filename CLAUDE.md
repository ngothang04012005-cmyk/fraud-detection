# CLAUDE.md — Quy tắc chung cho các Agent và Thành viên

Tài liệu này quy định nguyên tắc kỹ thuật bắt buộc cho mọi subagent trong `.claude/agents/` và toàn bộ thành viên (`TV1`–`TV4`) khi phát triển dự án **Fraud Detection**.

## 1. Nguyên tắc bất di bất dịch (Golden Rules)

1. **Bảo toàn dữ liệu gốc (`data/raw/`)**:
   - Xem `data/raw/fraudTrain.csv` và `data/raw/fraudTest.csv` là **chỉ đọc (read-only)**.
   - Mọi dữ liệu sau xử lý phải ghi vào `data/clean/` dưới dạng `.parquet`.
2. **Chống rò rỉ dữ liệu (Zero Data Leakage)**:
   - Không dùng `train_test_split(..., shuffle=True)` trên dữ liệu giao dịch theo thời gian; luôn chia theo mốc thời gian (`split_date` / `temporal`).
   - Mọi phép biến đổi cần học tham số (`StandardScaler`, `TargetEncoder`, `Imputer`, ngưỡng quantile, đặc trưng đồ thị `07_graph.py`) **chỉ được fit trên tập train** (hoặc tính thuần nhân quả theo quá khứ `t' < t`).
   - Không đưa các cột định danh rò rỉ (`trans_num`, chỉ số dòng gốc) hoặc nhãn `is_fraud` vào ma trận đặc trưng.
3. **Cấu hình tập trung (`configs/config.yaml`)**:
   - Không hardcode đường dẫn, seed, tỷ lệ chia hay siêu tham số trong `src/`.
   - Luôn đọc cấu hình thông qua `src/utils.py` (`load_config()`).
4. **Đo lường đúng bản chất dữ liệu mất cân bằng**:
   - Gian lận chiếm tỷ lệ rất nhỏ; không dùng `Accuracy` làm thước đo chính.
   - Ưu tiên **PR-AUC (Average Precision)**, **Recall @ FPR cố định**, **Precision@K**, **F1** và phân tích chi phí sai số (FP vs FN).
5. **Tôn trọng phạm vi sở hữu file**:
   - Mỗi agent/thành viên chỉ sửa module mình phụ trách theo `PHAN_CONG.md` và `.claude/agents/`.
   - Mọi thay đổi ảnh hưởng đến schema dữ liệu chung hoặc `configs/config.yaml` phải cập nhật `tests/test_no_leakage.py` và thông báo nhóm.

## 2. Hợp đồng dữ liệu (Data Contract — TODO chuẩn hóa sau EDA)

- Đầu vào thô: `data/raw/fraudTrain.csv`, `data/raw/fraudTest.csv`.
- Đầu ra làm sạch (`01_clean.py`): `data/clean/train_clean.parquet`, `data/clean/test_clean.parquet` (và/hoặc `val_clean.parquet`).
- Đầu ra đặc trưng (`02_features.py`): `data/clean/train_features.parquet`, `data/clean/val_features.parquet`, `data/clean/test_features.parquet`.
- Đầu ra đồ thị (`07_graph.py`): `data/clean/graph_features_*.parquet` hoặc tích hợp theo khóa giao dịch `trans_num`.

## 3. Quy trình kiểm tra trước khi commit

- [ ] Đã kiểm tra không có file dữ liệu lớn trong `data/` hoặc file nặng trong `outputs/models/` bị theo dõi bởi Git.
- [ ] Chạy `pytest tests/test_no_leakage.py` không có lỗi.
- [ ] Cập nhật trạng thái và ghi chú trong `docs/TIEN_DO.md` nếu hoàn thành một milestone.
