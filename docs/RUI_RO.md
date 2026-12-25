# Quản lý rủi ro dự án (`docs/RUI_RO.md`)

| STT | Rủi ro | Mức độ | Biện pháp phòng tránh / Giảm thiểu |
| :--- | :--- | :--- | :--- |
| 1 | **Rò rỉ dữ liệu theo thời gian (Temporal Leakage)** | Cao | Tách train/val/test theo thời gian; chạy `tests/test_no_leakage.py` trước khi merge. |
| 2 | **Mất cân bằng lớp nghiêm trọng (~0.5% gian lận)** | Cao | Dùng PR-AUC và Recall@FPR làm chỉ số chính; xử lý trọng số lớp chỉ trên train. |
| 3 | **Rò rỉ từ đặc trưng đồ thị (`07_graph.py`)** | Cao | Chỉ dựng đồ thị nền và thống kê rủi ro nút trên tập train; kiểm tra chéo trong unit test. |
| 4 | **Xung đột code hoặc lệch schema giữa các thành viên** | Trung bình | Thống nhất hợp đồng `.parquet` trong `CLAUDE.md` và thông số trong `configs/config.yaml`. |
| 5 | **Đẩy nhầm file dữ liệu/model nặng lên Git** | Trung bình | Kiểm tra kỹ `.gitignore` và chạy `git status` trước mọi lần commit/push. |
