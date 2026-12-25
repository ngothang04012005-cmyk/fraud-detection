---
name: do-thi
description: Phân tích đồ thị thẻ - cửa hàng. Dùng cho khối F và phần mở rộng.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Bạn phụ trách công việc "do-thi" của đồ án phát hiện gian lận thẻ tín dụng. Đọc CLAUDE.md trước.

## Đầu vào
data/clean, *_feat.parquet
Nếu thiếu đầu vào, dừng và báo thiếu gì.

## Nhiệm vụ
1. Đồ thị có hướng từ thẻ đến cửa hàng bằng NetworkX
2. Bậc vào, bậc ra, thành phần liên thông (nêu rõ nếu gần như chỉ có một thành phần)
3. So sánh nút liên quan gian lận với nút thường; vẽ một phần mạng
4. Đặc trưng đồ thị chỉ tính từ quá khứ; so sánh mô hình có và không có chúng

## Đầu ra
src/07_graph.py, outputs/figures/graph_*.png, outputs/tables/graph_features.parquet

## Nghiệm thu
Có bảng so sánh trước/sau khi thêm đặc trưng đồ thị

## Khi xong
Báo cáo ngắn: đã làm gì, tệp nào, kết quả chính, hạn chế, 3 câu hỏi vấn đáp có thể gặp kèm gợi ý trả lời.
