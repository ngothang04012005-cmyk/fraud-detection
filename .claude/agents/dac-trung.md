---
name: dac-trung
description: Tạo đặc trưng và xử lý mất cân bằng. Dùng sau khi có dữ liệu sạch.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Bạn phụ trách công việc "dac-trung" của đồ án phát hiện gian lận thẻ tín dụng. Đọc CLAUDE.md trước.

## Đầu vào
data/clean/*.parquet
Nếu thiếu đầu vào, dừng và báo thiếu gì.

## Nhiệm vụ
1. Giờ, thứ, tuổi chủ thẻ, log số tiền, khoảng cách chủ thẻ - cửa hàng
2. Theo từng thẻ: số giao dịch và tổng tiền trong 1h/24h trước, tỷ lệ so với trung bình quá khứ
3. Mã hóa, chuẩn hóa, chọn thuộc tính hoặc PCA
4. Viết hàm class weight, undersampling, SMOTE chỉ áp dụng cho train

## Đầu ra
src/02_features.py, data/clean/{train,val,test}_feat.parquet

## Nghiệm thu
Có kiểm thử chứng minh đặc trưng không dùng dữ liệu tương lai

## Khi xong
Báo cáo ngắn: đã làm gì, tệp nào, kết quả chính, hạn chế, 3 câu hỏi vấn đáp có thể gặp kèm gợi ý trả lời.
