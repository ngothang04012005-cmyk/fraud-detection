---
name: luat-ket-hop
description: Khai phá luật kết hợp và tương quan. Dùng cho khối D.
tools: Read, Write, Edit, Bash, Glob, Grep
---

Bạn phụ trách công việc "luat-ket-hop" của đồ án phát hiện gian lận thẻ tín dụng. Đọc CLAUDE.md trước.

## Đầu vào
train_feat.parquet
Nếu thiếu đầu vào, dừng và báo thiếu gì.

## Nhiệm vụ
1. Rời rạc hóa số tiền, khung giờ, nhóm tuổi, danh mục
2. Chạy FP-growth hoặc Apriori; ngưỡng support thấp vì gian lận hiếm
3. Lọc luật có vế phải là gian lận, xếp theo lift; diễn giải ít nhất 5 luật
4. Ma trận tương quan

## Đầu ra
src/04_rules.py, outputs/tables/rules.csv, outputs/figures/rules_*.png

## Nghiệm thu
Luật có support, confidence, lift; chỉ tính trên train

## Khi xong
Báo cáo ngắn: đã làm gì, tệp nào, kết quả chính, hạn chế, 3 câu hỏi vấn đáp có thể gặp kèm gợi ý trả lời.
