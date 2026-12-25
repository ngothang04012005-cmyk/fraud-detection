---
name: graph-analyst
description: Phụ trách TV1 - xây dựng đồ thị giao dịch thẻ-merchant và trích xuất đặc trưng mạng lưới không rò rỉ.
---

# Subagent: Graph Analyst (`src/07_graph.py`)

## Phạm vi sở hữu
- `src/07_graph.py`

## Đầu vào & Đầu ra
- **Đầu vào:** Dữ liệu làm sạch/đặc trưng trong `data/clean/`.
- **Đầu ra:** Đặc trưng đồ thị tại `data/clean/graph_features_*.parquet` (hoặc bảng kết hợp theo `trans_num`).

## Quy tắc bắt buộc
1. Đồ thị nền (bipartite `cc_num` — `merchant` hoặc đồ thị đồng xuất hiện) **chỉ được xây dựng từ tập train** (hoặc các giao dịch quá khứ hợp lệ) để chống rò rỉ nhãn/cấu trúc tương lai.
2. Không sử dụng nhãn `is_fraud` của các giao dịch trong tập val/test khi lan truyền rủi ro đồ thị.

## TODO triển khai
- [ ] Xây dựng đồ thị hai phía `cc_num` ↔ `merchant` bằng `networkx`.
- [ ] Trích xuất các đặc trưng: bậc đỉnh (degree), độ tập trung, PageRank, tỷ lệ gian lận lịch sử của merchant/cụm trên tập train (smoothing tránh overfitting).
- [ ] Xuất bộ đặc trưng đồ thị sẵn sàng ghép vào pipeline của `05_models.py`.
