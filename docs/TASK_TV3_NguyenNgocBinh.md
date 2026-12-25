# Task 3 — Nguyễn Ngọc Bình (TV3: Trực quan hóa & Luật kết hợp)

- **Vai trò:** Phụ trách trực quan hóa dữ liệu/kết quả (`truc-quan-hoa`) và khai phá luật kết hợp (`luat-ket-hop`).
- **Subagent phụ trách:** [`.claude/agents/truc-quan-hoa.md`](../.claude/agents/truc-quan-hoa.md), [`.claude/agents/luat-ket-hop.md`](../.claude/agents/luat-ket-hop.md)
- **Nhánh Git đề xuất:** `feat/tv3-truc-quan-hoa`, `feat/tv3-luat-ket-hop`
- **Thước đo bắt buộc:** Đọc [`CLAUDE.md`](../CLAUDE.md) trước khi code. Mọi hình phải sinh từ mã, luật chỉ tính trên tập `train`.

---

## Phần A — Công việc `truc-quan-hoa` (Tuần 2 và Tuần 4)

### Đầu vào
- **Tuần 2:** `data/clean/*.parquet` (khám phá trên [`notebooks/eda.ipynb`](../notebooks/eda.ipynb) dùng tập train)
- **Tuần 4:** `outputs/tables/*.csv` (kết quả mô hình từ TV4 và đồ thị từ TV1)

### Đầu việc chi tiết
- [ ] **Thiết kế tối thiểu 8 biểu đồ thuộc đủ 4 nhóm (`src/03_plots.py`):**
  1. **Phân bố (Distribution):** Phân bố tỷ lệ mất cân bằng `is_fraud`, phân bố số tiền `amt` (thang log) giữa hợp lệ và gian lận.
  2. **Quan hệ (Relationship):** Quan hệ giữa khoảng cách địa lý / tần suất giao dịch và gian lận.
  3. **Theo nhóm / Thời gian (Group & Time):** Tỷ lệ gian lận theo khung giờ trong ngày, theo `category`, xu hướng theo thời gian (đề xuất mốc chia `val_split_date`).
  4. **Kết quả mô hình (Model Results):** Đường cong PR/ROC, ma trận nhầm lẫn, so sánh các mô hình (`outputs/tables/metrics.csv`).
- [ ] **Chuẩn hóa trình bày biểu đồ:**
  - Mọi biểu đồ xuất ra `outputs/figures/*.png` phải có **tiêu đề, nhãn trục, đơn vị, chú giải** rõ ràng.
- [ ] **Viết nhận xét định lượng:**
  - Tạo `report/nhan_xet_bieu_do.md`, mỗi biểu đồ viết **1–2 câu nhận xét dựa trên số liệu thật** từ đầu ra của mã và nêu rõ biểu đồ trả lời câu hỏi nào.

---

## Phần B — Công việc `luat-ket-hop` (Tuần 2)

### Đầu vào
- `data/clean/train_feat.parquet` (**chỉ dùng tập `train`**)

### Đầu việc chi tiết
- [ ] **Rời rạc hóa dữ liệu (`src/04_rules.py`):**
  - Rời rạc hóa số tiền (`amt`), khung giờ, nhóm tuổi, danh mục (`category`) dựa trên phân phối của tập `train`.
- [ ] **Khai phá luật kết hợp:**
  - Chạy `FP-growth` hoặc `Apriori` bằng `mlxtend` với ngưỡng `support` thấp phù hợp với lớp gian lận hiếm.
  - Lọc các luật có vế phải là gian lận (`is_fraud = 1`), sắp xếp theo `lift` giảm dần; giữ đầy đủ `support`, `confidence`, `lift`.
  - Xuất bảng luật ra `outputs/tables/rules.csv` và diễn giải tối thiểu **5 luật** tiêu biểu.
- [ ] **Phân tích tương quan:**
  - Tính và vẽ ma trận tương quan (heatmap) giữa các đặc trưng và nhãn → lưu `outputs/figures/rules_*.png`.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Khám phá & Trực quan hóa | `notebooks/eda.ipynb`, `src/03_plots.py`, `outputs/figures/*.png`, `report/nhan_xet_bieu_do.md` | Tối thiểu 8 biểu đồ đủ 4 loại; đầy đủ tiêu đề/nhãn/đơn vị/chú giải; mỗi hình trả lời 1 câu hỏi |
| Luật kết hợp & Tương quan | `src/04_rules.py`, `outputs/tables/rules.csv`, `outputs/figures/rules_*.png` | Luật có `support`, `confidence`, `lift`; chỉ tính trên tập `train`; diễn giải >= 5 luật |

## Chuẩn bị vấn đáp (gợi ý)
1. Vì sao khi chạy FP-growth/Apriori cho bài toán gian lận phải đặt ngưỡng `min_support` rất thấp nhưng vẫn cần lọc theo `lift`?
2. Nếu tính ngưỡng rời rạc hóa số tiền hoặc chạy khai phá luật trên cả `train + test` thì sẽ gây ra vấn đề gì?
3. Trong dữ liệu mất cân bằng, biểu đồ PR curve thể hiện thông tin gì tốt hơn ROC curve?
