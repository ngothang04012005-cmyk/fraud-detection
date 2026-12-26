# Task 3 — Nguyễn Ngọc Bình (TV3: Khối C & D — Trực quan hóa & Luật kết hợp)

- **Vai trò:** Phụ trách trực quan hóa dữ liệu/kết quả (Khối C) và khai phá mẫu thường xuyên, luật kết hợp, tương quan (Khối D) cho học phần **Phân tích và trực quan hóa dữ liệu (`004759`)**.
- **Nhánh Git đề xuất:** `feat/tv3-khoi-c-d`

---

## Phần A — Khối C: Trực quan hóa dữ liệu (`notebooks/eda.ipynb`, `src/03_plots.py`, Tuần 2 & Tuần 4)

### Đầu vào
- Dữ liệu trong `data/clean/` và bảng kết quả mô hình trong `outputs/tables/`

### Đầu việc chi tiết
- [ ] **Thiết kế ít nhất 8 biểu đồ thuộc 4 loại trở lên:**
  1. Biểu đồ **phân bố**
  2. Biểu đồ **quan hệ giữa các biến**
  3. Biểu đồ **so sánh theo nhóm hoặc theo thời gian**
  4. Biểu đồ **kết quả mô hình** (ma trận nhầm lẫn, cụm hoặc dự báo chuỗi thời gian...)
- [ ] **Chuẩn hóa trình bày & Nhận xét:**
  - Mỗi biểu đồ lưu trong `outputs/figures/*.png` phải có **tiêu đề, nhãn trục, đơn vị, chú giải** đầy đủ.
  - Viết nhận xét định lượng dựa trên số liệu thật vào `report/nhan_xet_bieu_do.md` (mỗi hình trả lời rõ một câu hỏi).

---

## Phần B — Khối D: Mẫu thường xuyên, Luật kết hợp & Tương quan (`src/04_rules.py`, Tuần 2)

### Đầu vào
- Dữ liệu huấn luyện trong `data/clean/`

### Đầu việc chi tiết
- [ ] **Rời rạc hóa & Tìm tập mục thường xuyên:**
  - Rời rạc hóa các thuộc tính phù hợp trên tập huấn luyện.
  - Chạy **Apriori hoặc FP-growth** (`mlxtend`) tìm tập mục thường xuyên.
- [ ] **Sinh luật kết hợp & Diễn giải:**
  - Sinh luật với đầy đủ `support`, `confidence`, `lift` → lưu `outputs/tables/rules.csv`.
  - Diễn giải ít nhất **5 luật** tiêu biểu phục vụ bài toán.
- [ ] **Phân tích tương quan:**
  - Tính và vẽ ma trận tương quan giữa các thuộc tính → `outputs/tables/feature_correlations.csv`, `outputs/figures/rules_*.png`.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Trực quan hóa (Khối C) | `notebooks/eda.ipynb`, `src/03_plots.py`, `outputs/figures/*.png`, `report/nhan_xet_bieu_do.md` | >= 8 biểu đồ thuộc >= 4 loại; đủ tiêu đề, nhãn trục, đơn vị và nhận xét |
| Luật & Tương quan (Khối D) | `src/04_rules.py`, `outputs/tables/rules.csv`, `feature_correlations.csv`, `outputs/figures/rules_*.png` | Luật có `support`, `confidence`, `lift`; diễn giải >= 5 luật; có phân tích tương quan |
