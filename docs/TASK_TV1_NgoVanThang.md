# Task 1 — Ngô Văn Thắng (TV1: Nhóm trưởng, Đồ thị & Tổng hợp)

- **Vai trò:** Nhóm trưởng — phụ trách phân tích đồ thị (`do-thi`) và tổng hợp báo cáo/demo (`bao-cao`).
- **Subagent phụ trách:** [`.claude/agents/do-thi.md`](../.claude/agents/do-thi.md), [`.claude/agents/bao-cao.md`](../.claude/agents/bao-cao.md)
- **Nhánh Git đề xuất:** `feat/tv1-bao-cao-demo`, `feat/tv1-do-thi`
- **Thước đo bắt buộc:** Đọc [`CLAUDE.md`](../CLAUDE.md) và [`configs/config.yaml`](../configs/config.yaml) trước khi code (`random_state=42`, giải thích mã bằng tiếng Việt phục vụ vấn đáp).

---

## Phần A — Công việc `bao-cao` (Tuần 1 và Tuần 4)

### Đầu vào
- `outputs/` (biểu đồ, bảng metric, mô hình), `docs/`, `report/`
- Thông tin tiến độ và đóng góp do các thành viên gửi về.

### Đầu việc chi tiết
- [ ] **Tuần 1 — Khởi tạo & Lập kế hoạch:**
  - Mô tả bài toán phát hiện gian lận thẻ tín dụng, đặt tối thiểu **3 câu hỏi nghiên cứu**.
  - Xây dựng quy trình theo khung **CRISP-DM**, kế hoạch thực hiện và bảng quản lý rủi ro ([`RUI_RO.md`](RUI_RO.md)).
  - Điều phối dựng cấu trúc repo, [`README.md`](../README.md), [`requirements.txt`](../requirements.txt), [`configs/config.yaml`](../configs/config.yaml).
- [ ] **Tuần 4 — Demo & Tổng hợp báo cáo:**
  - Hoàn thiện giao diện demo chạy được tại [`app/streamlit_app.py`](../app/streamlit_app.py).
  - Biên soạn báo cáo **20–30 trang** theo đúng cấu trúc đề (`report/bao_cao.docx`, `report/bao_cao.pdf`) và slide **10–12 trang** (`report/slide.pptx`).
  - Bổ sung mục **khai báo công cụ AI** đã sử dụng trong báo cáo.
  - Cập nhật nhật ký tiến độ ([`TIEN_DO.md`](TIEN_DO.md)) và đóng góp ([`DONG_GOP.md`](DONG_GOP.md)) **chỉ ghi theo thông tin thành viên cung cấp**.

---

## Phần B — Công việc `do-thi` (Tuần 3)

### Đầu vào (phụ thuộc Task 2 của Đặng Trần Hà)
- `data/clean/{train,val,test}_feat.parquet`

### Đầu việc chi tiết
- [ ] **Dựng đồ thị có hướng (`src/07_graph.py`):**
  - Dùng `NetworkX` (`DiGraph`) dựng đồ thị có hướng từ thẻ (`cc_num`) đến cửa hàng (`merchant`).
  - Tính bậc vào (`in_degree`), bậc ra (`out_degree`) và thành phần liên thông (nêu rõ nếu đồ thị gần như chỉ có một thành phần liên thông lớn).
- [ ] **Phân tích & Trực quan hóa mạng:**
  - So sánh đặc điểm các nút có liên quan đến gian lận với các nút giao dịch bình thường.
  - Vẽ một phần mạng tiêu biểu ra `outputs/figures/graph_*.png`.
- [ ] **Trích xuất đặc trưng đồ thị chống rò rỉ:**
  - Đặc trưng đồ thị **chỉ tính từ dữ liệu quá khứ** (tập `train` / trước thời điểm đang xét, tuyệt đối không dùng nhãn hoặc cạnh tương lai).
  - Xuất `outputs/tables/graph_features.parquet`.
  - Phối hợp với **Tạ Huy Hoàng (TV4)** lập bảng so sánh hiệu năng mô hình **trước và sau** khi thêm đặc trưng đồ thị.

---

## Sản phẩm bàn giao & Tiêu chí nghiệm thu

| Hạng mục | Đường dẫn sản phẩm | Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| Đồ thị & Đặc trưng mạng | `src/07_graph.py`, `outputs/figures/graph_*.png`, `outputs/tables/graph_features.parquet` | Không dùng dữ liệu tương lai; có bảng so sánh mô hình trước/sau khi thêm đặc trưng đồ thị |
| Hạ tầng & Demo | `src/utils.py`, `app/streamlit_app.py`, `README.md`, `requirements.txt` | Cài đặt và chạy demo không lỗi |
| Báo cáo & Slide | `report/bao_cao.docx`, `report/bao_cao.pdf`, `report/slide.pptx` | Mọi số liệu truy vết được về `outputs/`; phần chưa chạy phải đánh dấu rõ |

## Chuẩn bị vấn đáp (gợi ý)
1. Vì sao đồ thị thẻ–cửa hàng phải dựng trên quá khứ/train thay vì toàn bộ tập dữ liệu?
2. Ý nghĩa của bậc vào, bậc ra và thành phần liên thông khi phát hiện gian lận?
3. Việc thêm đặc trưng đồ thị cải thiện (hoặc ảnh hưởng) thế nào tới PR-AUC và Recall?
