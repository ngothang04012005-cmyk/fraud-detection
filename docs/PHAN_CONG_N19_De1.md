# Hồ sơ phân công, Truy vết số liệu & Tự kiểm tra — `HMNC_BCCD_N19_De1`

- **Học phần:** Học máy nâng cao (`004295`) — 3 tín chỉ  
- **Mã nhóm:** `G = 19` (`N19`) · **Hạt giống bắt buộc:** `SEED = 2026 + 19 = 2045`  
- **Đề tài:** Đề 1 — Phát hiện giao dịch gian lận thẻ tín dụng *(ULB Credit Card Fraud Detection)*

---

## 1. Phụ lục B (Báo cáo) — Bảng phân công và tỉ lệ đóng góp (theo Phụ lục 3a)

> Khi nộp báo cáo cuối, bảng này có chữ ký xác nhận của cả 4 thành viên; tổng tỉ lệ đóng góp bằng **100%**.

| STT | Họ và tên | Mã SV | Nhiệm vụ chính (mục báo cáo, tệp mã) | Đóng góp (%) | Ký tên |
| :---: | :--- | :---: | :--- | :---: | :---: |
| 1 | **Ngô Văn Thắng** | `[TODO]` | Nhóm trưởng; B1 (bài toán, EDA, chia 60/20/20), B6 (đặc trưng mới, tự viết PCA & LDA), B10 (`run_all.py`, `README.md`, ghép báo cáo & slide) — `src/data_prep.py`, `src/features.py`, `run_all.py` | `[TODO]` | `[ ]` |
| 2 | **Đặng Trần Hà** | `[TODO]` | B3 (tự viết GD, SGD, mini-batch, momentum, Adam/Nesterov, kiểm tra gradient, đối chứng sklearn), B4 (tự viết PLA, Pocket, kiểm tra khả tách `linprog`, vùng quyết định) — `src/optim_linear.py`, `src/perceptron.py` | `[TODO]` | `[ ]` |
| 3 | **Nguyễn Ngọc Bình** | `[TODO]` | EDA bổ sung (`notebooks/eda.ipynb`), B5 (tự viết MLP lan truyền thuận/ngược `BP1–BP4`, kiểm tra gradient $\ge 2$ kiến trúc, khởi tạo & chính quy hóa, đối chứng `MLPClassifier`) — `src/mlp.py`, `notebooks/eda.ipynb` | `[TODO]` | `[ ]` |
| 4 | **Tạ Huy Hoàng** | `[TODO]` | B7 (tính tay Phụ lục A theo `SEED=2045`: B7.1–B7.3), B8 (`R1–R4`: đánh giá mất cân bằng, ngưỡng chi phí, hiệu chỉnh Dal Pozzolo, phát hiện bất thường PCA), B9 (bảng test + bootstrap 95%, phân tích $\ge 10$ mẫu sai) — `src/evaluate.py`, `src/hand_calc.py` | `[TODO]` | `[ ]` |
| **Tổng** | | | | **100%** | |

---

## 2. Phụ lục C (Báo cáo) — Mẫu khai báo sử dụng công cụ AI (theo Phụ lục 3b)

> Nhóm cam kết khai báo trung thực; **không** dùng AI sinh nguyên đoạn báo cáo hoặc sinh mã cho phần tự cài đặt (Mục 2.4) khi chưa hiểu; mọi thành viên hiểu và giải thích được toàn bộ báo cáo và mã nguồn nộp kèm.

| STT | Công cụ (tên, phiên bản) | Mục đích sử dụng | Phần báo cáo hoặc tệp mã liên quan | Nội dung yêu cầu chính (tóm tắt) | Người dùng |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 1 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| 2 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |
| 3 | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` | `[TODO]` |

---

## 3. Phụ lục D (Báo cáo) — Bảng truy vết số liệu (Hướng dẫn chạy mã)

| Hình / Bảng trong báo cáo | Tệp xuất ra (`results/`) | Tệp mã & hàm tạo | Trạng thái |
| :--- | :--- | :--- | :--- |
| Hình 1.1–1.4 & Bảng 1.1 (EDA, chia tập 60/20/20) | `results/figures/fig_1_*.png`, `results/tables/table_1_1_*.csv` | `src/data_prep.py` | Chưa chạy |
| Bảng 3.1–3.3 & Hình 3.x (Fisher, >=5 đặc trưng, PCA, LDA) | `results/figures/fig_3_*.png`, `results/tables/table_3_*.csv` | `src/features.py` | Chưa chạy |
| Hình 4.1–4.4 & Bảng 4.x (GD/SGD/Momentum, PLA/Pocket) | `results/figures/fig_4_*.png`, `results/tables/table_4_*.csv` | `src/optim_linear.py`, `src/perceptron.py` | Chưa chạy |
| Hình 5.1–5.3 & Bảng 5.x (MLP, Grad Check, Early Stopping) | `results/figures/fig_5_*.png`, `results/tables/table_5_*.csv` | `src/mlp.py` | Chưa chạy |
| Hình 6.1–6.4 & Bảng 6.x (R1–R4, Bootstrap 95%, Lỗi) | `results/figures/fig_6_*.png`, `results/tables/table_6_*.csv` | `src/evaluate.py` | Chưa chạy |
| Phụ lục A (Đối chiếu tính tay B7.1–B7.3, sai khác <= $10^{-4}$) | `results/tables/appendix_a_hand_calc.csv` | `src/hand_calc.py` | Chưa chạy |

---

## 4. Danh mục tự kiểm tra trước khi nộp (Phụ lục 5 của đề bài `004295`)

- [ ] Dùng đúng bộ dữ liệu ULB (`data_id=1597`); `README.md` ghi ngày tải, kích thước và SHA-256.
- [ ] `SEED = 2026 + 19 = 2045` được dùng ở mọi bước ngẫu nhiên.
- [ ] Tập kiểm tra (`test`, 20% cuối theo `Time`) chỉ dùng một lần ở cuối; không có bản ghi trùng lặp nằm ở hai tập.
- [ ] Chuẩn hóa, mã hóa, PCA, LDA, chọn đặc trưng và lấy mẫu lại chỉ khớp trên tập huấn luyện.
- [ ] Có đủ phần tự cài đặt bằng NumPy thuần: GD, SGD, mini-batch, momentum; PLA, Pocket; MLP (forward, backward, kiểm tra gradient); PCA; LDA.
- [ ] Kiểm tra gradient đạt sai số tương đối không quá $10^{-6}$ cho mô hình tuyến tính và cho MLP ($\ge 2$ kiến trúc).
- [ ] Đủ thí nghiệm: tốc độ học ($\ge 4$ mức $\eta$), chuẩn hóa, kiến trúc ($\ge 3$), khởi tạo, bộ tối ưu, chính quy hóa.
- [ ] Có ít nhất 5 đặc trưng mới kèm bảng công thức – ý nghĩa – Fisher trước và sau.
- [ ] Có bảng tổng hợp trên tập kiểm tra kèm mô hình cơ sở và khoảng tin cậy bootstrap 95% ($\ge 1.000$ lần).
- [ ] Đã làm đủ `R1–R4` của Đề 1 và trả lời đủ 4 câu hỏi nghiên cứu trong Kết luận.
- [ ] Phụ lục A có đủ 3 phần tính tay `B7.1–B7.3`, sai khác với kết quả mã không quá $10^{-4}$.
- [ ] Phần thân báo cáo dài `25–35` trang; hình, bảng, công thức đánh số theo chương; đủ trích dẫn `[1]`, `[2]`, `[3]`, `[4]`.
- [ ] Phụ lục D có bảng truy vết số liệu đầy đủ; mã chạy lại trọn bộ bằng `python run_all.py --seed 2045` $\le 60$ phút.
- [ ] Phụ lục B có chữ ký; Phụ lục C khai báo AI đầy đủ; tên tệp `HMNC_BCCD_N19_De1` đúng quy định; kho GitHub chế độ Private có mời giảng viên.
