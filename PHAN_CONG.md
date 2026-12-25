# Phân công công việc (4 thành viên)
Hai báo cáo tiến độ nộp cuối tuần 2 và tuần 3.

## Thành viên 1: Nhóm trưởng: đồ thị và tổng hợp
Họ tên: Ngô Văn Thắng

### do-thi (tuần 3) — agent `do-thi`
- [ ] Đồ thị có hướng từ thẻ đến cửa hàng bằng NetworkX
- [ ] Bậc vào, bậc ra, thành phần liên thông (nêu rõ nếu gần như chỉ có một thành phần)
- [ ] So sánh nút liên quan gian lận với nút thường; vẽ một phần mạng
- [ ] Đặc trưng đồ thị chỉ tính từ quá khứ; so sánh mô hình có và không có chúng

**Sản phẩm:** src/07_graph.py, outputs/figures/graph_*.png, outputs/tables/graph_features.parquet  
**Nghiệm thu:** Có bảng so sánh trước/sau khi thêm đặc trưng đồ thị

### bao-cao (tuần 1 và 4) — agent `bao-cao`
- [ ] Tuần 1: bài toán, ít nhất 3 câu hỏi, CRISP-DM, kế hoạch, bảng rủi ro
- [ ] Báo cáo 20-30 trang theo cấu trúc đề; slide 10-12
- [ ] README, requirements.txt, demo chạy được, khai báo công cụ AI
- [ ] Nhật ký tiến độ và đóng góp chỉ ghi theo thông tin thành viên cung cấp

**Sản phẩm:** report/bao_cao.docx và .pdf, report/slide.pptx, README.md  
**Nghiệm thu:** Mọi số liệu truy được về outputs/; phần thiếu được đánh dấu

## Thành viên 2: Dữ liệu và đặc trưng
Họ tên: Đặng Trần Hà

### tien-xu-ly (tuần 1-2) — agent `tien-xu-ly`
- [ ] Lập từ điển dữ liệu, phân loại thang đo, thống kê mô tả
- [ ] Kiểm tra thiếu, trùng lặp, ngoại lai (IQR), giá trị vô lý; báo số liệu trước và sau
- [ ] Không tự xóa ngoại lai số tiền vì có thể là gian lận
- [ ] Lưu dữ liệu sạch dạng Parquet

**Sản phẩm:** src/01_clean.py, data/clean/{train,test}.parquet, outputs/tables/data_dictionary.csv  
**Nghiệm thu:** Chạy lại từ dữ liệu gốc không lỗi; bảng trước/sau khớp số dòng

### dac-trung (tuần 2) — agent `dac-trung`
- [ ] Giờ, thứ, tuổi chủ thẻ, log số tiền, khoảng cách chủ thẻ - cửa hàng
- [ ] Theo từng thẻ: số giao dịch và tổng tiền trong 1h/24h trước, tỷ lệ so với trung bình quá khứ
- [ ] Mã hóa, chuẩn hóa, chọn thuộc tính hoặc PCA
- [ ] Viết hàm class weight, undersampling, SMOTE chỉ áp dụng cho train

**Sản phẩm:** src/02_features.py, data/clean/{train,val,test}_feat.parquet  
**Nghiệm thu:** Có kiểm thử chứng minh đặc trưng không dùng dữ liệu tương lai

## Thành viên 3: Trực quan hóa và luật kết hợp
Họ tên: Nguyễn Ngọc Bình

### truc-quan-hoa (tuần 2 và 4) — agent `truc-quan-hoa`
- [ ] Ít nhất 8 biểu đồ, 4 loại: phân bố, quan hệ, theo nhóm/thời gian, kết quả mô hình
- [ ] Mỗi hình có tiêu đề, nhãn trục, đơn vị, chú giải
- [ ] Viết 1-2 câu nhận xét dựa trên số liệu thật

**Sản phẩm:** src/03_plots.py, outputs/figures/*.png, report/nhan_xet_bieu_do.md  
**Nghiệm thu:** Đủ số lượng, đủ loại, mỗi hình trả lời một câu hỏi

### luat-ket-hop (tuần 2) — agent `luat-ket-hop`
- [ ] Rời rạc hóa số tiền, khung giờ, nhóm tuổi, danh mục
- [ ] Chạy FP-growth hoặc Apriori; ngưỡng support thấp vì gian lận hiếm
- [ ] Lọc luật có vế phải là gian lận, xếp theo lift; diễn giải ít nhất 5 luật
- [ ] Ma trận tương quan

**Sản phẩm:** src/04_rules.py, outputs/tables/rules.csv, outputs/figures/rules_*.png  
**Nghiệm thu:** Luật có support, confidence, lift; chỉ tính trên train

## Thành viên 4: Mô hình và đánh giá
Họ tên: Tạ Huy Hoàng

### phan-lop (tuần 3) — agent `phan-lop`
- [ ] Logistic Regression, Cây quyết định, Random Forest; mốc cơ sở là luật ngưỡng số tiền chọn trên train
- [ ] So sánh có và không xử lý mất cân bằng; tinh chỉnh tham số theo thời gian
- [ ] Phần nâng cao: XGBoost, Isolation Forest hoặc Autoencoder
- [ ] Chọn ngưỡng trên validation; SHAP cho mô hình tốt nhất

**Sản phẩm:** src/05_models.py, outputs/models/, outputs/tables/predictions.parquet, tuning.csv  
**Nghiệm thu:** Không dùng test để chọn mô hình hay ngưỡng

### danh-gia-kiem-thu (tuần 3) — agent `danh-gia-kiem-thu`
- [ ] Precision, recall, F1, ma trận nhầm lẫn, ROC-AUC, PR-AUC
- [ ] Bảng ca kiểm thử: dữ liệu, mong đợi, thực tế, nhận xét
- [ ] Phân tích ca bỏ sót và cảnh báo nhầm; đề xuất điều chỉnh, giao lại cho phan-lop thử trên validation
- [ ] Rà rò rỉ dữ liệu; chỉ báo lỗi, không tự sửa mã của người khác

**Sản phẩm:** src/06_eval.py, outputs/tables/metrics.csv, test_cases.csv, report/phan_tich_loi.md  
**Nghiệm thu:** Số liệu chạy lại ra giống nhau
