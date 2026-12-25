# Đồ án: Phát hiện giao dịch gian lận thẻ tín dụng
Dùng chung cho 2 môn: Phân tích và trực quan hóa dữ liệu (004759), Học máy nâng cao.

## Dữ liệu
Kaggle "Credit Card Transactions Fraud Detection" (Sparkov, dữ liệu MÔ PHỎNG):
data/raw/fraudTrain.csv, data/raw/fraudTest.csv. Nhãn: is_fraud.

## Quy tắc chung (mọi agent)
- Kiểm tra tên cột thực tế trước khi viết mã.
- Chia theo thời gian: fraudTrain = train + validation (phần cuối), fraudTest = test.
- Đặc trưng chỉ dùng giao dịch TRƯỚC giao dịch đang xét; không dùng nhãn tương lai.
- Fit scaler/encoder và lấy mẫu lại chỉ trên train.
- Không dùng tên, địa chỉ, trans_num làm đặc trưng.
- Công cụ: Python, NumPy, Pandas, Matplotlib, scikit-learn, mlxtend, NetworkX. Thư viện khác (XGBoost, SHAP, PyTorch) chỉ dùng cho phần Học máy nâng cao.
- random_state=42. Mọi số liệu, hình phải sinh từ mã.
- Không bịa kết quả. Chưa chạy được thì ghi rõ là chưa chạy.
- Giải thích mã bằng tiếng Việt để người phụ trách trả lời được vấn đáp.

## Thư mục
src/ (mã), data/clean/, outputs/figures/, outputs/tables/, outputs/models/, report/
