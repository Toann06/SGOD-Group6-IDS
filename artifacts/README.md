# Thư mục Artifacts Tiền xử lý (`artifacts/`)

Thư mục này lưu các preprocessing artifacts được sinh khi chạy pipeline:
- `*.joblib`: Đối tượng `IDSPreprocessingPipeline` đã fit trên tập **training** (chứa scaler, label mapper, config).
- `*.meta.json`: Metadata phiên bản hóa (`schema_version`, `feature_order`, `n_features`, `task_mode`, `num_classes`, `label_mapping`, `scaler_type`, `created_at_utc`) dùng để kiểm tra tương thích trước khi inference hoặc tích hợp FL.

**Cảnh báo**: Nếu `artifacts/` chứa artifact sinh từ `mock_data.py`, không sử dụng artifact đó cho mô hình thực nghiệm chính thức khi chưa fit lại trên dữ liệu thật của Nhóm B.
