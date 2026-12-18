# Rà soát tensor và dataloader — W03 B3

Export mặc định C2 W02 dùng `hcrl_frame_18`: `X` có dtype float32 và shape `(18, 18)`; `y` có dtype int64 và shape `(18,)`; batch size 8 tạo ba batch `(8, 8, 2)`. Thứ tự feature là `can_id_int`, `dlc`, `data_0..data_7` và `payload_mask_0..payload_mask_7`. Nhãn nhị phân ánh xạ normal thành 0 và attack thành 1. Report xác nhận label/metadata bị loại khỏi `X`.

Script review kiểm tra trực tiếp `.npy`, `metadata.csv`, `report.json` và mọi batch file; xác minh việc nối batch tái dựng đúng `X`/`y`, `mapped_label` metadata khớp `y`, giá trị hữu hạn và observation identity `(source_file, source_line)` không trùng trong sample smoke test.

Artifact C2 phù hợp làm **đầu vào smoke test cho interface/dataloader**. Nó chưa đủ cơ sở để tuyên bố sẵn sàng partition: chỉ có 18 bản ghi stratified, chưa có train/validation/test assignment được phê duyệt, chưa có scaler fit trên train và không được dùng để xác nhận chất lượng temporal hoặc hiệu năng mô hình.

`hcrl_frame_18` vẫn là đề xuất của A2. Baseline-A/B có feature temporal vẫn pending; các profile này cần chronology và reset tại split boundary, nên B3 không phê duyệt chúng dựa trên sample stratified.
