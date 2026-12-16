# Hợp đồng client dữ liệu thật W05-B3

## Ranh giới dữ liệu

B3 chỉ nạp `X.npy`, `y.npy` và `report.json` đã chia sẵn bởi B1. `metadata.csv` không được đưa vào tensor hoặc dùng làm feature. B3 kiểm tra `rows`, `X_shape`, `y_shape`, dtype, tính hữu hạn, profile, feature order, mapping nhãn và miền nhãn trước khi train.

Validation dùng chung B1 `val`; không dùng `test` trong local fit hoặc lựa chọn checkpoint. Report phân biệt `processed_examples` (thực tế đã xử lý) và `partition_examples` (toàn partition).

## Contract model và weight exchange

Model được load bằng `verify_checkpoint(..., require_frozen=True)` của A. Meta checkpoint phải là `hcrl_frame_18`, 18 features, 5 classes, class order `normal,dos,fuzzy,gear,rpm` và state dict hợp lệ. Model trả logits float32; softmax chỉ dùng để tính accuracy.

`get_parameters()` xuất tensors CPU contiguous float32 theo thứ tự state dict. `set_parameters()` từ chối sai số lượng, shape, dtype hoặc NaN/Inf. Payload `fit` gồm parameters mới, `num_examples` và metrics; weight hash được tính theo canonical A serialization để C2/C3 đối chiếu.

Vì MLP chứa dropout, client gọi `torch.manual_seed(seed)` trước mỗi `fit`; seed nằm trong fit metrics và report để tái tạo post-fit weight hash.

`flower_adapter.py` bọc cùng `TorchLocalClient` thành Flower `NumPyClient`: `fit()` nhận global parameters, train local và trả parameters/`num_examples`/metrics; `evaluate()` dùng validation partition chung. Nếu thiếu `flwr`, hàm tạo adapter dừng với lỗi dependency tường minh.

## Scaling và quyết định pending

B1 bàn giao tensor chưa chuẩn hóa. A1 ghi profile 18f/checkpoint W04 là legacy và không được tự áp scaler W05; B3 nạp raw numeric tensor nguyên trạng. Không fit local scaler vì sẽ làm sai so sánh Non-IID và phá điều kiện checkpoint. Chính sách scaling chính thức, DEC-003 và profile/model cuối cùng vẫn pending approval.
