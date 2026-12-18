# Hợp đồng FL client prototype W04-B3

Client chỉ nhận tensor local đã được C1/C2 tạo sau global split. Client không đọc raw CAN data, không tự chia lại val/test và không oversample.

## Local training API

`LocalSoftmaxClient.fit(parameters, config)` trả weights mới, `num_examples` và metrics tối thiểu: `loss`, `accuracy`, `client_id`, `model_version`. `evaluate(parameters, config)` trả loss, số mẫu và metrics cùng contract. Parameters luôn có hai mảng `float32`: `W(d,C)` và `b(C,)`.

Trước mọi lần fit/evaluate, client từ chối X/y không đúng dtype, shape, nhãn, NaN/Inf hoặc weights không đúng shape/dtype. Mục đích là chặn client có interface khác trước FedAvg.

## Flower adapter

`flower_adapter.py` chỉ là adapter optional từ Flower `NumPyClient` sang local core. Nó không khởi động server hay tự suy diễn model/checkpoint. Nếu `flwr` chưa cài, adapter báo lỗi hướng dẫn cài dependency; local core và unit test không phụ thuộc Flower.

## Partition B1

B1 lưu index key `int64 = (source_id << 32) | source_line`, không lưu payload. Prototype cung cấp `decode_partition_keys()` để kiểm định key. Việc materialize indices thành tensor local phải do pipeline được phê duyệt; không tự coi source file là client. K=5 và các scenario IID/Non-IID của B1 là giả định mô phỏng pending DEC-004.

## Pending

DEC-002/003/004/008, profile feature/normalization và model interface/checkpoint chính thức chưa chốt. Vì vậy model linear, `d=18`, binary labels và seed 42 trong artifact này là cấu hình demo có version, không phải lựa chọn kiến trúc chính thức.
