# Hợp đồng client dữ liệu thật W05-B3

## Ranh giới dữ liệu

B3 chỉ nạp `X.npy`, `y.npy`, `report.json` và `metadata.csv` đã chia sẵn bởi B1. `metadata.csv` không đi vào tensor model; `timestamp` và `source_file` chỉ được chuyển sang A2 để tạo các temporal feature causal 23f/22f. B3 kiểm tra `rows`, `X_shape`, `y_shape`, dtype, tính hữu hạn, profile, feature order, mapping nhãn và miền nhãn trước khi train.

Không dùng `test` trong local fit hoặc lựa chọn checkpoint. Report phân biệt `num_samples`/`unique_samples_trained` (thực tế đã học) và `partition_size` (toàn partition), đặc biệt khi `max_train_batches` được bật.

## Contract model và weight exchange

Bridge A2 PR #42 load checkpoint W5-A2 bằng `verify_checkpoint(..., require_frozen=True)`. Meta checkpoint phải là `b2_baseline_a_23` hoặc `b2_baseline_b_22`, chứa `scaler_stats`, 5 classes, class order `normal,dos,fuzzy,gear,rpm` và state dict hợp lệ. `transform_18f_stream_to_profile()` tạo/scale tensor theo checkpoint. Model trả logits float32; softmax chỉ dùng để tính accuracy.

Bridge tạo G3 từ C2, encode/decode qua C3, gọi `reorder_state_dict_for_model()`, local fit với `n_k` thực tế, rồi tạo G4 với `compute_state_dict_sha256()`. Sau encode/decode C3 lần nữa và reorder key, bridge gọi `FLServer.submit_update()` rồi `finalize_round()`. Mọi state_dict là CPU contiguous float32; lỗi key, shape, dtype hoặc hash bị C2 từ chối.

## Scaling và quyết định pending

B1 bàn giao tensor 18f chưa chuẩn hóa. B3 không fit local scaler: chỉ bridge A2 áp `scaler_stats` train-only đóng trong checkpoint W5-A2. Chính sách scaling/profile/model cuối cùng và DEC-003 vẫn pending approval.
