# W08 C2 - Hook xác minh FL và mô hình lỗi khi xảy ra sai lệch

- **Task:** SGOD-P3-W08-C2
- **Requirement:** REQ-07 / REQ-08 / REQ-09 (xác minh và xử lý tính toàn vẹn)
- **Người phụ trách:** C2
- **Phạm vi:** Xác định hook xác minh FL hiện có và xây dựng mô hình lỗi khi xảy ra sai lệch.
- **Trạng thái:** Rà soát triển khai và tài liệu hóa mô hình lỗi.

## 1. Mục tiêu

Tài liệu này xác định vị trí xác minh các bản cập nhật từ client trong FL Server hiện tại của C2, đồng thời mô tả cách phân loại các trường hợp sai lệch về tính toàn vẹn, metadata, tính mới (freshness) và quá trình truyền tải dữ liệu.

Tài liệu phân biệt rõ:
- Hành vi hiện có trong C2 runtime.
- Các yêu cầu theo hợp đồng của A1/B1/B3.
- Những khoảng trống tích hợp chưa được triển khai trong luồng xử lý C2 đã rà soát.

Nhiệm vụ này không triển khai blockchain, không thay đổi thuật toán của A/B và không khẳng định các cơ chế kiểm tra từ hợp đồng bên ngoài đã được tích hợp vào C2.

## 2. Hook xác minh hiện có trong C2

### 2.1. Hook xác minh chính

Hook xác minh chính của C2 nằm tại:

- **File:** `src/fl/validation.py`
- **Class:** `UpdateValidator`
- **Method:** `UpdateValidator.validate(update)`

Method này kiểm tra `ClientUpdatePackage` được gửi từ client trước khi server chấp nhận bản cập nhật.

Theo phần triển khai đã rà soát, method thực hiện các kiểm tra:
- Kiểu package và các trường bắt buộc theo contract.
- Task, round, định danh model, phiên bản model và model signature.
- Định danh client, update ID, nonce và số lượng mẫu dữ liệu.
- Cấu trúc state-dict, keys, kiểu tensor, shapes, dtypes, devices và các giá trị hữu hạn.
- Hash của state-dict theo định dạng chuẩn bằng cách tính lại `compute_state_dict_sha256(state)`.
- Kiểm tra client gửi bản cập nhật trùng lặp trong round hiện tại.

Khi hash chuẩn không khớp, hệ thống phát sinh lỗi:

`UpdateValidationError("WEIGHTS_HASH_MISMATCH")`

Khi phát hiện định danh `(task_id, round_id, client_id)` đã được gửi trước đó, hệ thống phát sinh lỗi:

`UpdateValidationError("DUPLICATE_CLIENT_UPDATE")`

Trong quá trình chạy `validate()`, validator không thay đổi tập hợp các client đã được chấp nhận.

### 2.2. Hook chấp nhận bản cập nhật

Hook xử lý việc chấp nhận bản cập nhật ở phía server nằm tại:

- **File:** `src/fl/server.py`
- **Class:** `FLServer`
- **Method:** `FLServer.accept_update(update)`

Luồng xử lý đã rà soát:

1. Từ chối bản cập nhật nếu server đã dừng.
2. Từ chối bản cập nhật nếu round hiện tại chưa hoạt động.
3. Gọi `validator.validate(update)` để kiểm tra dữ liệu.
4. Chỉ gọi `validator.mark_accepted(update)` sau khi xác minh thành công.
5. Thêm bản cập nhật vào `accepted_updates`.

Các ngoại lệ xác minh được `accept_update()` bắt sẽ được ghi vào `rejected_updates`, kèm theo client ID và lý do từ chối.

Method trả về:
- `False` nếu bản cập nhật bị từ chối.
- `True` nếu bản cập nhật được chấp nhận.

## 3. Mô hình lỗi

### 3.1. Các lỗi đã được triển khai trong luồng C2 đã rà soát

| Lỗi | Vị trí phát hiện | Hành vi hiện tại |
|---|---|---|
| `INVALID_PACKAGE_TYPE` | UpdateValidator | Từ chối package |
| Lỗi kiểm tra contract/trường dữ liệu | UpdateValidator | Từ chối bản cập nhật |
| `NON_FINITE_TENSOR:<key>` | UpdateValidator | Từ chối bản cập nhật |
| `WEIGHTS_HASH_MISMATCH` | UpdateValidator | Từ chối bản cập nhật |
| `DUPLICATE_CLIENT_UPDATE` | UpdateValidator | Từ chối bản cập nhật trùng lặp từ client |
| `SERVER_STOPPED` | FLServer.accept_update | Từ chối bản cập nhật |
| `ROUND_NOT_ACTIVE` | FLServer.accept_update | Từ chối bản cập nhật |

Đối với các lỗi được `accept_update()` bắt, lý do xác minh cụ thể được giữ lại trong `rejected_updates`.

### 3.2. Lỗi toàn vẹn ở tầng truyền tải

Luồng xử lý dữ liệu truyền tải nằm tại:

- **File:** `src/fl/transport.py`
- **Method:** `decode_client_update(envelope)`
- **Bộ giải mã:** `src/federated/serialization.py::deserialize_weights(payload)`

Serializer kiểm tra cấu trúc payload nhị phân và SHA-256 checksum trên dữ liệu đã tuần tự hóa, bao gồm độ dài metadata, metadata JSON và các byte dữ liệu tensor.

Khi checksum không khớp, hệ thống phát sinh `SerializationError`. Các trường hợp payload sai định dạng hoặc không được hỗ trợ cũng có thể phát sinh ngoại lệ này.

**Ranh giới quan trọng trong triển khai hiện tại:**

- `SerializationError` kế thừa trực tiếp từ `Exception`.
- `decode_client_update()` gọi `deserialize_weights()` trước khi tạo `ClientUpdatePackage`.
- `FLServer.accept_update()` bắt các ngoại lệ `UpdateValidationError`, `TypeError` và `ValueError`, nhưng không bắt `SerializationError`.

Do đó, lỗi giải mã hoặc checksum xảy ra trước khi bản cập nhật được chuyển đến `accept_update()`. Trong các method transport và server đã rà soát, chưa thấy lỗi này được ghi vào `FLServer.rejected_updates`.

Cần có một ranh giới xử lý tại tầng transport/orchestration để bắt và ghi log riêng các lỗi giải mã. Đây là khoảng trống tích hợp, không phải hành vi hiện có của C2 server.

### 3.3. Các yêu cầu về metadata và freshness theo contract B1

Contract metadata W08 B1 định nghĩa thêm các bước kiểm tra và mã kết quả, bao gồm:

- `INVALID_METADATA`
- `VERSION_MISMATCH`
- `ROUND_MISMATCH`
- `METADATA_MISMATCH`
- `DUPLICATE_UPDATE`
- `NONCE_REUSED`
- `NOT_FOUND`
- `INVALID`

B1 cung cấp hai hàm `check_submission()` và `verify_update()` sử dụng `MockLedger` lưu trữ dữ liệu trong bộ nhớ.

Các hàm này mô tả hành vi tham chiếu của B1. Chúng không chứng minh rằng cơ chế xác minh metadata ledger tương ứng đã được kết nối vào luồng `UpdateValidator` hoặc `FLServer.accept_update()` của C2 đã rà soát.

Hiện tại, C2 kiểm tra bản cập nhật trùng lặp dựa trên định danh `(task_id, round_id, client_id)`. Cơ chế này không tương đương với việc kiểm tra tính lặp an toàn theo update ID (update-ID idempotency) và kiểm tra tái sử dụng nonce của B1.

### 3.4. Các kịch bản payload theo B3

Contract B3 mô tả các kết quả kỳ vọng sau:

| Kịch bản | Kết quả kỳ vọng | Tầng xác minh |
|---|---|---|
| Payload nguyên vẹn | Pass | Kiểm tra tính toàn vẹn payload và weights |
| Tensor bị thay đổi nhưng vẫn giữ weights hash cũ | `WEIGHTS_HASH_MISMATCH` | Kiểm tra canonical state-dict hash của C2 |
| Các byte đã tuần tự hóa bị chỉnh sửa | `C3_PAYLOAD_CORRUPTED` / checksum failure | Ranh giới serialization/decode |
| Metadata bị thay đổi sau khi metadata hash đã được cố định | `METADATA_MISMATCH` | Xác minh metadata |
| Weights độc hại được tính lại hash một cách nhất quán | `PASS_INTEGRITY_ONLY` | Kiểm tra toàn vẹn thành công nhưng chưa xác định được tính an toàn về mặt ngữ nghĩa |

Các nhãn kết quả của B3 là kết quả kỳ vọng theo các kịch bản trong contract. Không được trình bày chúng như mã lỗi runtime của C2 nếu chưa có triển khai và kiểm thử xác nhận.

## 4. Hành vi xử lý lỗi và khôi phục Round

Theo phần triển khai `FLServer` đã rà soát, hệ thống xử lý lỗi ở cấp round như sau:

- Chỉ các bản cập nhật đã được chấp nhận mới được đưa vào quá trình aggregation.
- Nếu số lượng bản cập nhật được chấp nhận nhỏ hơn `min_fit_clients`, round sẽ thất bại.
- Nếu aggregation thất bại, weights của global model trước đó được giữ nguyên.
- Các round thất bại làm tăng bộ đếm số lần thất bại.
- Server dừng khi `consecutive_failed_rounds` đạt `max_failed_rounds`.
- Giá trị mặc định của `max_failed_rounds` là 3.
- Server đã dừng sẽ từ chối các bản cập nhật tiếp theo với lỗi `SERVER_STOPPED`.

Một bản cập nhật bị từ chối từ một client không tự động khiến server dừng. Mức độ ảnh hưởng phụ thuộc vào việc số lượng bản cập nhật hợp lệ còn lại có đủ để hoàn thành round hay không.

## 5. Phải phân biệt các miền hash

Các contract và mã nguồn đã rà soát sử dụng nhiều loại hash khác nhau cho các mục đích riêng:

| Loại hash | Mục đích |
|---|---|
| Serialized payload checksum | Phát hiện dữ liệu bị hỏng hoặc bị chỉnh sửa trong biểu diễn byte đã tuần tự hóa |
| `weights_sha256` | Xác minh nội dung state-dict chuẩn của model |
| `metadata_hash` | Xác minh nội dung metadata chuẩn |
| Checkpoint SHA-256 | Xác minh các byte của file checkpoint |

Các giá trị này không thể thay thế cho nhau.

Checksum payload hợp lệ không thay thế bước kiểm tra state-dict hash của C2. Tương tự, state-dict hash hợp lệ không chứng minh bản cập nhật model là lành tính.

## 6. Ranh giới bảo mật

Việc xác minh hash thiết lập tính toàn vẹn của dữ liệu so với một tham chiếu đáng tin cậy. Tuy nhiên, nó không chứng minh model được gửi lên an toàn hoặc có ích.

Một client độc hại có thể chỉnh sửa weights rồi tính lại hash tương ứng. Bản cập nhật như vậy vẫn có thể vượt qua các bước kiểm tra toàn vẹn dù chứa dữ liệu bị đầu độc (poisoned).

Vì vậy:
- Phải xem xác minh tính toàn vẹn và kiểm tra chất lượng/độ bền vững của model là hai cơ chế kiểm soát riêng biệt.
- Không được diễn giải hash hợp lệ là bằng chứng cho thấy client trung thực.
- Không được khẳng định các cơ chế xác thực, kiểm tra nonce duy nhất xuyên nhiều round, chống replay có lưu trữ bền vững và xác minh metadata ledger đã được triển khai trong C2 nếu chưa có bằng chứng từ mã nguồn.

## 7. Các khoảng trống đã xác định

Dựa trên các file C2 đã rà soát:

1. Transport decoder phát sinh `SerializationError` nhưng ngoại lệ này không được `FLServer.accept_update()` bắt.
2. Chưa thấy các method transport/server đã rà soát ghi lỗi giải mã vào `rejected_updates` của server.
3. Chưa thấy việc xác minh metadata hash và kiểm tra tái sử dụng nonce của B1 được tích hợp vào luồng xác minh C2.
4. Cơ chế phát hiện trùng lặp của C2 chỉ giới hạn trong `(task_id, round_id, client_id)`, không thay thế việc kiểm tra update ID và nonce nhằm chống replay của B1.
5. Weights hash khớp không bảo vệ hệ thống trước các bản cập nhật model độc hại hoặc bị đầu độc về mặt ngữ nghĩa.

Đây là các khoảng trống tích hợp được ghi nhận trong phạm vi rà soát. Điều này không có nghĩa các module không liên quan hoặc các tầng orchestration bên ngoài hoàn toàn không có cơ chế xử lý riêng.

## 8. Ranh giới tích hợp C2 được đề xuất

Đối với việc tích hợp trong tương lai, trình tự xác minh được đề xuất như sau:

1. Giải mã transport envelope đầu vào và kiểm tra payload checksum.
2. Xác minh metadata và freshness theo contract B1 đã được thống nhất.
3. Tạo `ClientUpdatePackage`.
4. Chạy `UpdateValidator.validate()` của C2 để xác minh contract của state-dict và canonical weights hash.
5. Chỉ ghi nhận chấp nhận sau khi tất cả các bước kiểm tra bắt buộc thành công.
6. Chỉ thực hiện aggregation trên các bản cập nhật đã được chấp nhận.
7. Ghi audit các lỗi kèm theo tầng xác minh, mã lý do, task, round và định danh client/update nếu có.

Quá trình tích hợp phải duy trì sự phân biệt giữa lỗi transport, lỗi metadata và lỗi xác minh state-dict của C2.

## 9. Các bằng chứng đã rà soát

- `src/fl/validation.py`
  - `UpdateValidator.validate()`
  - `UpdateValidator.mark_accepted()`
- `src/fl/server.py`
  - `FLServer.accept_update()`
  - `FLServer.finalize_round()`
  - Bộ đếm lỗi round và `rejected_updates`
- `src/fl/transport.py`
  - `decode_client_update()`
- `src/federated/serialization.py`
  - `SerializationError`
  - `deserialize_weights()`
- Mô hình đe dọa W08 A1:
  - `reports/a1/week08/A1_W08_Weights_Threat_Model.md`
- Triển khai metadata W08 B1:
  - `src/w08_b1/hash_metadata.py`
- Contract payload W08 B3:
  - `docs/w08_b3/w08_b3_client_payload_hash_contract.md`

## 10. Kết luận

Hook xác minh chính của C2 là `UpdateValidator.validate()`, được gọi bởi `FLServer.accept_update()` trước khi một bản cập nhật được chấp nhận để đưa vào quá trình aggregation.

C2 hiện đã xác minh canonical state-dict hash và từ chối các bản cập nhật trùng lặp từ cùng client trong một round. Serializer ở tầng transport thực hiện kiểm tra tính toàn vẹn payload riêng biệt.

Tuy nhiên, các lỗi giải mã ở tầng transport chưa được xử lý bởi method tiếp nhận bản cập nhật của server đã rà soát. Đồng thời, chưa thấy cơ chế xác minh metadata/nonce của B1 được tích hợp vào luồng C2 này.

Tài liệu này ghi nhận ranh giới triển khai hiện tại và mô hình lỗi khi xảy ra sai lệch, đồng thời không xem các đề xuất trong contract bên ngoài là chức năng C2 đã hoàn thành.