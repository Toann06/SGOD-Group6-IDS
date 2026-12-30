# SGOD – ĐẶC TẢ HỢP ĐỒNG HASH VÀ BLOCKCHAIN

**Tên tài liệu:** `hash_contract.md`  
**Dự án:** Xây dựng hệ thống phát hiện xâm nhập bằng học liên kết và kiểm chứng tính toàn vẹn dữ liệu bằng Blockchain trong mạng điều khiển phân tán  
**Nhóm phụ trách:** C3 – Hash và Blockchain  
**Phiên bản:** Draft v0.2  
**Trạng thái:** Bản đề xuất cập nhật – Chờ xem xét  
**Ngày:** 04/12/2026

---

## Lịch sử phiên bản

| Phiên bản | Ngày | Nội dung thay đổi |
|---|---|---|
| Draft v0.1 | 16/11/2026 | Đề xuất cơ chế SHA-256, tuần tự hóa dữ liệu, metadata và quy trình kiểm chứng Hash. |
| Draft v0.2 | 04/12/2026 | Bổ sung `round_id`, `num_samples`, `nonce`; chuẩn hóa cấu trúc Model Update Metadata; phân chia dữ liệu On-chain/Off-chain; bổ sung quy tắc định danh, chống trùng lặp và kiểm chứng bản cập nhật. |

## 1. Mục đích

Tài liệu xác định đặc tả đề xuất cho cơ chế Hash và Blockchain nhằm kiểm chứng tính toàn vẹn của các bản cập nhật mô hình trong hệ thống Học liên kết (Federated Learning – FL) thuộc dự án SGOD.

Các mục tiêu chính:

- Xác định thuật toán Hash sử dụng để kiểm tra tính toàn vẹn của Model Update.
- Xây dựng yêu cầu tuần tự hóa dữ liệu (Serialization) nhằm đảm bảo kết quả Hash nhất quán.
- Xác định metadata cần thiết để định danh và theo dõi từng bản cập nhật mô hình.
- Chuẩn hóa cấu trúc Model Update Metadata phục vụ tích hợp với Blockchain.
- Phân chia các thông tin cần lưu trữ On-chain và Off-chain.
- Mô tả quy trình tạo Hash, ghi nhận Hash, truy xuất và kiểm chứng dữ liệu.
- Xác định quy tắc xử lý khi Hash không khớp hoặc metadata không hợp lệ.
- Bổ sung cơ chế phân biệt các bản cập nhật theo từng vòng huấn luyện FL.
- Xác định các giới hạn bảo mật của cơ chế Hash và Blockchain.

Thiết kế hướng đến việc giúp hệ thống xác định bản cập nhật mô hình nhận được có khớp với nội dung đã được ghi nhận trước đó hay không.

## 2. Phạm vi

Cơ chế Hash và Blockchain tập trung vào việc kiểm chứng tính toàn vẹn của các bản cập nhật mô hình trong quá trình Federated Learning, đặc biệt là trọng số mô hình (Model Weights) được truyền giữa các Client FL và máy chủ trung tâm.

Phạm vi bao gồm:

- Định danh tác vụ FL thông qua `task_id`.
- Định danh mô hình thông qua `model_id` và `model_version`.
- Định danh vòng huấn luyện thông qua `round_id`.
- Định danh Client tham gia gửi bản cập nhật.
- Định danh duy nhất từng Model Update.
- Tuần tự hóa trọng số mô hình theo một định dạng thống nhất.
- Tạo Hash bằng thuật toán SHA-256.
- Ghi nhận Hash và metadata trên Blockchain hoặc Blockchain mô phỏng.
- Truy xuất bản ghi Hash đã được ghi nhận.
- Kiểm tra tính toàn vẹn của Model Update.
- Kiểm tra tính nhất quán của metadata.
- Phát hiện bản cập nhật trùng lặp hoặc không thuộc vòng huấn luyện tương ứng.
- Lưu vết kết quả kiểm chứng phục vụ kiểm toán.

Tài liệu không tập trung vào việc tính Hash cho từng bản ghi CAN Bus riêng lẻ hoặc lưu trữ toàn bộ Dataset trên Blockchain.

Các metadata liên quan đến Dataset được sử dụng để tham chiếu phiên bản dữ liệu, Schema và quy tắc ánh xạ nhãn đã được sử dụng trong quá trình huấn luyện.

**Giới hạn phạm vi:** Đây là đặc tả hợp đồng dữ liệu Hash và Blockchain ở mức đề xuất. Việc lựa chọn nền tảng Blockchain, triển khai Smart Contract, chuẩn hóa tuần tự hóa trọng số mô hình và tích hợp trực tiếp với hệ thống FL cần được thống nhất ở các giai đoạn tiếp theo.

## 3. Thuật toán Hash

### 3.1. Thuật toán đề xuất

Thuật toán Hash được lựa chọn là **SHA-256 (Secure Hash Algorithm 256-bit)**.

SHA-256 tạo ra giá trị Hash có độ dài 256 bit, thường được biểu diễn dưới dạng chuỗi thập lục phân gồm 64 ký tự.

Thông tin cơ bản:

```text
Algorithm: SHA-256
Output length: 256 bits
Hexadecimal length: 64 characters
```

### 3.2. Lý do lựa chọn SHA-256

SHA-256 được lựa chọn vì:

- Tạo ra giá trị Hash có độ dài cố định.
- Có khả năng phát hiện sự thay đổi của dữ liệu đầu vào.
- Được hỗ trợ rộng rãi trong nhiều ngôn ngữ lập trình và thư viện.
- Phù hợp để kiểm tra dữ liệu có bị thay đổi so với phiên bản đã được ghi nhận hay không.
- Có thể sử dụng thống nhất giữa Client, Server và thành phần Blockchain.

### 3.3. Dữ liệu đầu vào để tạo Hash

Hash được tính dựa trên dữ liệu đã được tuần tự hóa, thay vì tính trực tiếp trên một đối tượng mô hình hoặc metadata chưa có định dạng thống nhất.

Đối với trọng số mô hình, quy trình tổng quát như sau:

```text
Model Weights
      |
      v
Deterministic Serialization
      |
      v
Serialized Model Bytes
      |
      v
SHA-256
      |
      v
weights_hash
```

Client và Server phải sử dụng cùng một quy tắc tuần tự hóa để đảm bảo cùng một nội dung dữ liệu tạo ra cùng một giá trị Hash.

### 3.4. Phân biệt các loại Hash

Hợp đồng đề xuất phân biệt các giá trị Hash theo mục đích sử dụng:

| Trường | Nội dung được Hash | Mục đích |
|---|---|---|
| `weights_hash` | Dữ liệu trọng số mô hình đã tuần tự hóa | Kiểm chứng tính toàn vẹn của Model Update |
| `metadata_hash` | Metadata đã chuẩn hóa và tuần tự hóa | Kiểm tra tính nhất quán của thông tin bản cập nhật |
| `dataset_hash` | Dataset manifest đã chuẩn hóa, nếu triển khai | Tham chiếu phiên bản và nguồn gốc Dataset |
| `training_config_hash` | Cấu hình huấn luyện đã chuẩn hóa | Tham chiếu cấu hình huấn luyện |

Trong đó:

- `weights_hash` là trường bắt buộc.
- `metadata_hash` được khuyến nghị sử dụng để kiểm chứng metadata.
- `dataset_hash` và `training_config_hash` là các trường mở rộng, tùy thuộc phạm vi triển khai.

**Lưu ý:** `weights_hash` và `metadata_hash` phục vụ hai mục đích khác nhau. Hash của metadata không thay thế Hash của trọng số mô hình.

## 4. Yêu cầu về tuần tự hóa dữ liệu (Deterministic Serialization)

### 4.1. Mục đích

Deterministic Serialization đảm bảo cùng một dữ liệu đầu vào tạo ra cùng một chuỗi byte khi được tuần tự hóa theo cùng một phiên bản đặc tả.

Nếu không có quy tắc tuần tự hóa thống nhất, cùng một bộ trọng số hoặc metadata có thể tạo ra các giá trị Hash khác nhau do sự khác biệt về thứ tự tham số, kiểu dữ liệu hoặc cấu hình tuần tự hóa.

### 4.2. Yêu cầu tuần tự hóa metadata

Đối với metadata dạng JSON, đề xuất áp dụng các quy tắc:

- Sắp xếp tên trường theo thứ tự từ điển.
- Không thêm khoảng trắng không cần thiết giữa các thành phần JSON.
- Sử dụng UTF-8.
- Không sử dụng BOM.
- Giữ nguyên kiểu dữ liệu của từng trường.
- Không tự ý chuyển đổi số nguyên thành chuỗi.
- Không cho phép các giá trị không hợp lệ như NaN hoặc Infinity.
- Sử dụng định dạng thời gian thống nhất theo UTC, theo ISO 8601.
- Phân biệt rõ trường có giá trị `null` và trường không xuất hiện.
- Không tự ý thay đổi hoặc chuẩn hóa giá trị dữ liệu ngoài quy tắc đã thống nhất.

Ví dụ minh họa:

```python
canonical_text = json.dumps(
    metadata,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=False,
    allow_nan=False
)

payload = canonical_text.encode("utf-8")
metadata_hash = hashlib.sha256(payload).hexdigest()
```

Đối với `metadata_hash`, hệ thống cần sử dụng một đối tượng metadata chuẩn hóa không chứa chính trường `metadata_hash`. Nếu có trường `signature`, việc ký và tính Hash phải tuân theo một quy tắc riêng được thống nhất trước khi triển khai.

Quy tắc trên chỉ áp dụng cho metadata JSON. Nó không tự động xác định cách tuần tự hóa Tensor hoặc trọng số mô hình.
### 4.2.1. Quy định dữ liệu đầu vào của Metadata Hash (Metadata Hash Input Definition)

Để đảm bảo Client và Server tạo ra cùng một giá trị `metadata_hash` từ cùng một Model Update, hợp đồng cần quy định thống nhất danh sách trường metadata được sử dụng làm đầu vào cho quá trình tính Hash.

**A. Danh sách trường được sử dụng**

Trong phiên bản hợp đồng `contract_version: "v2"`, các trường sau được đưa vào dữ liệu đầu vào để tính `metadata_hash`:

| Trường | Mức độ | Mô tả |
|---|---|---|
| `contract_version` | Bắt buộc | Phiên bản hợp đồng dữ liệu |
| `task_id` | Bắt buộc | Mã định danh tác vụ FL |
| `model_id` | Bắt buộc | Mã định danh mô hình |
| `model_version` | Bắt buộc | Phiên bản mô hình |
| `round_id` | Bắt buộc | Vòng huấn luyện FL |
| `update_id` | Bắt buộc | Mã định danh Model Update |
| `participant_id` | Bắt buộc | Mã định danh Client |
| `weights_hash` | Bắt buộc | Hash của trọng số mô hình |
| `hash_algorithm` | Bắt buộc | Thuật toán Hash |
| `serialization_version` | Bắt buộc | Phiên bản tuần tự hóa |
| `num_samples` | Bắt buộc | Số lượng mẫu huấn luyện |
| `nonce` | Bắt buộc | Giá trị phân biệt bản cập nhật |
| `timestamp` | Bắt buộc | Thời điểm tạo bản cập nhật |
| `dataset_version` | Tùy chọn | Phiên bản Dataset |
| `data_schema_version` | Tùy chọn | Phiên bản Schema |
| `label_mapping_version` | Tùy chọn | Phiên bản ánh xạ nhãn |
| `training_config_hash` | Tùy chọn | Hash của cấu hình huấn luyện |

Các trường bắt buộc phải xuất hiện trong metadata. Các trường tùy chọn chỉ được đưa vào dữ liệu tính Hash khi chúng xuất hiện trong metadata theo đúng quy tắc của hợp đồng.

**B. Các trường không được đưa vào dữ liệu tính Hash**

Các trường sau không thuộc dữ liệu đầu vào của `metadata_hash`:

| Trường | Lý do loại trừ |
|---|---|
| `metadata_hash` | Tránh việc Hash chứa chính giá trị Hash của nó |
| `signature` | Được xử lý theo quy trình ký số riêng |
| `server_id` | Thông tin định danh máy chủ tiếp nhận, có thể được Server bổ sung sau khi nhận Model Update |
| `transaction_id` | Chỉ xuất hiện sau khi giao dịch Blockchain được tạo |
| `received_at` | Thời điểm Server tiếp nhận Model Update |
| `recorded_at` | Thời điểm giao dịch được Blockchain xác nhận hoặc ghi nhận |

Các trường bị loại trừ phải luôn được loại bỏ khỏi dữ liệu đầu vào trước khi tuần tự hóa, bất kể chúng có xuất hiện trong metadata hay có giá trị `null`.

**C. Quy tắc xử lý trường tùy chọn và giá trị null**

- Trường bắt buộc không được phép thiếu.
- Trường tùy chọn không xuất hiện sẽ không được tự động bổ sung vào dữ liệu tính Hash.
- Trường tùy chọn có giá trị `null` phải được giữ nguyên khi tuần tự hóa.
- Không được xem trường có giá trị `null` tương đương với trường không xuất hiện.
- Client và Server phải áp dụng cùng một quy tắc xử lý trường tùy chọn.
- Các trường thuộc danh sách loại trừ tại mục B luôn bị loại bỏ, kể cả khi xuất hiện trong metadata.

Ví dụ: nếu `training_config_hash` xuất hiện trong metadata với giá trị `null`, trường này vẫn được giữ lại trong dữ liệu đầu vào của `metadata_hash`. Nếu trường không xuất hiện, nó sẽ không được tự động bổ sung. Hai trường hợp này tạo ra dữ liệu đầu vào khác nhau và có thể dẫn đến giá trị Hash khác nhau.

**D. Quy tắc tuần tự hóa**

Sau khi xác định danh sách trường, metadata được chuẩn hóa theo các quy tắc tại mục 4.2:

- Sắp xếp tên trường theo thứ tự từ điển.
- Không thêm khoảng trắng không cần thiết.
- Dùng `json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` rồi encode UTF-8, không BOM.
- Giữ nguyên kiểu dữ liệu.
- Không cho phép NaN hoặc Infinity.
- Giữ nguyên giá trị Unicode, trường optional `null`, timestamp string và kiểu số; không tự chuẩn hóa giá trị trước khi tính SHA-256.

**E. Nguyên tắc tương thích phiên bản**

Danh sách trường và quy tắc tạo `metadata_hash` phải được cố định theo từng `contract_version`.

Nếu cấu trúc metadata hoặc quy tắc tuần tự hóa thay đổi, cần cập nhật phiên bản hợp đồng tương ứng. Client và Server không được sử dụng hai phiên bản quy tắc khác nhau để kiểm chứng cùng một Model Update.

Với `contract_version: "v2"`, hai thành phần phải sử dụng đúng danh sách trường và quy tắc được quy định trong tiểu mục này.

### 4.3. Yêu cầu tuần tự hóa trọng số mô hình

#### Hợp đồng weights hiện được kiểm chứng trong FL

Trong mã nguồn W04–W07, `ClientUpdatePackage.weights_sha256` và hash C2 kiểm tra là SHA-256 chuẩn hóa của `state_dict`, được tính bằng `compute_state_dict_sha256()` trong model package. Khi ánh xạ sang metadata blockchain, `weights_hash` phải giữ nguyên digest này để server và blockchain cùng tham chiếu đúng một bản cập nhật:
#### Canonical weights digest đang dùng bởi C2

`weights_sha256` của G4 và on-chain `weights_hash` tham chiếu cùng một canonical `state_dict` digest, không phải hash của file checkpoint hay toàn bộ bytes payload:

```text
SHA256(
  UTF8("sgod-torch-bin-v1|") ||
  for each tensor name in lexicographic order:
    UTF8(name + "|" + decimal(ndim) + "|" + Python_str(tuple(shape)) + "|float32|") ||
  for key in sorted(state_dict.keys()):
    UTF8(key + "|" + ndim + "|" + Python_str(tuple(shape)) + "|float32|") ||
    C_order_little_endian_float32_tensor_bytes
)
```

`Python_str(tuple(shape))` hiện theo biểu diễn tuple của Python, ví dụ `()`, `(23,)`, `(64, 23)`. Các tensor được đưa vào hash phải là `float32`, hữu hạn, đúng key/shape của model; G4 validator từ chối update không đạt hợp đồng trước khi FedAvg. Hash không bao gồm metadata, header vận chuyển, thời gian hoặc nonce. Nếu một verifier ngoài Python cần tính lại digest, phải đặc tả độc lập biểu diễn shape/key dạng byte hoặc gọi thư viện tương thích; không tự suy diễn chuỗi tuple.

Đây là giá trị của `weights_sha256` mà C2 thực sự kiểm tra. Không thay nó bằng SHA-256 của payload vận chuyển nếu muốn C2 chấp nhận update.

#### Phân biệt hash khác

| Giá trị | Byte được băm | Mục đích |
|---|---|---|
| `weights_hash` / `weights_sha256` | Quy tắc `compute_state_dict_sha256()` ở trên | Định danh nội dung trọng số; C2 xác minh trước aggregation; đề xuất neo on-chain |
| Checksum trong `sgod-torch-bin-v1` | `uint32_be(metadata_length) || metadata_json || tensor_bytes` | Phát hiện hỏng/sửa payload khi deserialize; nằm trong header dưới dạng 32 byte |
| `transport_payload_sha256` | Toàn bộ bytes payload serialization, nếu cần ghi audit | Chẩn đoán payload vận chuyển; không thay `weights_hash` |
| `checkpoint_sha256` | Toàn bộ file `.pt` | Kiểm tra artifact checkpoint; không dùng thay hash update |
| `model_signature` | Canonical JSON mô tả cấu trúc/interface model | Kiểm tra tương thích model; không phải hash trọng số |

Serializer `src/federated/serialization.py` định dạng bytes `sgod-torch-bin-v1`: magic `SGOD`, format version `1`, metadata JSON canonical, tensor bytes little-endian theo tên tensor đã sắp xếp. `deserialize_weights()` xác minh checksum, khôi phục tensor CPU; bridge C3→C2 phải khôi phục thứ tự khóa của model trước khi gọi validator C2.

Trước khi triển khai blockchain, reviewer/mentor cần xác nhận việc dùng digest `compute_state_dict_sha256()` làm `weights_hash`, vì mô tả tổng quát §3.3 hiện có thể được hiểu là hash toàn bộ serialized payload.
W04/C2 `models.w04_a2.mlp_baseline.compute_state_dict_sha256`, W05 `models.w05_a2.mlp_model.compute_state_dict_sha256` và W08-A2 `compute_canonical_weights_sha256` trong checkout hiện tại đều duyệt `sorted(keys)` và tạo cùng digest cho cùng tensor values, kể cả khi thứ tự insert khác nhau. C2 validator phải kiểm tra key/shape, CPU contiguous, `float32` và finite trước khi chấp nhận update; không coi việc cast trong helper hash là thay thế validation.

`Python_str(tuple(shape))` là một phần của quy ước hiện tại, ví dụ `()`, `(23,)`, `(64, 23)`. Verifier ngoài Python cần tái tạo chính xác biểu diễn này hoặc dùng implementation tương thích. W08-B2 compatibility summary còn ghi `CONTRACT_CONFLICT` về key order; cần B2 làm rõ/cập nhật summary vì mã nguồn hiện tại và test chéo trong C3 cho kết quả sorted-key giống nhau.

#### Phân biệt serializer checksum và payload digest

- `sgod-torch-bin-v1` là định dạng wire serializer: tensor bytes little-endian theo thứ tự tên tensor, header `FORMAT_VERSION = 1`.
- Checksum nhúng trong serializer băm `uint32_be(metadata_length) || metadata_json || tensor_bytes`; nó phát hiện hỏng payload serializer.
- `payload_sha256`, nếu dùng, là digest của toàn bộ envelope transport.
- Ba digest trên có miền đầu vào khác nhau; không thay thế `weights_sha256` khi ghi/đối chiếu canonical model weights.

### 4.4. Phiên bản tuần tự hóa

Trường `serialization_version` của Model Update phải dùng tên định dạng:

```text
serialization_version: "sgod-torch-bin-v1"
```

Tên định dạng tương ứng với `FORMAT_VERSION = 1` trong header nhị phân; hai giá trị này không thay thế nhau. Không dùng chuỗi chung `"v1"` trong metadata vì không xác định được format nào.
Trong repo, giá trị là `"sgod-torch-bin-v1"` tương ứng với `FORMAT_VERSION = 1` trong header binary; không ghi `"v1"` chung chung. Trường này xác định định dạng tuần tự hóa, không phải phiên bản canonical weights hash.

Nếu format hoặc quy tắc canonical hash thay đổi, phải tăng version tương ứng và không so sánh hash giữa các format không tương thích.

### 4.5. Trạng thái hiện tại

Đã có serializer nhị phân và adapter package G3/G4; unit/integration tests kiểm tra tính xác định, checksum, round-trip, thứ tự khóa và tương thích với checkpoint MLP/CNN/LSTM. W07-A2 release manifest ghi nhận C3 round-trip hash và C2 FedAvg hash khớp cho các model candidate. Audit W07-C3 còn đối chiếu cấu trúc/hash field trên 50 G4 records từ hai W07-B3 scaled MLP runs; do CSV không kèm weight bytes và checkpoint run không có trong checkout, audit này không tính lại digest tensor. Bằng chứng, lệnh chạy và giới hạn được ghi tại [báo cáo audit C3 W07](../../reports/c3/week07/C3_W07_model_weights_contract_audit.md).

**Chưa được nghiệm thu:** hash contract cuối cùng với blockchain, metadata hash end-to-end, smart contract/module, và giao dịch on-chain. Các thử nghiệm hiện có không chứng minh blockchain đã tích hợp hoặc hash xác định update là lành tính.
Serializer PyTorch, G3/G4 transport, C2 weights validation và checkpoint round-trip đã có trong repo. W08 C3 local mock dùng metadata v2 và `serialization_version: "sgod-torch-bin-v1"` theo B2/A4 mapping; đây chưa phải lựa chọn production được Mentor phê duyệt và không phải Blockchain/Fabric thật.

`results/federated/week08/cross_contract_compatibility.json` báo sáu B2 golden vectors PASS. Raw vector input không có trong checkout nên C3 mới tái chạy được vector required-only đã có trong B2 test và test Unicode/optional-null riêng; cần B1 cung cấp đủ vector để chạy lại toàn bộ sáu trường hợp.

## 5. Metadata Dataset và nguồn gốc dữ liệu (Data Provenance)

### 5.1. Thông tin Dataset và Schema tham chiếu

Theo Schema sơ bộ được bàn giao từ nhóm B2, dự án dự kiến sử dụng HCRL Car-Hacking Dataset.

Schema CAN Bus hiện tại được tham chiếu với phiên bản:

```text
schema_version: "v1"
```

Các trường dữ liệu tham chiếu bao gồm:

- `timestamp`
- `can_id`
- `dlc`
- `data_0` đến `data_7`
- `flag_raw`
- `label`
- `attack_type`
- `source_file`
- `source_line`

Danh sách trường trên cần được đối chiếu với Schema chính thức của nhóm B2 trước khi sử dụng làm chuẩn tích hợp cuối cùng.

### 5.2. Metadata liên quan đến Dataset

| Trường | Mô tả | Mức độ |
|---|---|---|
| `dataset_id` | Mã định danh Dataset | Khuyến nghị |
| `dataset_source` | Nguồn dữ liệu gốc | Khuyến nghị |
| `dataset_version` | Phiên bản hoặc Snapshot Dataset | Khuyến nghị |
| `data_schema_version` | Phiên bản Schema CAN Bus | Khuyến nghị |
| `label_mapping_version` | Phiên bản quy tắc ánh xạ nhãn | Khuyến nghị |
| `dataset_hash` | Hash của Dataset manifest | Tùy chọn |

### 5.3. Mối liên hệ với Model Update

Metadata Dataset cung cấp thông tin về nguồn dữ liệu và ngữ cảnh huấn luyện của một bản cập nhật mô hình.

Không cần thiết phải lưu từng bản ghi CAN Bus lên Blockchain.

Thay vào đó, Model Update có thể tham chiếu đến phiên bản Dataset và Schema tương ứng thông qua metadata.

Các trường `dataset_version`, `data_schema_version` và `label_mapping_version` cần được thống nhất với nhóm B2 và nhóm phụ trách FL.

## 6. Metadata của bản cập nhật mô hình (Model Update Metadata)

Mỗi bản cập nhật mô hình cần có metadata để hệ thống có thể định danh, theo dõi và kiểm chứng tính toàn vẹn.

### 6.1. Các trường metadata đề xuất

| Trường | Mô tả | Mức độ |
|---|---|---|
| `contract_version` | Phiên bản hợp đồng dữ liệu Hash | Bắt buộc |
| `task_id` | Mã định danh tác vụ FL | Bắt buộc |
| `model_id` | Mã định danh mô hình toàn cục | Bắt buộc |
| `model_version` | Phiên bản mô hình | Bắt buộc |
| `round_id` | Số thứ tự vòng huấn luyện FL | Bắt buộc |
| `update_id` | Mã định danh duy nhất của Model Update | Bắt buộc |
| `participant_id` | Mã định danh Client gửi bản cập nhật | Bắt buộc |
| `weights_hash` | SHA-256 của trọng số mô hình đã tuần tự hóa | Bắt buộc |
| `hash_algorithm` | Thuật toán Hash | Bắt buộc |
| `serialization_version` | Phiên bản đặc tả tuần tự hóa | Bắt buộc |
| `num_samples` | Số lượng mẫu dữ liệu được sử dụng để tạo bản cập nhật | Bắt buộc |
| `nonce` | Giá trị duy nhất dùng để phân biệt và kiểm tra tính mới của bản cập nhật | Bắt buộc |
| `timestamp` | Thời điểm Client tạo Model Update theo UTC | Bắt buộc |
| `dataset_version` | Phiên bản Dataset sử dụng | Khuyến nghị |
| `data_schema_version` | Phiên bản Schema dữ liệu | Khuyến nghị |
| `label_mapping_version` | Phiên bản mapping nhãn | Khuyến nghị |
| `training_config_hash` | Hash của cấu hình huấn luyện | Tùy chọn |
| `metadata_hash` | Hash của metadata đã chuẩn hóa | Khuyến nghị |
| `signature` | Chữ ký số xác thực người gửi | Mở rộng |
| `server_id` | Mã định danh máy chủ FL tiếp nhận | Khuyến nghị |
| `recorded_at` | Thời điểm Server ghi nhận hoặc Blockchain xác nhận bản cập nhật theo UTC | Sinh bởi Server/Blockchain |

#### Quy định về `timestamp` và `recorded_at`

Hai trường `timestamp` và `recorded_at` được sử dụng để ghi nhận hai thời điểm khác nhau trong vòng đời của một Model Update.

| Trường | Ý nghĩa | Nguồn tạo |
|---|---|---|
| `timestamp` | Thời điểm Client tạo Model Update | Client |
| `recorded_at` | Thời điểm Server ghi nhận hoặc Blockchain xác nhận bản cập nhật | Server hoặc Blockchain |

**Các quy định:**

- Cả hai trường sử dụng múi giờ UTC và định dạng ISO 8601, ví dụ: `2026-12-04T09:00:00Z`.
- `timestamp` được cung cấp bởi Client, chỉ phản ánh thời điểm do Client khai báo và không mặc định được xem là thời gian đáng tin cậy.
- `recorded_at` phải được tạo bởi thành phần có thẩm quyền ghi nhận. Không sử dụng trực tiếp giá trị thời gian do Client gửi lên.
- Nếu cần phân biệt thời điểm Server tiếp nhận và thời điểm Blockchain xác nhận, cần lưu riêng hai mốc thời gian thay vì sử dụng chung một giá trị `recorded_at`.
- Không sử dụng `timestamp` để thay thế bằng chứng xác nhận giao dịch Blockchain.

**Lưu ý về tính toán `metadata_hash`:**

Do `recorded_at` được tạo sau khi Client gửi Model Update, trường này không thuộc tập trường đầu vào dùng để tính `metadata_hash` theo quy định tại mục 4.2.1. Client và Server phải sử dụng cùng một tập trường metadata và cùng quy tắc chuẩn hóa để đảm bảo kết quả hash có thể đối chiếu được.

### 6.2. Ý nghĩa các trường quan trọng

**`contract_version`**

Xác định phiên bản hợp đồng dữ liệu được sử dụng để tạo và kiểm tra Model Update.

**`round_id`**

Xác định vòng huấn luyện FL mà bản cập nhật thuộc về.

Mục đích:

- Phân biệt các bản cập nhật giữa những vòng huấn luyện.
- Liên kết bản cập nhật với quá trình tổng hợp mô hình tương ứng.
- Hạn chế việc sử dụng nhầm bản cập nhật thuộc vòng huấn luyện khác.

**`num_samples`**

Cho biết số lượng mẫu dữ liệu cục bộ được sử dụng để tạo bản cập nhật.

Mục đích:

- Cung cấp thông tin phục vụ quá trình tổng hợp mô hình.
- Hỗ trợ kiểm tra tính hợp lệ của metadata.
- Cho phép máy chủ FL đối chiếu số lượng mẫu được khai báo với thông tin từ Client.

Giá trị này phải là số nguyên dương. Tuy nhiên, `num_samples` không tự chứng minh rằng Client thực sự đã sử dụng đúng số lượng mẫu được khai báo.

**`nonce`**

Là giá trị duy nhất được tạo cho mỗi Model Update.

Mục đích:

- Phân biệt các lần gửi bản cập nhật.
- Phát hiện việc sử dụng lại một giá trị nonce đã được ghi nhận.
- Hỗ trợ kiểm tra tính mới của bản cập nhật.
- Kết hợp với `task_id`, `round_id`, `participant_id` và `update_id` để kiểm soát việc ghi nhận.

Nonce phải được tạo theo cơ chế có khả năng tránh trùng lặp. Hệ thống cần kiểm tra nonce đã được sử dụng trước đó trong phạm vi định danh được thống nhất.

Nonce không phải là mật khẩu hoặc khóa bí mật.

**`update_id`**

Là mã định danh duy nhất của một Model Update.

Mỗi lần tạo một bản cập nhật mới phải có `update_id` riêng. Nếu một yêu cầu gửi lại do lỗi kết nối, hệ thống cần phân biệt việc gửi lại cùng một bản cập nhật với việc tạo một bản cập nhật mới.

### 6.3. Ví dụ Model Update Metadata v2

```json
{
  "contract_version": "v2",
  "task_id": "sgod-task-001",
  "model_id": "ids-global-model",
  "model_version": "v1",
  "round_id": 1,
  "update_id": "update-client-001-round-001",
  "participant_id": "client-001",
  "weights_hash": "<64-character-sha256-hash>",
  "hash_algorithm": "SHA-256",
  "serialization_version": "sgod-torch-bin-v1",
  "num_samples": 1000,
  "nonce": "nonce-example-001",
  "timestamp": "2026-12-04T09:00:00Z",
  "dataset_version": "hcrl-schema-v1",
  "data_schema_version": "v1",
  "label_mapping_version": "v1",
  "training_config_hash": null,
  "metadata_hash": "<64-character-sha256-hash>",
  "signature": null,
  "server_id": "fl-server-001"
}
```

Các giá trị trong ví dụ chỉ mang tính minh họa, không phải dữ liệu thực tế của quá trình huấn luyện.

Trong triển khai thực tế:

- `metadata_hash` được tính từ tập trường metadata đã được quy định tại mục 4.2.1, sau khi chuẩn hóa theo quy tắc tại mục 4.2.
- Trường `metadata_hash` không được đưa vào dữ liệu đầu vào khi tính Hash nhằm tránh vòng lặp tự tham chiếu.
- Trường `signature` được xử lý theo quy trình ký số riêng và không thuộc tập trường dùng để tính `metadata_hash`.
- Các trường tùy chọn chỉ được đưa vào phép tính nếu xuất hiện trong metadata và đáp ứng quy tắc tại mục 4.2.1.
- Nếu `training_config_hash` xuất hiện với giá trị `null`, trường này vẫn được giữ lại trong dữ liệu tính Hash. Nếu trường không xuất hiện, nó sẽ không được tự động bổ sung.
- `server_id` không thuộc tập trường đầu vào dùng để tính `metadata_hash`, vì đây là thông tin định danh máy chủ tiếp nhận và có thể được Server bổ sung sau khi nhận Model Update. Trường này vẫn có thể được lưu trong metadata để phục vụ việc xác định máy chủ tiếp nhận và truy vết Model Update.
- Các trường `received_at`, `recorded_at` và `transaction_id` được bổ sung trong quá trình tiếp nhận hoặc ghi nhận Blockchain, không thuộc dữ liệu đầu vào dùng để tính `metadata_hash`.

Server cần thực hiện chuẩn hóa và tính lại `metadata_hash` theo cùng quy tắc để đối chiếu với giá trị do Client gửi lên.

### 6.4. Quy tắc định danh Model Update


Một Model Update được định danh thông qua các trường:

```text
task_id
round_id
participant_id
update_id
nonce
```

Phạm vi duy nhất đề xuất:

- `update_id` phải duy nhất trong phạm vi `task_id`.
- `nonce` phải duy nhất trong phạm vi `task_id` và `participant_id`.
- `round_id` phải thuộc vòng huấn luyện đang được máy chủ FL xử lý.
- `participant_id` phải thuộc danh sách Client được phép tham gia tác vụ.
- `model_id` và `model_version` phải tương thích với mô hình đang được sử dụng trong vòng huấn luyện.

Nếu phát hiện bản ghi trùng lặp hoặc không hợp lệ, hệ thống không được tự động ghi nhận bản cập nhật như một bản cập nhật mới.

### 6.5. Quy tắc xử lý yêu cầu gửi lại

Hệ thống cần phân biệt hai trường hợp:

**Trường hợp 1: Gửi lại cùng một Model Update**

Nếu yêu cầu gửi lại có cùng `update_id`, `nonce` và `weights_hash` với bản ghi đã được ghi nhận, hệ thống có thể trả về kết quả của bản ghi trước đó thay vì tạo một bản ghi mới.

**Trường hợp 2: Trùng định danh nhưng nội dung khác nhau**

Nếu `update_id` hoặc `nonce` đã tồn tại nhưng `weights_hash` hoặc metadata khác với bản ghi trước đó, hệ thống phải từ chối yêu cầu và ghi nhận sự kiện bất thường.

## 7. Quy trình tạo Hash và ghi nhận Blockchain (Hash Generation Flow)

## 7.1. Quy trình đề xuất

1. Client FL hoàn thành quá trình huấn luyện cục bộ.
2. Client chuẩn bị bản cập nhật mô hình (Model Update).
3. Trọng số mô hình được tuần tự hóa theo đặc tả đã thống nhất.
4. Client tính `weights_hash` bằng thuật toán SHA-256 từ dữ liệu trọng số đã tuần tự hóa.
5. Client hoặc thành phần quản lý FL chuẩn bị metadata, bao gồm `round_id`, `num_samples`, `nonce` và `update_id`.
6. Metadata được chuẩn hóa theo quy tắc tuần tự hóa đã thống nhất.
7. Hệ thống tính `metadata_hash` nếu cơ chế này được triển khai.
8. Model Update, metadata và các giá trị Hash tương ứng được gửi đến máy chủ FL.
9. Máy chủ kiểm tra các trường bắt buộc, định danh và tính hợp lệ của metadata.
10. Máy chủ kiểm tra bản cập nhật có bị trùng `update_id` hoặc `nonce` hay không.
11. Máy chủ tuần tự hóa lại trọng số mô hình thực tế nhận được theo đúng `serialization_version` và tự tính lại `weights_hash` bằng SHA-256.
12. Máy chủ so sánh `weights_hash` do Client cung cấp với giá trị Hash do máy chủ tính toán. Nếu hai giá trị không khớp, bản cập nhật bị từ chối hoặc cách ly và nguyên nhân được ghi nhận vào hệ thống log.
13. Nếu cơ chế `metadata_hash` được triển khai, máy chủ chuẩn hóa metadata theo đúng quy tắc đã thống nhất, tính lại Hash và so sánh với giá trị được cung cấp.
14. Chỉ những bản cập nhật vượt qua các bước kiểm tra mới được chuyển đến Blockchain hoặc Blockchain mô phỏng để ghi nhận.
15. Sau khi giao dịch Blockchain được xác nhận theo cơ chế của nền tảng được lựa chọn, hệ thống lưu `transaction_id`, `recorded_at` và các thông tin tham chiếu cần thiết để truy xuất bản ghi.

### 7.2. Sơ đồ quy trình

```text
+----------------------------+
| Client FL huấn luyện       |
+----------------------------+
              |
              v
+----------------------------+
| Chuẩn bị Model Update      |
+----------------------------+
              |
              v
+----------------------------+
| Deterministic Serialization|
| Trọng số mô hình           |
+----------------------------+
              |
              v
+----------------------------+
| Client tính weights_hash   |
| SHA-256                    |
+----------------------------+
              |
              v
+----------------------------+
| Chuẩn bị Metadata          |
| round_id                   |
| num_samples                |
| nonce                      |
| update_id                  |
+----------------------------+
              |
              v
+----------------------------+
| Chuẩn hóa Metadata         |
| Tính metadata_hash         |
+----------------------------+
              |
              v
+----------------------------+
| Gửi Model Update và        |
| Metadata đến Server        |
+----------------------------+
              |
              v
+----------------------------+
| Server kiểm tra Metadata   |
| và định danh               |
+----------------------------+
              |
              v
+----------------------------+
| Kiểm tra trùng lặp         |
| update_id / nonce          |
+----------------------------+
              |
              v
+----------------------------+
| Server tuần tự hóa lại     |
| trọng số mô hình           |
+----------------------------+
              |
              v
+----------------------------+
| Server tính lại            |
| weights_hash bằng SHA-256  |
+----------------------------+
              |
              v
+----------------------------+
| Đối chiếu weights_hash     |
| Client và Server           |
+----------------------------+
              |
              v
       +----------------+
       | Hash khớp?     |
       +----------------+
          /         \
        Có           Không
        |              |
        v              v
+----------------+  +------------------+
| Kiểm tra lại   |  | Từ chối hoặc      |
| metadata_hash  |  | cách ly bản cập   |
| nếu triển khai |  | nhật, ghi log     |
+----------------+  +------------------+
        |
        v
+----------------------------+
| Ghi nhận trên Blockchain   |
+----------------------------+
              |
              v
+----------------------------+
| Chờ xác nhận giao dịch     |
| Blockchain                 |
+----------------------------+
              |
              v
+----------------------------+
| Lưu Blockchain Reference   |
| transaction_id /           |
| recorded_at                |
+----------------------------+
```

### 7.3. Nguyên tắc ghi nhận

- Không ghi nhận bản cập nhật nếu thiếu trường bắt buộc.
- Không ghi nhận bản cập nhật có metadata không hợp lệ.
- Kiểm tra `update_id` và `nonce` trước khi chấp nhận bản ghi mới.
- Bản ghi phải liên kết với đúng `task_id`, `model_id` và `round_id`.
- Chỉ xem bản ghi đã được xác nhận theo cơ chế của Blockchain là bản ghi ghi nhận thành công.
- Nếu giao dịch Blockchain thất bại, hệ thống phải lưu trạng thái lỗi và không tự động coi bản cập nhật là đã được xác minh.
- Không lưu toàn bộ trọng số mô hình hoặc Dataset lên Blockchain.

## 8. Quy trình kiểm chứng Hash (Hash Verification Flow)

### 8.1. Các bước kiểm chứng

1. Máy chủ nhận Model Update và metadata tương ứng.
2. Máy chủ truy xuất bản ghi tương ứng từ Blockchain.
3. Máy chủ kiểm tra `task_id`, `model_id`, `model_version`, `round_id`, `participant_id`, `update_id` và `nonce`.
4. Máy chủ kiểm tra bản ghi có thuộc đúng tác vụ và vòng huấn luyện đang xử lý hay không.
5. Máy chủ kiểm tra `hash_algorithm` và `serialization_version` có được hỗ trợ hay không.
6. Máy chủ tuần tự hóa lại trọng số mô hình nhận được theo cùng đặc tả.
7. Máy chủ tính lại `weights_hash`.
8. Nếu có `metadata_hash`, máy chủ chuẩn hóa metadata và tính lại Hash tương ứng.
9. Các giá trị Hash được so sánh với bản ghi Blockchain.
10. Hệ thống trả về trạng thái kiểm chứng.

### 8.2. Kết quả kiểm chứng

| Điều kiện | Trạng thái | Hướng xử lý |
|---|---|---|
| Hash trọng số trùng khớp và metadata hợp lệ | `VALID` | Tiếp tục các bước kiểm tra tiếp theo |
| Hash trọng số không khớp | `INVALID` | Từ chối hoặc cách ly bản cập nhật |
| Không tìm thấy bản ghi Blockchain | `NOT_FOUND` | Không tự động chấp nhận |
| Metadata không khớp | `METADATA_MISMATCH` | Từ chối hoặc cách ly |
| Phiên bản Serialization không được hỗ trợ | `VERSION_MISMATCH` | Dừng kiểm chứng |
| `update_id` đã tồn tại với nội dung khác | `DUPLICATE_UPDATE` | Từ chối yêu cầu và ghi log |
| `nonce` đã được sử dụng với nội dung khác | `NONCE_REUSED` | Từ chối yêu cầu và ghi log |
| `round_id` không hợp lệ | `ROUND_MISMATCH` | Từ chối bản cập nhật |
| Thiếu trường bắt buộc | `INVALID_METADATA` | Từ chối dữ liệu đầu vào |
| Thuật toán Hash không được hỗ trợ | `UNSUPPORTED_HASH_ALGORITHM` | Dừng kiểm chứng |

Đối với trường hợp gửi lại cùng một bản cập nhật hợp lệ, hệ thống có thể trả về kết quả ghi nhận trước đó thay vì xem đó là một bản cập nhật mới.

### 8.3. Sơ đồ kiểm chứng

```text
+----------------------------+
| Nhận Model Update          |
+----------------------------+
              |
              v
+----------------------------+
| Truy xuất Blockchain       |
+----------------------------+
              |
              v
+----------------------------+
| Kiểm tra định danh         |
| task_id / round_id         |
| update_id / nonce          |
+----------------------------+
              |
              v
+----------------------------+
| Kiểm tra Metadata          |
| và Serialization Version   |
+----------------------------+
              |
              v
+----------------------------+
| Tính lại weights_hash      |
+----------------------------+
              |
              v
+----------------------------+
| So sánh Hash               |
+----------------------------+
              |
              v
       +--------------+
       | Hợp lệ?      |
       +--------------+
          /       \
        Có         Không
        |            |
        v            v
      VALID        INVALID
        |            |
        v            v
  Tiếp tục các     Từ chối hoặc
  kiểm tra FL      cách ly
```

### 8.4. Nguyên tắc kiểm chứng

Một bản cập nhật chỉ vượt qua bước kiểm tra tính toàn vẹn khi:

- Tìm thấy bản ghi Blockchain tương ứng.
- Thông tin định danh khớp với bản ghi đã ghi nhận.
- `round_id` phù hợp với vòng huấn luyện.
- `update_id` và `nonce` hợp lệ.
- `weights_hash` tính lại khớp với Hash đã ghi nhận.
- `metadata_hash` khớp nếu cơ chế này được triển khai.
- `serialization_version` và `hash_algorithm` được hỗ trợ.

Kết quả `VALID` chỉ có nghĩa là bản cập nhật khớp với nội dung đã được ghi nhận. Nó không đồng nghĩa với việc mô hình an toàn hoặc Client đã khai báo trung thực.

## 9. Xử lý khi Hash không khớp (Mismatch Handling)

### 9.1. Hash không khớp

Nếu Hash tính toán khác với Hash đã ghi nhận:

- Đánh dấu bản cập nhật là `INVALID`.
- Không cho phép bản cập nhật tham gia tổng hợp mô hình cho đến khi vấn đề được xử lý.
- Ghi nhận kết quả kiểm chứng.
- Lưu metadata liên quan để phục vụ truy vết.
- Thông báo cho hệ thống hoặc quản trị viên.

### 9.2. Không tìm thấy bản ghi Blockchain

Nếu không tìm thấy bản ghi Hash tương ứng:

- Đánh dấu kết quả là `NOT_FOUND`.
- Không xem bản cập nhật là đã được xác minh.
- Ghi nhận sự kiện thiếu bản ghi.
- Yêu cầu quy trình có thẩm quyền kiểm tra nguyên nhân.

### 9.3. Trùng lặp bản cập nhật hoặc Nonce

Nếu phát hiện `update_id` hoặc `nonce` đã được sử dụng:

- Nếu đây là yêu cầu gửi lại cùng một Model Update với nội dung không thay đổi, hệ thống có thể trả về kết quả đã ghi nhận trước đó.
- Nếu định danh trùng nhưng nội dung hoặc metadata khác nhau, hệ thống phải từ chối yêu cầu.
- Ghi nhận sự kiện phục vụ kiểm toán.
- Không ghi nhận bản cập nhật trùng định danh như một bản cập nhật mới.

### 9.4. Không khớp phiên bản tuần tự hóa

Nếu máy chủ không thể xử lý phiên bản tuần tự hóa tương ứng:

- Dừng quá trình kiểm chứng.
- Trả về `VERSION_MISMATCH`.
- Không so sánh Hash được tạo từ những quy tắc tuần tự hóa không tương thích.

### 9.5. Thông tin lưu vết kiểm chứng

Hệ thống nên lưu các thông tin:

- `task_id`
- `model_id`
- `round_id`
- `update_id`
- `participant_id`
- `nonce`
- `verification_status`
- `verified_by`
- `verified_at`
- `recorded_at`
- `transaction_id`
- `failure_reason`

Các trường này có thể được lưu trong cơ sở dữ liệu ứng dụng hoặc hệ thống nhật ký kiểm toán (Audit Log).

## 10. Yêu cầu đối với Blockchain

### 10.1. Mục đích sử dụng Blockchain

Blockchain được sử dụng để lưu trữ và truy xuất các bản ghi Hash của bản cập nhật mô hình cùng metadata cần thiết.

Blockchain cần hỗ trợ:

- Ghi nhận Hash của các bản cập nhật mô hình.
- Truy xuất Hash đã ghi nhận.
- Liên kết mỗi Hash với một Model Update cụ thể.
- Phân biệt các vòng huấn luyện FL.
- Hỗ trợ kiểm tra trùng lặp bản cập nhật.
- Duy trì lịch sử các bản ghi phục vụ kiểm toán.
- Hạn chế việc chỉnh sửa trái phép các bản ghi đã được xác nhận, tùy theo cơ chế Blockchain được lựa chọn.

### 10.2. Cấu trúc bản ghi On-chain đề xuất

Ví dụ cấu trúc bản ghi:

```json
{
  "contract_version": "v2",
  "task_id": "sgod-task-001",
  "model_id": "ids-global-model",
  "model_version": "v1",
  "round_id": 1,
  "update_id": "update-client-001-round-001",
  "participant_id": "client-001",
  "weights_hash": "<64-character-sha256-hash>",
  "metadata_hash": "<64-character-sha256-hash>",
  "hash_algorithm": "SHA-256",
  "serialization_version": "sgod-torch-bin-v1",
  "num_samples": 1000,
  "nonce": "nonce-example-001",
  "recorded_at": "2026-12-04T09:00:00Z"
}
```

Đây là cấu trúc đề xuất. Trường `metadata_hash` có thể được bỏ qua nếu phiên bản triển khai đầu tiên chỉ sử dụng `weights_hash`.

### 10.3. Phân chia dữ liệu On-chain và Off-chain

**A. Dữ liệu lưu On-chain**

| Trường | Mục đích |
|---|---|
| `contract_version` | Phiên bản hợp đồng Hash |
| `task_id` | Định danh tác vụ FL |
| `model_id` | Định danh mô hình |
| `model_version` | Phiên bản mô hình |
| `round_id` | Vòng huấn luyện FL |
| `update_id` | Định danh bản cập nhật |
| `participant_id` | Định danh Client |
| `weights_hash` | Hash của trọng số mô hình |
| `metadata_hash` | Hash của metadata, nếu triển khai |
| `hash_algorithm` | Thuật toán Hash |
| `serialization_version` | Phiên bản tuần tự hóa |
| `num_samples` | Số lượng mẫu được khai báo |
| `nonce` | Giá trị duy nhất của bản cập nhật |
| `recorded_at` | Thời điểm ghi nhận |

Các trường trên phục vụ định danh, kiểm chứng và truy vết bản cập nhật.

Việc lưu trữ `participant_id` cần sử dụng mã định danh phù hợp, tránh đưa thông tin cá nhân trực tiếp lên Blockchain.

**B. Dữ liệu lưu Off-chain**

| Trường hoặc dữ liệu | Mục đích |
|---|---|
| Toàn bộ trọng số mô hình | Lưu trữ Model Update |
| Tệp Dataset | Lưu dữ liệu huấn luyện |
| Dataset manifest | Mô tả phiên bản và nguồn gốc Dataset |
| Chi tiết cấu hình huấn luyện | Phục vụ tái lập và kiểm tra |
| Nhật ký huấn luyện | Theo dõi quá trình huấn luyện |
| Metadata chi tiết | Lưu các thông tin không cần ghi trực tiếp lên Blockchain |
| Model Update file | Lưu nội dung bản cập nhật thực tế |
| Thông tin kiểm thử chi tiết | Phục vụ đánh giá và truy vết |

Blockchain chỉ lưu các thông tin cần thiết cho việc kiểm chứng và truy vết. Không lưu toàn bộ trọng số mô hình hoặc Dataset lên Blockchain.

### 10.4. Tham chiếu giữa On-chain và Off-chain

Mỗi bản cập nhật cần có một `update_id` duy nhất để liên kết dữ liệu giữa hai môi trường.

```text
              Model Update
                   |
          +--------+--------+
          |                 |
          v                 v
       OFF-CHAIN          ON-CHAIN
          |                 |
     Model Weights      update_id
     Full Metadata      task_id
     Dataset Info       round_id
     Training Logs      participant_id
     Model Update File  num_samples
          |             nonce
          |             weights_hash
          |             metadata_hash
          |                 |
          +--------+--------+
                   |
                   v
          Integrity Verification
```

Máy chủ sử dụng `update_id` và các trường định danh liên quan để tìm bản ghi On-chain tương ứng với dữ liệu Off-chain.

### 10.5. Phương án triển khai Blockchain

Trong giai đoạn đầu, dự án có thể sử dụng Blockchain mô phỏng hoặc Blockchain dạng Permissioned để minh họa các thao tác ghi và đọc dữ liệu.

Việc lựa chọn công nghệ Blockchain cuối cùng cần được xác nhận dựa trên kiến trúc hệ thống và nhiệm vụ triển khai ở các giai đoạn tiếp theo của nhóm C3.

## 11. Giới hạn bảo mật

Cơ chế Hash giúp kiểm tra tính toàn vẹn dữ liệu nhưng không đảm bảo bản cập nhật mô hình an toàn hoặc có chất lượng tốt.

### 11.1. Hash không phát hiện được mọi trường hợp Model Poisoning

Nếu Client gửi một bản cập nhật mô hình đã bị đầu độc và hệ thống ghi nhận Hash của chính bản cập nhật đó, quá trình kiểm chứng Hash vẫn có thể trả về `VALID`.

Hash chỉ xác nhận dữ liệu nhận được khớp với dữ liệu đã ghi nhận.

Do đó, cần có các cơ chế phát hiện Model Poisoning và kiểm tra chất lượng mô hình bổ sung.

### 11.2. Hash không xác định danh tính người gửi

Hash không thể tự chứng minh ai là người tạo hoặc gửi bản cập nhật.

Chữ ký số và cơ chế xác thực danh tính có thể được xem xét như biện pháp bổ sung.

### 11.3. Nonce không thay thế cơ chế xác thực

Nonce hỗ trợ phân biệt các bản cập nhật và phát hiện việc sử dụng lại giá trị đã ghi nhận.

Tuy nhiên, nonce không tự chứng minh Client là hợp lệ và không thay thế chữ ký số hoặc cơ chế xác thực.

### 11.4. Blockchain không đảm bảo chất lượng mô hình

Blockchain hỗ trợ duy trì lịch sử các Hash đã ghi nhận nhưng không đảm bảo tính chính xác, công bằng hoặc chất lượng của các bản cập nhật mô hình.

### 11.5. Metadata không tự chứng minh tính trung thực

Các trường như `num_samples`, `participant_id` và `dataset_version` là thông tin được khai báo hoặc xác nhận bởi thành phần gửi bản cập nhật.

Hash metadata chỉ giúp phát hiện thay đổi so với bản ghi đã được cam kết, không chứng minh các thông tin khai báo ban đầu là đúng.

### 11.6. Hash không thay thế chữ ký số

SHA-256 không cung cấp cơ chế xác thực nguồn gửi.

Nếu hệ thống cần chứng minh bản cập nhật được gửi bởi Client hợp lệ, cần bổ sung cơ chế xác thực và chữ ký số phù hợp. Đây là nội dung mở rộng, chưa được xem là chức năng đã triển khai trong phiên bản hiện tại.

## 12. Các vấn đề cần thống nhất và công việc trong tương lai

Các nội dung sau cần được thảo luận và triển khai ở những giai đoạn tiếp theo:

1. Hoàn thiện quy tắc tuần tự hóa xác định cho trọng số mô hình thực tế.
2. Xác nhận Framework và định dạng lưu trữ mô hình.
3. Thống nhất cấu trúc metadata cuối cùng với nhóm phụ trách FL.
4. Xác định cơ chế tạo và kiểm tra `nonce`.
5. Thống nhất phạm vi duy nhất của `update_id` và `nonce`.
6. Xác định cách kiểm tra `num_samples` với thông tin từ Client.
7. Xác nhận các trường On-chain và Off-chain phù hợp với kiến trúc triển khai.
8. Lựa chọn Blockchain hoặc nền tảng Blockchain mô phỏng.
9. Xác định giao diện Smart Contract để ghi và truy xuất Hash.
10. Xác định cách tích hợp kết quả kiểm chứng vào quá trình tổng hợp mô hình FL.
11. Xác định cơ chế xác thực Client và chữ ký số.
12. Đánh giá chi phí hiệu năng của việc tạo Hash và thao tác Blockchain.
13. Kiểm thử với bản cập nhật mô hình nguyên vẹn và bản cập nhật đã bị chỉnh sửa.
14. Kiểm thử các trường hợp thiếu metadata, sai `round_id`, trùng `update_id` và tái sử dụng `nonce`.
15. Thống nhất quy tắc xử lý yêu cầu gửi lại cùng một Model Update.

## 13. Kết quả kiểm thử ban đầu

Nhóm đã xây dựng chương trình thử nghiệm SHA-256 ban đầu để kiểm tra nguyên lý tạo và xác minh Hash.

Chương trình sử dụng dữ liệu JSON mẫu đại diện cho bản cập nhật mô hình.

| Trường hợp kiểm thử | Kết quả mong đợi | Trạng thái |
|---|---|---|
| Tính Hash từ dữ liệu ban đầu | Tạo được SHA-256 | PASS |
| Kiểm tra dữ liệu không thay đổi | `VALID` | PASS |
| Thay đổi một giá trị đầu vào | Hash thay đổi | PASS |
| Kiểm tra dữ liệu đã chỉnh sửa với Hash ban đầu | `INVALID` | PASS |
| Tính lại Hash từ dữ liệu ban đầu không thay đổi | Hash giống nhau | PASS |

**Kết luận kiểm thử:** Chương trình thử nghiệm ban đầu xác nhận SHA-256 có thể phát hiện sự thay đổi trên dữ liệu JSON đầu vào đã kiểm thử.

Các trường `round_id`, `num_samples`, `nonce`, cấu trúc On-chain/Off-chain và quy trình Blockchain trong phiên bản v0.2 là nội dung đặc tả đề xuất bổ sung. Chưa xem chúng là các chức năng đã được triển khai hoặc kiểm thử thành công.

## 14. Kết luận

Phiên bản Draft v0.2 mở rộng đặc tả Hash và Blockchain ban đầu bằng cách bổ sung metadata định danh vòng huấn luyện FL, số lượng mẫu và nonce cho từng bản cập nhật mô hình.

Cấu trúc On-chain và Off-chain được phân chia rõ hơn nhằm hỗ trợ việc truy xuất, kiểm chứng và quản lý dữ liệu Model Update.

SHA-256 tiếp tục là thuật toán Hash được lựa chọn. Dữ liệu trọng số mô hình cần được tuần tự hóa theo một đặc tả thống nhất trước khi tạo Hash.

Quá trình kiểm chứng cho phép máy chủ FL xác định bản cập nhật nhận được có khớp với Hash đã được ghi nhận hay không, đồng thời kiểm tra tính nhất quán của metadata và định danh bản cập nhật.

**Trạng thái:** Đây vẫn là bản đặc tả đề xuất. Các nội dung về tuần tự hóa trọng số mô hình, cấu trúc metadata cuối cùng, cơ chế tạo nonce, công nghệ Blockchain và tích hợp với quá trình tổng hợp FL cần được các nhóm liên quan xem xét và thống nhất trước khi triển khai chính thức.

---

## 15. Trạng thái bàn giao và các nội dung cần xác nhận

### 15.1. Deliverables

- [x] Đặc tả thuật toán SHA-256.
- [x] Đề xuất quy tắc tuần tự hóa metadata JSON.
- [x] Đề xuất cấu trúc Model Update Metadata.
- [x] Bổ sung `round_id`.
- [x] Bổ sung `num_samples`.
- [x] Bổ sung `nonce`.
- [x] Đề xuất quy tắc định danh và chống trùng lặp.
- [x] Đề xuất cấu trúc dữ liệu On-chain/Off-chain.
- [x] Mô tả quy trình tạo Hash và kiểm chứng Hash.
- [x] Ghi nhận giới hạn bảo mật của cơ chế Hash.
- [ ] Thống nhất quy tắc tuần tự hóa trọng số mô hình với nhóm FL.
- [ ] Xác nhận cấu trúc metadata cuối cùng với các nhóm liên quan.
- [ ] Xác định nền tảng Blockchain và phương án Smart Contract.
- [ ] Triển khai và kiểm thử tích hợp Blockchain với hệ thống FL.
- [ ] Review và xác nhận tài liệu.

### 15.2. Reviewer

- Reviewer đề xuất: A4.
- Trạng thái review: Chưa xác nhận.

### 15.3. Các nội dung cần mentor/reviewer xác nhận

- Xác nhận phạm vi duy nhất của `update_id` và `nonce`.
- Xác nhận danh mục trường bắt buộc cần lưu On-chain.
- Xác nhận cách tham chiếu Model Update từ Off-chain.
- Xác nhận cách xử lý khi Client gửi lại cùng một Model Update.
- Xác nhận quy tắc tuần tự hóa trọng số mô hình với nhóm phụ trách FL.
- Xác nhận phương án Blockchain được sử dụng trong giai đoạn triển khai.

### 15.4. Ghi chú

Các nội dung trong tài liệu được chia thành hai trạng thái:

- **Đã thử nghiệm trong repo:** Serialization `state_dict` `sgod-torch-bin-v1`, G3/G4 transport, kiểm tra hash update ở C2 và model checkpoint MLP/CNN/LSTM.
- **Đề xuất/chờ xác nhận:** Ánh xạ `weights_sha256` sang on-chain `weights_hash`, metadata v2, cấu trúc On-chain/Off-chain và quy trình tích hợp Blockchain. Mô phỏng W08 dùng ánh xạ và metadata v2 như một giả định thử nghiệm; chưa phải lựa chọn production được phê duyệt.

Không xem các nội dung đề xuất là chức năng đã triển khai hoặc đã được nghiệm thu nếu chưa có kết quả kiểm thử tương ứng.

### 15.5. Kết quả kiểm tra hợp đồng weights W07-C3 (26/12/2026)

- `weights_sha256` của G4 hiện là canonical state-dict hash; `sgod-torch-bin-v1` payload checksum và SHA-256 của cả payload là các giá trị khác.
- Contract metadata v2 chưa đưa `model_signature` vào các trường bắt buộc của `metadata_hash`, dù G3/G4 mang trường này. Đề xuất đưa `model_signature` vào metadata được hash/on-chain để ràng buộc update với schema model; cần A1/A4/mentor xác nhận.
- Cần xác nhận tên `contract_version: "v2"` không bị nhầm với nhãn tài liệu `Draft v0.2`, và khóa `serialization_version` là `"sgod-torch-bin-v1"`.
- Chưa có blockchain thực hoặc reviewer acceptance; mô phỏng W08 được ghi riêng tại §15.6.

### 15.6. Mô phỏng ghi/đọc hash W08-C3

- `blockchain/simulator.py` cung cấp mock in-memory để ghi, đọc và đối chiếu hash metadata; chọn contract metadata `v2`, `weights_hash` theo canonical state-dict digest C2 và `serialization_version: "sgod-torch-bin-v1"`.
- Adapter G4 ánh xạ `client_id` → `participant_id` và `submitted_at_utc` → `timestamp`, đồng thời tính lại weights digest trước khi cho phép tạo metadata.
- Mock kiểm tra allowlist service/participant, exact retry, một update/participant/round, update ID/nonce reuse và metadata bị sửa. `simtx-*` chỉ là receipt ID mô phỏng.
- Đây không phải Fabric hay blockchain permissioned thực: không consensus, ký danh tính mật mã, lưu bền hoặc finality. `model_signature` chưa nằm trong hash metadata vì cần reviewer/mentor chốt field list.
- Security cases và lệnh chạy lại được ghi tại `docs/blockchain/security_test_plan.md`; kiểm thử tự động tại `tests/blockchain/test_simulator.py`.

### 15.7. Đối chiếu evidence W08-A1/A2/A4 và B2

- W08-A1 yêu cầu tách integrity, freshness/replay và model robustness. Hash on-chain chỉ đối chiếu nội dung với digest đã được xác thực; không thay thế xác thực danh tính, kiểm tra round/context, kiểm định chất lượng weights hoặc cơ chế quarantine.
- W08-A2 báo cáo 18 kịch bản trên checkpoint MLP và 1D-CNN; kết quả minh họa update độc hại vẫn có thể mang hash hợp lệ. Các phép đo L2/L3 và ngưỡng poisoning thuộc pipeline A2/A3/A4, không phải trách nhiệm của hash ledger C3.
- W08-A4 bổ sung yêu cầu kiểm tra model/version/signature, `num_samples`, duplicate/replay và các trường hợp tampering. Mock C3 chỉ kiểm tra metadata/allowlist/nonce theo phạm vi đã nêu; chưa thay `UpdateValidator` hoặc A4 security matrix.
- W08-B2 ghi nhận báo cáo compatibility có sáu golden vectors PASS và phân biệt các miền weights, serializer checksum, transport payload. File raw `golden_vectors.json` không có trong checkout hiện tại nên C3 chưa tái chạy độc lập sáu vector; simulator dùng `ensure_ascii=False` và test lại vector required-only có trong B2 test.
- B2 compatibility JSON phân loại registration-order và sorted-key hash là contract conflict; tuy nhiên source hiện tại của W04/C2, W05 và W08-A2 đều duyệt `sorted(state_dict.keys())`. Test C3 bổ sung xác nhận ba implementation cho cùng digest khi đảo thứ tự insert. Cần B2 làm rõ/cập nhật mapping conflict và cung cấp golden-vector input thô để đóng compatibility gate.

Các tài liệu được đối chiếu: `reports/a1/week08/A1_W08_Weights_Threat_Model.md`, `reports/a2/week08/A2_W08_Weight_Impact_Verification.md`, `reports/a4/week08/A4_W08_Attack_Scenarios_Spec.md`, `docs/federated/W08_BC_MEETING_BRIEF_23_12.md` và `results/federated/week08/cross_contract_compatibility.json`.
---

**Trạng thái tài liệu:** Draft v0.2 – Chờ xem xét  
**Nhóm phụ trách:** C3 – Hash và Blockchain  
**Các nhóm phối hợp:** A, B2, B3 và nhóm triển khai FL