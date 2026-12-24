# SGOD-P2-W04-C3 — Đặc tả tuần tự hóa và giải tuần tự hóa trọng số mô hình theo cách xác định

## 1. Tổng quan

Task **SGOD-P2-W04-C3** tập trung xây dựng module tuần tự hóa (serialization) và giải tuần tự hóa (deserialization) dữ liệu trọng số mô hình PyTorch theo một định dạng nhị phân có phiên bản.

Module sử dụng cấu trúc `state_dict` làm đầu vào, chuyển các tensor thành dữ liệu byte và cung cấp khả năng khôi phục lại tensor thông qua quá trình giải tuần tự hóa. Ngoài ra, định dạng còn sử dụng mã băm SHA-256 để kiểm tra tính toàn vẹn của payload.

Các mục tiêu chính:

- Xây dựng định dạng nhị phân có version để lưu trữ và trao đổi trọng số mô hình.
- Chuẩn hóa metadata và thứ tự dữ liệu tensor, tạo cơ sở để cùng đầu vào có kết quả tuần tự hóa xác định.
- Sắp xếp tensor theo tên để không phụ thuộc vào thứ tự chèn key trong dictionary.
- Hỗ trợ các kiểu dữ liệu tensor PyTorch được xác định trước.
- Kiểm tra tính toàn vẹn của payload bằng SHA-256.
- Xây dựng cơ chế giải tuần tự hóa và khôi phục tensor trên CPU.
- Viết unit test cho các trường hợp hợp lệ, dữ liệu biên và payload không hợp lệ.
- Kiểm thử bổ sung với trọng số mô hình thực tế sau khi nhận được thành phần từ nhóm A và nhóm B.

Ban đầu, module được phát triển và kiểm thử độc lập bằng các tensor PyTorch giả lập do kiến trúc mô hình và giao diện FL Client/Server chưa sẵn sàng. Sau đó, module tiếp tục được kiểm tra với trọng số thực tế lấy từ thành phần FL Server.

**Phạm vi hiện tại:** Serializer đã triển khai chuẩn hóa tensor data theo little-endian trong mã nguồn. Adapter transport-neutral cho package G3/G4 đã được bổ sung. Khả năng tương thích xuyên kiến trúc được thiết kế theo định dạng byte cố định nhưng chưa được xác nhận bằng kiểm thử trên máy big-endian.

---

## 2. Định dạng tuần tự hóa v1

### Adapter package FL và chuẩn hóa endianness

`src.fl.transport` cung cấp `encode_global_package()` / `decode_global_package()` cho luồng G3 Server → Client và `encode_client_update()` / `decode_client_update()` cho luồng G4 Client → Server. Envelope giữ nguyên metadata của package; trường `weights` chứa bytes từ serializer, tạo giao diện để lớp transport trong tương lai (ví dụ REST/gRPC) có thể chuyển tiếp. Khi nhận, adapter giải mã bytes thành `state_dict` trên CPU. Các hàm này là adapter ở tầng package, chưa tự mở kết nối mạng hay thay đổi giao thức Flower.

Tensor data trong format v1 được ghi little-endian. Khi đọc, byte được đổi về dtype native của máy nhận; bfloat16 được xử lý qua biểu diễn uint16. Header số nguyên vẫn dùng big-endian theo đặc tả hiện có. Các quy tắc này tạo cơ sở cho payload nhất quán với cùng state_dict, dtype và shape; chưa khẳng định đã kiểm chứng trên máy big-endian.

Unit test và kiểm tra round-trip trọng số thực tế đã chạy trên host little-endian. Đã có test byte-level little-endian và mô phỏng receiver big-endian; chưa chạy trên máy big-endian thật. Đã kiểm tra trao đổi package G3/G4 qua TCP loopback; chưa tích hợp Flower hoặc chạy huấn luyện FL giữa các tiến trình/máy riêng.

Payload nhị phân được tạo bởi hàm `serialize_weights(state_dict)` tuân theo cấu trúc có thứ tự byte cố định như sau:

| Offset (Byte) | Tên trường | Kiểu dữ liệu / Kích thước | Mô tả |
|---|---|---|---|
| `0` đến `3` | Magic Header | `4s` (`b"SGOD"`) | Chuỗi byte cố định dùng để nhận diện payload trọng số mô hình SGOD. |
| `4` đến `7` | Format Version | Big-endian `uint32` (4 byte) | Phiên bản định dạng tuần tự hóa, hiện tại là `1`. |
| `8` đến `39` | Integrity Checksum | 32 byte | SHA-256 trên `[Metadata Length][Metadata JSON Bytes][Tensor Data Bytes]`; không bao gồm trường checksum trong header. |
| `40` đến `43` | Metadata Length | Big-endian `uint32` (4 byte) | Độ dài tính bằng byte của chuỗi JSON metadata. |
| `44` đến `43 + N` | JSON Metadata | `N` byte UTF-8 | Thông tin mô tả các tensor trong payload. |
| Từ `44 + N` trở đi | Tensor Data | Little-endian | Các vùng dữ liệu tensor được nối theo thứ tự từ điển của tên tensor, độc lập endianness máy gửi. |

Trong đó, `N` là độ dài metadata tính bằng byte.

### 2.1. Nguyên tắc thiết kế

- Sử dụng Magic Header để nhận diện định dạng payload.
- Sử dụng Format Version để hỗ trợ phân biệt các phiên bản định dạng.
- Sử dụng metadata để lưu tên, dtype, shape và độ dài dữ liệu của từng tensor.
- Sắp xếp tên tensor theo thứ tự từ điển trước khi ghi dữ liệu.
- Sử dụng SHA-256 để phát hiện payload bị thay đổi hoặc hư hỏng.
- Không sử dụng cơ chế giải tuần tự hóa đối tượng Python tùy ý như `pickle` cho định dạng trọng số này.

---

## 3. Cấu trúc Metadata (Canonical JSON)

Metadata JSON được chuẩn hóa nhằm đảm bảo kết quả tuần tự hóa không phụ thuộc vào thứ tự key trong dictionary.

Các nguyên tắc chuẩn hóa:

- Mã hóa bằng UTF-8.
- Sắp xếp key theo thứ tự từ điển (`sort_keys=True`).
- Sử dụng dấu phân tách rút gọn (`separators=(",", ":")`) để loại bỏ khoảng trắng không cần thiết.
- Không cho phép các giá trị `NaN`, `Inf` và `-Inf` trong metadata (`allow_nan=False`).
- Danh sách tensor được sắp xếp theo tên tensor trước khi tạo metadata.

### 3.1. Ví dụ cấu trúc Metadata

```json
{
  "version": 1,
  "tensors": [
    {
      "name": "fc.bias",
      "dtype": "float32",
      "shape": [2],
      "byte_length": 8
    },
    {
      "name": "fc.weight",
      "dtype": "float32",
      "shape": [2, 2],
      "byte_length": 16
    }
  ]
}
```

Các trường thông tin:

| Trường | Ý nghĩa |
|---|---|
| `version` | Phiên bản metadata. |
| `tensors` | Danh sách tensor trong payload. |
| `name` | Tên tensor trong `state_dict`. |
| `dtype` | Kiểu dữ liệu của tensor. |
| `shape` | Kích thước tensor. |
| `byte_length` | Số byte dữ liệu của tensor. |

---

## 4. Các kiểu dữ liệu Tensor được hỗ trợ (Allowlist)

Deserializer sử dụng danh sách cho phép (allowlist) các kiểu dữ liệu PyTorch nhằm giới hạn các kiểu tensor có thể được khôi phục.

### 4.1. Các kiểu dữ liệu được hỗ trợ

| PyTorch dtype | Tên trong Metadata |
|---|---|
| `torch.float32` | `float32` |
| `torch.float64` | `float64` |
| `torch.float16` | `float16` |
| `torch.bfloat16` | `bfloat16` |
| `torch.int32` | `int32` |
| `torch.int64` | `int64` |
| `torch.int16` | `int16` |
| `torch.int8` | `int8` |
| `torch.uint8` | `uint8` |
| `torch.bool` | `bool` |

### 4.2. Các trường hợp bị từ chối

Các loại tensor sau không được hỗ trợ:

- Tensor thưa (Sparse Tensor – `is_sparse`).
- Tensor lượng tử hóa (Quantized Tensor – `is_quantized`).
- Tensor lồng nhau (Nested Tensor – `is_nested`).
- Các kiểu dữ liệu không nằm trong allowlist, ví dụ `complex64`.

Các trường hợp không được hỗ trợ sẽ phát sinh ngoại lệ `SerializationError`.

---

## 5. Cơ chế tuần tự hóa và khôi phục Tensor trên CPU

### 5.1. Quá trình tuần tự hóa

Trong quá trình tuần tự hóa, module thực hiện các bước:

1. Tiếp nhận `state_dict` chứa các tensor PyTorch.
2. Kiểm tra kiểu dữ liệu đầu vào và dtype của từng tensor.
3. Tách tensor khỏi computational graph bằng `.detach()`.
4. Chuyển tensor về CPU bằng `.cpu()`.
5. Đảm bảo dữ liệu có bố cục liên tục trong bộ nhớ bằng `.contiguous()`.
6. Sắp xếp tensor theo tên.
7. Tạo metadata JSON chuẩn hóa.
8. Chuyển dữ liệu tensor thành byte và nối vào payload.
9. Tính SHA-256 checksum trên phần metadata length, metadata bytes và tensor data bytes.
10. Tạo payload nhị phân hoàn chỉnh theo định dạng v1.

### 5.2. Quá trình giải tuần tự hóa

Deserializer thực hiện:

1. Kiểm tra kiểu dữ liệu payload.
2. Kiểm tra Magic Header.
3. Kiểm tra Format Version.
4. Đọc metadata length.
5. Phân tích metadata JSON.
6. Kiểm tra cấu trúc và thông tin của từng tensor.
7. Tính lại SHA-256 checksum và so sánh với checksum trong payload.
8. Khôi phục dữ liệu tensor trên CPU bằng `torch.frombuffer()`.
9. Sao chép dữ liệu và định hình lại tensor theo shape được mô tả trong metadata.
10. Trả về dictionary chứa các tensor đã khôi phục.

### 5.3. Các trường hợp đặc biệt

Module hỗ trợ kiểm tra và xử lý:

- Tensor vô hướng (scalar tensor, shape `[]`).
- Tensor có kích thước bằng 0 phần tử, ví dụ shape `[0, 5]`.
- Tensor có bố cục bộ nhớ không liên tục trước khi tuần tự hóa, thông qua bước chuẩn hóa bằng `.contiguous()`.

---

## 6. Xử lý lỗi và ngoại lệ

Module sử dụng lớp ngoại lệ tùy chỉnh:

```python
src.federated.serialization.SerializationError
```

Các trường hợp lỗi chính được xử lý:

| STT | Trường hợp | Cách xử lý |
|---|---|---|
| 1 | `state_dict` rỗng | Phát sinh `SerializationError`. |
| 2 | Đầu vào không phải dictionary | Phát sinh `SerializationError`. |
| 3 | Giá trị trong dictionary không phải tensor | Phát sinh `SerializationError`. |
| 4 | Dtype không được hỗ trợ | Phát sinh `SerializationError`. |
| 5 | Tensor sparse, quantized hoặc nested | Phát sinh `SerializationError`. |
| 6 | Metadata chứa NaN hoặc Infinity | Từ chối tuần tự hóa hoặc giải tuần tự hóa. |
| 7 | Payload không phải bytes | Phát sinh `SerializationError`. |
| 8 | Magic Header không hợp lệ | Từ chối payload. |
| 9 | Version không được hỗ trợ | Từ chối payload. |
| 10 | Payload bị cắt cụt | Phát hiện lỗi cấu trúc payload. |
| 11 | SHA-256 checksum không khớp | Từ chối payload. |
| 12 | Dữ liệu byte thừa sau khi phân tích tensor | Từ chối payload. |
| 13 | Metadata thiếu trường bắt buộc | Từ chối payload. |
| 14 | Metadata chứa tên tensor trùng lặp | Từ chối payload. |
| 15 | Độ dài dữ liệu tensor không khớp metadata | Từ chối payload. |

Checksum SHA-256 được sử dụng để phát hiện thay đổi hoặc hư hỏng dữ liệu. Đây là cơ chế kiểm tra tính toàn vẹn, không phải chữ ký số hoặc cơ chế xác thực danh tính bên gửi.

---

## 7. Giao diện API công khai (Public API)

Các API được triển khai tại:

```text
src/federated/serialization.py
```

| API | Kiểu dữ liệu trả về | Chức năng |
|---|---|---|
| `serialize_weights(state_dict)` | `bytes` | Chuyển dictionary trọng số PyTorch thành payload nhị phân. |
| `deserialize_weights(payload)` | `Dict[str, torch.Tensor]` | Khôi phục payload thành dictionary tensor trên CPU. |
| `SerializationError` | Exception | Ngoại lệ tùy chỉnh khi phát hiện dữ liệu không hợp lệ. |

Khai báo kiểu dữ liệu:

```python
serialize_weights(
    state_dict: Dict[str, torch.Tensor]
) -> bytes

deserialize_weights(
    payload: bytes
) -> Dict[str, torch.Tensor]
```

---

## 8. Unit Test và hướng dẫn thực thi

Các unit test được lưu tại:

```text
tests/unit/federated/test_serialization.py
```

### 8.1. Các nhóm kiểm thử

Các unit test tập trung vào:

- Kiểm tra tuần tự hóa và giải tuần tự hóa với tensor hợp lệ.
- Kiểm tra tính xác định của payload.
- Kiểm tra sự độc lập với thứ tự chèn key trong dictionary.
- Kiểm tra dtype, shape và giá trị tensor sau round-trip.
- Kiểm tra nhiều tensor trong cùng một `state_dict`.
- Kiểm tra scalar tensor.
- Kiểm tra tensor có kích thước bằng 0 phần tử.
- Kiểm tra đầu vào không hợp lệ.
- Kiểm tra dtype không được hỗ trợ.
- Kiểm tra Magic Header và Version không hợp lệ.
- Kiểm tra payload bị cắt cụt.
- Kiểm tra checksum không khớp.
- Kiểm tra dữ liệu byte thừa.
- Kiểm tra metadata không hợp lệ.

### 8.2. Cách thực thi

Thực hiện từ thư mục gốc repository:

```bash
python -m pytest tests/unit/federated/test_serialization.py -v
```

### 8.3. Kết quả Unit Test

Theo kết quả thực thi đã ghi nhận:

| Chỉ số | Kết quả |
|---|---:|
| Tổng số test | 15 |
| Test thành công | 15 |
| Test thất bại | 0 |
| Trạng thái | PASS |

Kết quả cho thấy các unit test hiện có đều thực thi thành công với dữ liệu kiểm thử được xây dựng.

Lưu ý: Kết quả 15/15 phản ánh phạm vi các test đã triển khai, không đồng nghĩa với việc đã kiểm chứng mọi tình huống có thể xảy ra khi trao đổi trọng số trong hệ thống FL thực tế.

### 8.4. Kiểm thử kết hợp với các thành phần FL

Chạy từ thư mục gốc repository:

```bash
python -m pytest tests/unit/federated/ tests/test_fl_server.py tests/w04_b3/test_local_client.py -v
```

Kết quả của lệnh kết hợp:

| Nhóm kiểm thử | Số test | Kết quả |
|---|---:|---|
| Serialization | 15 | PASS |
| Endian byte-level / receiver simulation | 2 | PASS |
| Package Adapter | 4 | PASS |
| TCP loopback G3/G4 | 1 | PASS |
| FL Server | 29 | PASS |
| Local Client | 5 | PASS |
| **Tổng cộng** | **56** | **PASS** |

Đây là kết quả của lệnh kiểm thử kết hợp, không phải 56 test riêng của C3. Hai test endian kiểm tra byte little-endian và mô phỏng receiver big-endian; chúng không thay thế chạy trên máy big-endian thật. Test TCP loopback trao đổi G3/G4 qua socket trong cùng tiến trình. Log: `results/weights_serialization/fl_combined_test_results.txt`.

---

## 9. Kiểm tra tương thích với thành phần thực tế từ nhóm A và nhóm B

Sau giai đoạn phát triển độc lập, module được kiểm tra bổ sung với các thành phần được báo cáo là đã cung cấp từ nhóm A và nhóm B.

### 9.1. Thành phần sử dụng

**Nhóm A – Model Architecture & Checkpoints**

Checkpoint được sử dụng:

```text
checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt
```

Mô hình được báo cáo là MLP sử dụng các lớp Linear, LayerNorm và Classifier.

**Nhóm B – FL Server & Client Core**

Thành phần FL được dùng để lấy state thực tế trong kiểm tra:

```text
src/fl/server.py
```

Thành phần `FLServer` cung cấp `global_state` chứa trọng số mô hình để đưa vào serializer.

### 9.2. Kiểm thử Round-Trip với trọng số thực tế

Quá trình kiểm thử sử dụng `FLServer.global_state` làm đầu vào cho hàm `serialize_weights()`.

Đoạn mã kiểm thử:

```python
from src.federated.serialization import (
    serialize_weights,
    deserialize_weights,
)
from src.fl.server import FLServer
from pathlib import Path
import torch

server = FLServer(
    task_id="sgod-w04-integration",
    checkpoint_path=Path(
        "checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt"
    ),
    min_fit_clients=2
)

payload = serialize_weights(server.global_state)
recovered = deserialize_weights(payload)

assert recovered.keys() == server.global_state.keys()
for name, original in server.global_state.items():
    restored = recovered[name]
    assert restored.dtype == original.dtype, name
    assert restored.shape == original.shape, name
    assert torch.equal(restored, original), name

print(
    "Successfully serialized and deserialized "
    "FLServer global_state! Tensors:",
    len(recovered)
)
```

### 9.3. Kết quả kiểm thử

Output được ghi nhận:

```text
Successfully serialized and deserialized FLServer global_state! Tensors: 10
```

Kết quả cho thấy module đã thực hiện thành công quá trình tuần tự hóa và giải tuần tự hóa với `FLServer.global_state`. Đoạn kiểm tra đối chiếu tập khóa, dtype, shape và giá trị từng tensor trước/sau round-trip; số lượng khôi phục là 10 tensor.

### 9.4. Phạm vi xác nhận

Kết quả kiểm thử này cung cấp bằng chứng về khả năng xử lý trọng số mô hình thực tế thông qua giao diện `FLServer.global_state`.

Tuy nhiên, cần phân biệt hai phạm vi:

- **Đã kiểm tra:** Serialize và deserialize trọng số thực tế lấy từ `FLServer.global_state`, sau đó đối chiếu khóa, dtype, shape và giá trị của từng tensor.
- **Đã kiểm tra giới hạn:** G3/G4 được gửi và nhận qua TCP loopback trong cùng tiến trình.
- **Chưa xác nhận:** Huấn luyện FL end-to-end qua Flower hoặc qua các tiến trình/máy riêng. TCP loopback chưa kiểm tra tích hợp với Flower/gRPC/REST hay triển khai thực tế.

Vì vậy, kết quả hiện tại chứng minh package G3/G4 truyền nhận được qua TCP loopback và trọng số thực tế round-trip được. Đây chưa phải kiểm thử huấn luyện FL end-to-end qua Flower hoặc giữa các tiến trình/máy riêng.

---

## 10. Giới hạn sử dụng và yêu cầu tích hợp còn lại

### 10.1. Các giới hạn hiện tại

- Module hiện hỗ trợ các dtype nằm trong allowlist đã xác định.
- Tensor được khôi phục trên CPU; việc chuyển sang thiết bị GPU do thành phần sử dụng thực hiện nếu cần.
- Module tập trung vào tuần tự hóa và giải tuần tự hóa trọng số, không thực hiện huấn luyện mô hình hoặc tổng hợp trọng số Federated Learning.
- Đã kiểm tra TCP loopback cho package G3/G4; chưa có bằng chứng kiểm thử huấn luyện FL end-to-end qua Flower hoặc giữa các tiến trình/máy riêng.
- Tensor payload đã được chuẩn hóa little-endian; byte-level và receiver big-endian mô phỏng đã PASS. Chưa có kiểm thử trên máy big-endian thật, nên xác nhận thực nghiệm xuyên nền tảng vẫn còn mở.

### 10.2. Phối hợp interface với nhóm A

- Định dạng byte `sgod-torch-bin-v1` và quy ước `weights_sha256` vẫn cần A2/A1 xác nhận; `docs/model_interface.md` hiện còn trạng thái `PENDING_C3_A2_A1`.
- Cung cấp và duy trì kiến trúc `nn.Module` của mô hình IDS.
- Thống nhất cấu trúc `state_dict` dùng chung giữa các thành phần.
- Xác nhận các dtype và cấu trúc tensor được sử dụng trong mô hình nằm trong phạm vi hỗ trợ của serializer.
- Thông báo khi kiến trúc hoặc tên tensor thay đổi để các thành phần liên quan có thể cập nhật.

### 10.3. Tích hợp transport layer với nhóm B

- C3 đã cung cấp package adapter G3/G4 để đóng gói/giải mã metadata package và trường `weights` dạng bytes.
- Nhóm B tích hợp package adapter vào transport layer thực tế (Flower/gRPC/REST) và thống nhất cơ chế vận chuyển bytes.
- Package adapter G3/G4 đã được kiểm tra qua TCP loopback bằng socket giữa hai thread trong cùng tiến trình. Chưa kiểm tra truyền nhận giữa các tiến trình hoặc tích hợp Flower/gRPC/REST.
- Kiểm tra end-to-end quá trình gửi và nhận trọng số giữa Client và Server qua transport layer.
- Xác nhận checksum được kiểm tra trước khi trọng số nhận được được sử dụng.

---

## 11. Kết luận

Task SGOD-P2-W04-C3 đã triển khai module tuần tự hóa và giải tuần tự hóa trọng số mô hình PyTorch theo định dạng nhị phân có phiên bản.

Module cung cấp các thành phần chính:

- Định dạng nhị phân SGOD v1.
- Metadata JSON chuẩn hóa.
- Allowlist cho các kiểu dữ liệu tensor.
- Cơ chế kiểm tra tính toàn vẹn bằng SHA-256.
- Cơ chế khôi phục tensor trên CPU.
- Xử lý các trường hợp payload không hợp lệ.
- Unit test cho các trường hợp hợp lệ và dữ liệu biên.

Kết quả kiểm thử được ghi nhận gồm:

- 15/15 test serialization thành công.
- 4/4 test package adapter thành công.
- 2/2 test byte-level endian và mô phỏng receiver big-endian thành công.
- 1/1 test trao đổi package G3/G4 qua TCP loopback thành công.
- 29/29 test thuộc FL Server thành công.
- 5/5 test thuộc Local Client thành công.
- Tổng cộng 56/56 test trong lệnh kiểm thử kết hợp đều PASS.

Đây là kết quả của lệnh kiểm thử kết hợp, không phải 56 test riêng của C3. Ngoài ra, module đã được kiểm tra với trọng số mô hình thực tế thông qua `FLServer.global_state`; 10 tensor khớp khóa, dtype, shape và giá trị sau round-trip.

C3 đã cung cấp serializer, package adapter G3/G4 và kiểm thử TCP loopback. Các bước còn lại là xác nhận trên máy big-endian thật và tích hợp/kiểm tra huấn luyện FL qua transport layer thực tế.

---

## 12. Bàn giao

### Deliverables

- [x] Module serialization/deserialization.
- [x] Định dạng nhị phân có version.
- [x] Canonical JSON metadata.
- [x] Allowlist cho dtype tensor.
- [x] Cơ chế SHA-256 checksum.
- [x] Xử lý lỗi bằng `SerializationError`.
- [x] Unit test cho các trường hợp hợp lệ và dữ liệu biên.
- [x] Kiểm thử round-trip với tensor giả lập.
- [x] Kiểm thử bổ sung với trọng số thực tế từ `FLServer.global_state`.
- [x] Unit test round-trip package adapter G3/G4.
- [x] Kiểm thử TCP loopback trao đổi package G3/G4.
- [x] Tài liệu đặc tả và hướng dẫn thực thi.
- [x] Kiểm thử byte-level little-endian và mô phỏng receiver big-endian.
- [ ] Kiểm thử trên máy big-endian thật.
- [ ] Kiểm thử huấn luyện FL end-to-end qua Flower hoặc giữa các tiến trình/máy riêng.
- [ ] Reviewer A4 review và xác nhận nghiệm thu.

### Các hạng mục cần xác nhận

| Hạng mục | Trạng thái |
|---|---|
| G3/G4 qua TCP loopback | PASS (cùng tiến trình) |
| FL end-to-end qua Flower / nhiều tiến trình | Chưa xác nhận |
| Kiểm thử byte-level little-endian / mô phỏng receiver big-endian | PASS |
| Kiểm thử trên máy big-endian thật | Chưa xác nhận |

### Reviewer

- Reviewer đề xuất: A4.
- Trạng thái review: Chưa xác nhận.

### Trạng thái Task

**Đã hoàn thành phần triển khai serializer/deserializer và kiểm thử round-trip trong phạm vi hiện tại. Đang chờ xác nhận review và tiếp tục phối hợp tích hợp giao tiếp FL Client/Server.**

---

## 13. Blocker, giả định và các vấn đề cần xác nhận

### 13.1. Blocker và vấn đề còn tồn tại

| STT | Vấn đề | Ảnh hưởng | Trạng thái |
|---|---|---|---|
| 1 | Chưa kiểm thử huấn luyện FL end-to-end qua Flower hoặc giữa các tiến trình/máy riêng | TCP loopback mới xác nhận trao đổi package G3/G4 trong cùng tiến trình | Chờ tích hợp transport thực tế với nhóm B |
| 2 | Chưa chạy trên host big-endian thật | Byte-level little-endian và receiver big-endian mô phỏng đã PASS; chưa xác nhận bằng máy big-endian thật | Chạy trên host big-endian khi có môi trường phù hợp |
| 3 | Chưa có xác nhận nghiệm thu từ reviewer A4 | Chưa hoàn tất bước review task | Chờ review |

### 13.2. Giả định

| STT | Giả định | Cơ sở sử dụng | Ghi chú |
|---|---|---|---|
| 1 | `state_dict` là cấu trúc đầu vào thống nhất cho module | Thiết kế API của C3 | Cần duy trì thống nhất với nhóm A và B |
| 2 | Các tensor cần trao đổi thuộc allowlist dtype | Phạm vi hỗ trợ của serializer | Dtype ngoài allowlist cần được thống nhất trước |
| 3 | Tensor được khôi phục trên CPU trước khi chuyển sang thiết bị tính toán khác | Thiết kế deserializer hiện tại | Thành phần sử dụng chịu trách nhiệm chuyển thiết bị nếu cần |
| 4 | SHA-256 được sử dụng để kiểm tra tính toàn vẹn payload | Định dạng nhị phân v1 | Không thay thế cơ chế xác thực hoặc chữ ký số |

### 13.3. Quyết định cần mentor/reviewer xác nhận

- Xác nhận định dạng nhị phân v1 và cấu trúc metadata có thể sử dụng làm giao diện chung giữa các nhóm.
- Xác nhận danh sách dtype được hỗ trợ có đáp ứng kiến trúc mô hình IDS hay không.
- Thống nhất cách tích hợp serializer vào payload trao đổi giữa FL Client và FL Server.
- Xác nhận phạm vi kiểm thử cần có để nghiệm thu phần tích hợp.
- Review kết quả unit test và kiểm thử round-trip với trọng số thực tế.

### 13.4. Ghi chú

Kết quả kiểm thử được ghi nhận trong báo cáo phản ánh phạm vi triển khai và các lần chạy đã cung cấp. TCP loopback chỉ xác nhận trao đổi package trong cùng tiến trình; huấn luyện FL qua Flower/nhiều tiến trình và kiểm thử trên host big-endian thật vẫn chưa được xác nhận.

### 13.5. SGOD-P2-W06-C3 — Kiểm tra định dạng weights khi model thay đổi và version mismatch

**Owner:** C3 · **Reviewer đề xuất:** A4 · **REQ:** REQ-05 · **Cập nhật:** 24/12/2026

#### Kết luận kỹ thuật

`FORMAT_VERSION=1` (`sgod-torch-bin-v1`) là phiên bản **định dạng byte**, không phải phiên bản kiến trúc. Metadata FL giữ riêng `model_id`, `model_version` và `model_signature`. Vì vậy format v1 có thể tuần tự hóa state dict của nhiều kiến trúc; nhưng việc giải mã thành công **không** có nghĩa các kiến trúc tương thích để nạp hoặc FedAvg.

Deserializer sắp xếp tên tensor theo thứ tự từ điển. Trước khi nạp model/tổng hợp, bên nhận phải khôi phục thứ tự state dict theo model và kiểm tra model ID, version, signature, key, shape, dtype và hash.

#### Bằng chứng trên checkpoint thật

| Checkpoint | Model/version | Input/profile | Số tensor | Signature (đầu 12 ký tự) | Kết quả format v1 |
|---|---|---|---:|---|---|
| W05 baseline | `mlp_baseline` / `1.0.0` | `frame_2d` / 23f | 10 | `c369136622b4` | Round-trip PASS |
| W06 CNN | `cnn1d_seq` / `2.0.0` | `sequence_3d` / 23f | 14 | `d65c897f2fb9` | Round-trip PASS |
| W06 LSTM | `lstm_seq` / `2.0.0` | `sequence_3d` / 23f | 14 | `e79791aec7b1` | Round-trip PASS |

Test xác minh checkpoint frozen, sau đó encode/decode và đối chiếu model ID/version/signature, tên và thứ tự khóa sau reorder, dtype `float32`, shape và từng giá trị tensor. Kết quả này xác nhận serializer dùng được với state dict của cả MLP và hai model sequence; **không** xác nhận sequence model đã chạy qua FL aggregation.

#### Kiểm tra mismatch và kết quả test

- `tests/test_fl_server.py::test_wrong_model_version_is_rejected`: server từ chối update có version khác phiên hiện hành bằng `MODEL_VERSION_MISMATCH`.
- Cùng bộ regression kiểm tra model signature, shape/dtype, hash, package transport, serialization và TCP loopback.
- **Kết quả cũ:** 58 passed trước khi nối CNN vào runner/server.
- **Kết quả hiện tại:** 65 passed, 1 cảnh báo deprecation từ pytest/anyio; gồm mismatch test trên server CNN và smoke 1 round CNN qua runner. Lệnh tái lập và log đã được cập nhật tại `results/c3/week06/c3_w06_weight_compatibility_tests.txt`; đường dẫn môi trường cá nhân được thay bằng `<PYTHON_ENV>`.

Lệnh tái lập:

```powershell
python -m pytest tests\unit\federated\test_serialization.py tests\unit\federated\test_fl_transport.py tests\unit\federated\test_serialization_endian.py tests\unit\federated\test_fl_tcp_loopback.py tests\unit\federated\test_model_change_compatibility.py tests\test_fl_server.py -q
```

#### Đối chiếu B1 W06 và phạm vi FL

B1 W06 đã merge vào `main` qua PR #52 (`3cb37e9`); partition manifests, phân phối client, runbook và kết quả FL sơ bộ đã có trong repo. Kết quả tại `results/w06_prelim_scaled/` gồm 4 kịch bản × 3 seed, chạy **2% train và 10% validation** với checkpoint MLP W05; đây là kết quả thu nhỏ để kiểm tra pipeline, **không phải kết quả FL chính thức/đủ dữ liệu**.

B3 W06 đã được merge vào `main` qua PR #59 (`c66d4e6`) và cung cấp:

- `scripts/w06_run_fl_rounds.py` chạy nhiều round, ghi metrics global theo round và metrics từng client/round.
- Tái sử dụng `src/integration/fl_e2e_bridge.py`, G3/G4 transport C3, `FLServer` và `FedAvg`.
- Schema log dùng chung trong `run_config.json`, `round_metrics.csv`, `client_round_metrics.csv`, `confusion/`, `best_round.json`, `best_global_state.pt`, `round_history_c2.json` và `final_test.json`.
- Đầu ra smoke 3 round đã có trong `outputs/w06_b3/scaled_smoke/`: IID và Non-IID `alpha=0.5 nsiid`, seed 42, không có round thất bại hoặc update bị từ chối.
- Unit test B3: 10 tests pass trong `outputs/w06_b3/test_results.txt`.

Smoke hiện chứng minh end-to-end MLP bridge B2/B3 -> C3 transport -> C2 FedAvg ở phạm vi dữ liệu thu nhỏ. Artifact không thay thế thí nghiệm đầy đủ và không chứng minh CNN/LSTM W06 đã tham gia FL. A3 vẫn cần xác nhận kịch bản Non-IID chính là `label_K5_a0.5_nsiid_seed42` hay Dirichlet thuần `label_K5_a0.5_seed42`.

Theo xác nhận của nhóm ngày 24/12/2026, model FL W06 được chọn là 1D-CNN 23f (`cnn1d_seq`, version `2.0.0`, sequence length 16). Đã nối adapter sequence vào runner/bridge: lấy `source_line` từ metadata B1, dựng causal sequence bằng preprocessing W06-A2, khởi tạo C2 server bằng verifier checkpoint sequence, rồi round-trip G3/G4 qua C3 và aggregate state dict CNN bằng FedAvg. Kiểm thử end-to-end 1 round trên dữ liệu synthetic đã PASS; đây là kiểm chứng tích hợp, **chưa phải** kết quả FL trên partition HCRL thật.

#### Đối chiếu kết quả A3 và nguồn cấu hình

Đối với kết quả đối chứng mô hình, dùng báo cáo chính thức [A3_W06_Model_Comparison_Report.md](../../reports/a3/week06/A3_W06_Model_Comparison_Report.md) và artifact `results/w06_a3/` làm nguồn chuẩn:

- Đối chứng công bằng đã hoàn tất trên 15.002 mẫu Test HCRL, 18/18 lượt observed, cùng seed 42/43/44 và hồ sơ 23f/22f.
- `1D-CNN (23f)` là ứng viên hiệu năng tốt nhất theo Macro-F1 tổng thể và Benign FPR trong báo cáo A3.
- `LSTM (23f/22f)` có kết quả cạnh tranh nhưng `23f` dao động lớn hơn giữa các seed.
- Hạn chế 22f được nêu rõ: đây không phải 22f hoàn toàn độc lập CAN ID vì vẫn giữ các đặc trưng thời gian liên quan CAN ID.

Theo quyết định nhóm đã cung cấp, [experiment_config_w06.json](../../configs/w06/experiment_config_w06.json) hiện chọn checkpoint 1D-CNN 23f `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt`, `sequence_3d`, sequence length 16. LSTM vẫn chỉ có bằng chứng serialization, chưa được chọn làm model FL. Batch size, learning rate, `min_fit_clients`, `init` và Non-IID scenario vẫn mang trạng thái đề xuất/chờ chốt; không tự đổi các giá trị đó.

#### Trạng thái bàn giao / việc còn thiếu

| Hạng mục | Trạng thái |
|---|---|
| Format version và round-trip trên checkpoint MLP/CNN/LSTM thật | PASS |
| Từ chối sai `model_version` ở FL validator | PASS |
| Partition và kết quả FL thu nhỏ của B1 | Đã merge; kết quả thu nhỏ, cần ghi rõ giới hạn |
| Runner nhiều round và schema log của B3 | PASS cho MLP W05; runner hiện hỗ trợ thêm CNN `sequence_3d` |
| CNN qua sequence preprocessing, C3 G3/G4, C2 validator và FedAvg | PASS trên 1-round synthetic integration test |
| Xác nhận A3 về Non-IID `nsiid` hay Dirichlet thuần | Cần xác nhận |
| FL đầy đủ CNN trên export HCRL thật với config đã khóa | Chưa có artifact chính thức trong repo |
| CNN Docker smoke | Runbook đã có; cần log chạy Docker để nghiệm thu |
| Reviewer A4 | Chờ review |

**DoD C3:** Phần xác minh serialization/version mismatch và đường tích hợp CNN đã có test tái lập. Chỉ đánh dấu hoàn tất thí nghiệm FL W06 sau khi chốt các tham số/scenario còn đề xuất, chạy CNN trên export HCRL thật và lưu log; serializer không tự làm tương thích hai kiến trúc khác nhau.

#### Hướng dẫn tái lập cho reviewer

Reviewer C3 có thể chạy kiểm thử và xem bước nào đã/chưa đạt theo [C3_W06_REPRODUCIBILITY.md](../c3/week06/C3_W06_REPRODUCIBILITY.md). Tài liệu riêng chứa:

- Lệnh chạy unit test C3/B3/A3;
- Cách tạo export IID/Non-IID và global val/test;
- Lệnh smoke và thí nghiệm FL đầy đủ;
- Cách lưu log không lộ đường dẫn máy cá nhân;
- Danh sách artifact và giới hạn nghiệm thu.
