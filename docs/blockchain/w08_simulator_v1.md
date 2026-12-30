# SGOD-P3-W08-C3 — Simulator sổ cái hash có phân quyền v1

## Trạng thái và phạm vi

Đây là simulator chạy cục bộ, lưu trong bộ nhớ, dùng để kiểm tra hợp đồng ghi nhận hash của SGOD. Nhóm chưa chọn Fabric vì quyết định nền tảng đang chờ mentor xem xét. Module được ghi rõ là mock: không có mạng blockchain, cơ chế đồng thuận, danh tính mật mã, lưu trữ bền vững hay tính cuối cùng của giao dịch.

Simulator hỗ trợ ghi và đọc hash của update, danh sách cho phép dịch vụ/participant, tính hash metadata xác định, xử lý update trùng/gửi lại và xác minh metadata đọc được. Đây chưa phải tích hợp blockchain production.

## Hợp đồng hash và metadata dùng trong prototype

Simulator triển khai đề xuất contract-v2 hiện tại trong `hash_contract.md`:

- `weights_hash` dùng lại digest C2 `compute_state_dict_sha256()`. Không thay bằng checksum của serializer hoặc hash của payload truyền tải.
- Các hàm W04/C2, W05 và W08-A2 hiện có đều duyệt key của state dict theo thứ tự đã sắp xếp. Test so sánh các implementation xác nhận cùng tensor cho cùng digest, kể cả khi đảo thứ tự chèn key. Báo cáo tương thích B2 vẫn đánh dấu đây là xung đột và cần được đối chiếu lại.
- `metadata_hash` là SHA-256 của byte UTF-8 từ JSON gọn, sắp xếp key (`ensure_ascii=False`), gồm các trường contract-v2 bắt buộc và trường tùy chọn đang xuất hiện. Loại trừ `metadata_hash`, `signature`, ID server/giao dịch và timestamp của receipt.
- `serialization_version` là `sgod-torch-bin-v1`, tương ứng phiên bản header nhị phân `1`.
- Adapter G4 ánh xạ `client_id` sang `participant_id` và `submitted_at_utc` sang `timestamp`.
- `model_signature` chưa được đưa vào metadata hash vì danh sách trường v2 hiện tại không có trường này. A1/A4/mentor cần chốt đây là quyết định hợp đồng.
- Timestamp phải có múi giờ UTC. `num_samples` phải lớn hơn 0; `round_id` phải là số nguyên không âm.

Đây là các giả định prototype dựa trên bản nháp và yêu cầu đe dọa W08-A1/A4, chưa phải lựa chọn production được mentor phê duyệt. Báo cáo tương thích B2 ghi nhận sáu golden vector PASS; file vector thô chưa có trong checkout nên chưa thể tự chạy lại toàn bộ. Nếu nhóm đổi hợp đồng, cần cập nhật đồng bộ phiên bản contract và simulator.

## Quyền truy cập và xử lý trùng lặp

- Mỗi simulator được cấu hình danh sách dịch vụ được phép ghi, reader được phép đọc và participant được phép gửi theo từng task.
- Gửi lại y hệt metadata chuẩn hóa cho `(task_id, update_id)` đã có sẽ trả receipt mô phỏng ban đầu.
- Từ chối update thứ hai có nội dung khác từ cùng participant trong cùng `(task_id, round_id)`.
- Từ chối dùng lại `update_id` với metadata khác hoặc dùng lại nonce cho update khác trong cùng phạm vi `(task_id, participant_id)`.
- Receipt như `simtx-00000001` chỉ là nhãn tuần tự cục bộ, không phải transaction ID của blockchain.
- Ledger trong bộ nhớ mất dữ liệu khi tiến trình kết thúc.

## Chạy kiểm thử

Chạy từ thư mục gốc repository:

```powershell
py -3.12 -m unittest tests.blockchain.test_simulator -v
```

C2 phải chấp nhận G4 update trước khi ứng dụng ghi nhận update. `metadata_from_client_update()` tự tính lại digest canonical của weights và từ chối nếu không khớp; hàm này không thay thế kiểm tra model, round, shape, dtype hoặc participant của C2.

## Giới hạn kết luận

Simulator chứng minh module có thể kiểm tra cấu trúc metadata đề xuất, chấp nhận hash record hợp lệ, truy xuất record và phát hiện metadata bị đổi so với bản ghi cục bộ. Hash khớp chỉ chứng minh dữ liệu bằng với digest đã ghi. Nó không chứng minh update lành tính, không phát hiện model poisoning và không cung cấp đồng thuận/tính cuối cùng.

Các kịch bản tấn công đo trong W08-A2 cho thấy kiểm tra toàn vẹn hash và độ bền vững của mô hình là hai phần kiểm tra riêng. C3 ledger cố ý chấp nhận update có hash được tính đúng mà không kết luận update lành tính; các phép đo L2/L3 và quyết định cách ly nằm ngoài phạm vi C3.

Trước khi gọi đây là tích hợp hoàn chỉnh, nhóm cần xem xét ánh xạ `weights_hash`, danh sách metadata (bao gồm `model_signature`), ánh xạ định dạng/phiên bản, nguồn đăng ký participant, nền tảng chain và mô hình lưu trữ/danh tính.

## Source và tài liệu tham chiếu

- Mã triển khai: `blockchain/simulator.py`
- Kiểm thử tự động: `tests/blockchain/test_simulator.py`
- Đề xuất hợp đồng: `docs/blockchain/hash_contract.md`
- Cài đặt và kiểm tra hash C2: `models/w04_a2/mlp_baseline.py`, `src/fl/validation.py`
- Hợp đồng package G4: `src/fl/contracts.py`
- Định dạng tuần tự hóa weights: `src/federated/serialization.py`
