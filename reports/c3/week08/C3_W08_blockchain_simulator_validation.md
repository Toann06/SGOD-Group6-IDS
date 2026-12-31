# SGOD-P3-W08-C3 — Kiểm định simulator và bàn giao

- **Owner slot:** C3
- **Reviewer đề xuất:** A4
- **Yêu cầu liên quan:** REQ-07
- **Ngày kiểm định:** 26/12/2026
- **Trạng thái:** Luồng ghi/đọc mock cục bộ và kiểm tra hợp đồng đã chạy; tích hợp blockchain thật và reviewer xác nhận còn chờ.

## Nội dung đã triển khai

- Thêm `blockchain/simulator.py`, mock sổ cái hash có phân quyền, chạy trong bộ nhớ.
- Thêm ánh xạ metadata G4 sang v2: ánh xạ `client_id` thành `participant_id`, `submitted_at_utc` thành timestamp UTC và tính lại digest canonical của state dict C2 trước khi tạo metadata.
- Kiểm tra metadata bắt buộc, phiên bản contract/hash/serialization được hỗ trợ, định dạng SHA-256, timestamp UTC, số mẫu dương, danh sách cho phép của dịch vụ/participant/reader và quy tắc chống gửi lại theo task.
- Gửi lại y hệt trả receipt mô phỏng ban đầu; nội dung khác khi dùng lại định danh/nonce hoặc participant gửi update thứ hai trong cùng round sẽ bị từ chối.
- Căn chỉnh JSON metadata với canonicalizer B2 (`ensure_ascii=False`), chạy lại golden vector chỉ gồm trường bắt buộc và bổ sung kiểm tra metadata Unicode.
- Bổ sung test giới hạn: weights bị poisoning nhưng digest được tính lại đúng vẫn có thể được ghi; C3 không kết luận weights lành tính.
- So sánh hàm hash W04/C2, W05 và W08-A2 khi đảo thứ tự chèn key; cả ba cho digest theo key đã sắp xếp giống nhau. Kết quả này chưa khớp với phân loại trong báo cáo B2 và cần được đối chiếu.
- Cập nhật ví dụ hợp đồng hash sang `sgod-torch-bin-v1`; ghi lại các giả định tạm thời của mock v2 và kế hoạch kiểm thử bảo mật.

## Bằng chứng kiểm thử

Kiểm thử tập trung cho simulator:

```text
py -3.12 -m unittest tests.blockchain.test_simulator -v
Ran 17 tests in 0.010s
OK
```

Kiểm thử kết hợp simulator, serialization W08-B2, hành vi W08-A2 và hồi quy FL:

```text
py -3.12 -m pytest tests\blockchain\test_simulator.py tests\federated\test_w08_canonical_serialization.py tests\w08_a2\test_w08_a2_weight_impact_probe.py tests\unit\federated\test_serialization.py tests\unit\federated\test_fl_transport.py tests\test_fl_server.py -q -p no:cacheprovider -k "not test_real_w08_a2_artifacts_when_present"
136 passed, 1 deselected, 1 warning in 8.15s
```

Lần chạy không lọc có **136 test qua và 1 test lỗi**. Test lỗi duy nhất là kiểm tra tính toàn vẹn artifact W08-A2 hiện có: cả 10 mục trong `results/w08_a2/SHA256SUMS.txt` đều khác file hiện tại; mục lệch đầu tiên là `docs/w08_a2/README.md`. Đây là vấn đề manifest release của A2; C3 không tạo lại hoặc sửa checksum đó. Khi chỉ bỏ qua test manifest này, bộ test kết hợp chạy qua.

Cảnh báo là deprecation hiện có trong dependency pytest (`CallSpec2`). Kiểm tra cú pháp Python và whitespace đều qua.

Các test bao gồm ghi/đọc/xác minh hợp lệ, vector metadata B2 chỉ có trường bắt buộc, canonical JSON Unicode, hash weights W04/C2/W05/W08-A2 với thứ tự key khác nhau, metadata thiếu/sai, serialization không hỗ trợ, writer/reader/participant không được cấp quyền, retry y hệt, update ID xung đột, nonce bị dùng lại, update trùng trong round, metadata bị sửa và G4 state dict có digest sai. Các update trong test dùng tensor tổng hợp; chưa ghi checkpoint W07 hay FL update thật vào ledger.

## Giới hạn và quyết định còn chờ

- Đây là mock, không phải Fabric hay blockchain permissioned đã triển khai. Module không có đồng thuận, danh tính caller bằng mật mã, lưu trữ bền vững, truyền tải mạng, transaction finality hoặc quản lý khóa production. `simtx-*` chỉ là nhãn receipt cục bộ.
- Hash khớp xác nhận nội dung trùng với digest đã ghi; không phát hiện model poisoning. Phân tích poisoning nằm ngoài khả năng của simulator.
- Simulator tạm dùng metadata contract `v2`, `weights_hash = compute_state_dict_sha256()` và `serialization_version = "sgod-torch-bin-v1"`. A1/A4/mentor cần duyệt ánh xạ này và quyết định có đưa `model_signature` vào metadata hash hay không.
- Mentor cần chọn Fabric hay simulator làm mục tiêu nghiệm thu và chốt ngưỡng benchmark nếu có. A4 review/xác nhận còn chờ.

## Chạy lại

Chạy hai lệnh kiểm thử ở trên từ thư mục gốc repository. Kế hoạch test đầy đủ: `docs/blockchain/security_test_plan.md`. Module và thiết kế: `blockchain/simulator.py`, `docs/blockchain/w08_simulator_v1.md`.

## Bằng chứng W08 mới đã đối chiếu

- Threat model A1 yêu cầu tách toàn vẹn, freshness/replay và chống poisoning. Hash on-chain chỉ đối chiếu nội dung với digest đã xác thực; không thay xác thực danh tính, kiểm tra round/context, kiểm định chất lượng weights hoặc cách ly update.
- A2 báo cáo 18 kịch bản có kiểm soát trên checkpoint MLP và 1D-CNN. Kết quả này cung cấp bối cảnh cho ST-15, không đưa phép đo L2/L3 của A2 vào ledger C3.
- A4 đặc tả các tình huống sửa dữ liệu, replay, model/version/signature và số mẫu. Mock C3 chỉ kiểm tra metadata, allowlist và nonce trong phạm vi đã nêu; không thay `UpdateValidator` của C2 hoặc ma trận bảo mật đầy đủ của A4.
- Báo cáo tương thích B2 ghi nhận sáu golden vector PASS. File đầu vào `golden_vectors.json` thô không có trong checkout nên C3 chưa tự chạy lại độc lập cả sáu vector; test C3 hiện chạy lại vector chỉ gồm trường bắt buộc có trong test B2.
- Báo cáo B2 đánh dấu thứ tự key là xung đột, nhưng source W04/C2, W05 và W08-A2 hiện tại đều sắp xếp key. Test C3 xác nhận ba implementation cho cùng digest. B2 cần đối chiếu/cập nhật báo cáo và cung cấp input golden vector thô để hoàn tất cổng tương thích.
