# SGOD-P3-W09-C3 — Ghi, kiểm toán và đọc lại hash FL

- **REQ:** REQ-07
- **Owner slot:** C3
- **Reviewer đề xuất:** A4
- **Trạng thái:** Đã tích hợp FL với simulator ledger cục bộ; reviewer chưa xác nhận.
- **Phạm vi:** FL update đã xác minh được ghi vào C3 in-memory ledger, đọc lại theo task/update ID và đối chiếu với metadata canonical trước khi FLServer nhận update.

## Đã triển khai

- `ClientHashAPIServer` nhận `PermissionedHashLedger` C3 tùy chọn. API chạy kiểm tra metadata/chống replay của B1 và giải mã/kiểm tra hash payload của C2 trước.
- Sau khi xác minh weights, API ghi metadata contract-v2 vào C3 ledger, đọc lại và xác minh metadata canonical. Response thành công có `transaction_id` mô phỏng và `ledger_readback: VERIFIED`.
- Lỗi ghi ledger, phân quyền, update trùng hoặc đọc lại không khớp sẽ bị từ chối và thêm vào audit log trong bộ nhớ. FL update chỉ được submit sau khi đọc lại ledger thành công.
- Script demo W09-B3 khởi tạo C3 simulator và đưa receipt cùng audit events vào JSON report.
- Test tích hợp kiểm tra receipt/read-back của update hợp lệ; weights mismatch có mã hóa hợp lệ, metadata bị sửa và C3 bytes lỗi không tạo thêm bản ghi C3. Reservation ở bước preflight B1 được hoàn tác nếu payload không qua xác minh.
- Verifier W09-B1 đọc được cấu trúc `HashRecord` của C3. Bộ payload B1 có test đối chiếu payload đã mã hóa với record ghi/đọc qua C3 simulator.
- `scripts/w09_c3/run_w09_c3_payload_audit.py` chạy toàn bộ B1 verify payload cases qua C3 record và lưu JSON report cùng JSONL audit log.
- `scripts/w09_c3/run_w09_c3_api_smoke.py` chạy HTTP endpoint B3 với checkpoint cố định, ghi/đọc lại một update hợp lệ và từ chối weights mismatch cùng hash sai định dạng.

## Bằng chứng kiểm định

Chạy từ thư mục gốc repository bằng Python 3.12:

```powershell
python -m pytest tests/w09_b1 tests/w09_b3 tests/blockchain -q -p no:cacheprovider --basetemp=.pytest-tmp-w09-c3
python scripts/w09_c3/run_w09_c3_payload_audit.py
python scripts/w09_c3/run_w09_c3_api_smoke.py
```

Kết quả: **22 test pass**. Bộ test bao phủ sinh/xác minh payload B1, tương thích B1-C3 record, HTTP path W09-B3, ghi/đọc C3 simulator, metadata sai/thiếu, weights mismatch/tampering, retry/replay, phân quyền và hash canonical. Có một cảnh báo deprecation sẵn có từ dependency pytest.

Payload audit B1 kiểm tra **30/30 verify cases**. Các file `results/w09_c3/w09_c3_payload_audit_report.json` và `results/w09_c3/w09_c3_payload_audit_log.jsonl` là output sinh cục bộ khi chạy lệnh ở trên, không được đưa vào PR; chúng có thể tái tạo và không chứa raw data.

HTTP API smoke report **PASS**: update hợp lệ trả `VALID`, có receipt mô phỏng và read-back đã xác minh; payload weights bị đổi trả `INVALID`; hash sai định dạng trả `INVALID_METADATA`. Chỉ update hợp lệ được nhận vào FL round và C3 ledger. `results/w09_c3/w09_c3_api_smoke_report.json` và `results/w09_c3/w09_c3_api_smoke_log.jsonl` cũng là output sinh cục bộ, không được đưa vào PR và có thể tái tạo bằng script smoke.

Đã chạy demo client/API W09-B3 đầy đủ với scenario W06 scaled IID cục bộ và checkpoint MLP cố định:

```powershell
python scripts/w09_b3/run_w09_b3_client_hash_api.py `
  --checkpoint checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt `
  --scenario-dir data/w06_export/iid_K5_seed42 `
  --out results/w09_c3/w09_c3_real_fl_api_report.json
```

Kết quả: cả hai client trả HTTP 200/`VALID`; cả hai receipt C3 đọc lại với trạng thái `VERIFIED`; simulator ghi hai update; FL round hoàn tất với 5.120 samples. Metadata bị sửa bị từ chối với `METADATA_MISMATCH`; probe gửi lại cũng bị từ chối ở bước kiểm tra metadata. Demo giới hạn huấn luyện cục bộ ở năm batch mỗi client theo cấu hình W09-B3. `results/w09_c3/w09_c3_real_fl_api_report.json` là output sinh cục bộ khi chạy demo, không được đưa vào PR; báo cáo có thể tái tạo từ scenario được cấp quyền.

## Chạy demo end-to-end

```powershell
python scripts/w09_b3/run_w09_b3_client_hash_api.py `
  --checkpoint checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt `
  --scenario-dir data/w06_export/iid_K5_seed42 `
  --out results/w09_c3/w09_c3_real_fl_api_report.json
```

Scenario W06 scaled IID đã có trên máy chạy demo và luồng đầy đủ đã pass. Thư mục này bị Git ignore; reviewer ở máy khác cần được cấp scenario tương ứng hoặc bản thay thế đã duyệt qua kênh chia sẻ dữ liệu của nhóm để tái chạy. Lệnh C3 API smoke riêng dùng update mock xác định từ checkpoint để kiểm tra nhanh HTTP/ledger path.

## Giới hạn hiện tại

C3 ledger là **simulator chạy trong bộ nhớ**, không phải Fabric hay blockchain permissioned đã triển khai. Receipt dùng tiền tố `simtx-*`; dữ liệu mất khi tiến trình kết thúc. Module chưa có đồng thuận, audit store bền vững, danh tính mật mã hoặc quản lý khóa production. B1 metadata/replay ledger vẫn là mock preflight riêng; C3 ledger đảm nhiệm adapter ghi/đọc sau khi payload được xác minh.

Hash khớp xác nhận nội dung trùng với commitment đã ghi. Hash không chứng minh model update lành tính và không tự phát hiện poisoning.

## Nội dung cần chốt để nghiệm thu

1. **B1/B2 và hợp đồng:** xác nhận danh sách metadata, canonicalization, định nghĩa weights hash, serialization version, định dạng timestamp và quy tắc retry/replay. Hợp đồng payload W09-B1 đã có trên nhánh này; chỉ cần chuyển quyết định/vector mới nếu nhóm đã cập nhật.
2. **Scenario để reviewer tái chạy:** demo thật đã pass với `data/w06_export/iid_K5_seed42` cục bộ, nhưng thư mục bị Git ignore. Cấp scenario cho A4 theo kênh chia sẻ dữ liệu được nhóm duyệt. Checkpoint và metadata của nó đã có trong repository.
3. **Nền tảng blockchain:** xác nhận nghiệm thu bằng simulator hiện tại hay Fabric thật. Nếu dùng Fabric, cần interface contract/API, hướng dẫn endpoint/cấu hình cục bộ không chứa bí mật, ánh xạ writer/reader identity và trường truy vấn transaction.
4. **Reviewer evidence:** kết quả review hoặc lỗi cần sửa từ A4; thống nhất vị trí log/report và tiêu chí pass cho mismatch cùng metadata sai định dạng.

## B3 handoff đã có

Payload và response API B3 đã có trong `src/w09_b3/client_hash_api.py`, đặc tả tại `docs/w09_b3/w09_b3_client_hash_api_contract.md`. C3 nhận object `metadata` hiện có và bổ sung `transaction_id`, `ledger_readback` vào response. Không cần lấy lại file B3; chỉ cần cập nhật nếu nhóm đã phát hành schema mới hơn.

## Ghi chú lịch

Brief W09 ghi mốc nội tuần là **29/12 B→C API hash** và **31/12 C verify end-to-end**. Hai tài liệu hướng dẫn/kế hoạch đính kèm ghi mốc Phase 3 khác, gồm **14/01 và 16/01**. Cần task owner xác nhận lịch nào là lịch áp dụng; báo cáo này theo phạm vi brief W09 và không tự nhận reviewer đã nghiệm thu.
