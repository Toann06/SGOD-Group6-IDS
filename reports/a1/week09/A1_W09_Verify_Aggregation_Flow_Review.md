# SGOD-P3-W09-A1 — BIÊN BẢN REVIEW LUỒNG VERIFY → AGGREGATION

| Thuộc tính | Giá trị |
|---|---|
| Dự án | SGOD FL-BC-IDS — Hệ thống phát hiện xâm nhập mạng CAN bằng học liên kết và kiểm chứng toàn vẹn Blockchain (Nhóm 6 — UTH) |
| Task / REQ | SGOD-P3-W09-A1 / REQ-09 |
| Người phụ trách | Nguyễn Quốc Việt (A1) |
| Reviewer đề xuất | C4 (REQ-08); review chéo A1 ↔ C4 |
| Phiên bản tài liệu | v1.0 — bản gửi review nội bộ, chưa nghiệm thu |
| Ngày rà soát | 30/12/2026 (UTC+7) |
| Nhánh bàn giao | `docs/P3-W09-A1-verify-flow-review` |
| Nền snapshot | `origin/main` tại `fc40d5abd13393ff39cad92c0b17392ddcb84bd4` |
| Phạm vi ghi tệp | `reports/a1/week09/`: báo cáo này và SHA256SUMS.txt |
| Trạng thái | `REVIEW_COMPLETE_WITH_OPEN_BLOCKERS` đối với hồ sơ đã cung cấp; `PENDING_C4_REVIEW` / `PENDING_ONLINE_E2E` đối với phần chưa có evidence |

## 1. Tóm tắt điều hành

Mục tiêu của A1 là rà soát toàn luồng Client → Serialize → Hash/Metadata → Ledger → Verify → FedAvg, xác định các điều kiện từ chối trước tổng hợp, bảo toàn trạng thái và giới hạn của lớp xác minh toàn vẹn. Đây là biên bản kiểm tra kiến trúc và đối chiếu chứng cứ, không triển khai lại server/client hoặc thay đổi thuật toán của các owner khác.

**Kết luận phạm vi W09:** Các artifact A2/A3/A4 nhất quán về tác động của can thiệp trên đường truyền, replay/metadata và giới hạn của L1 trên hai mô hình đã đóng băng. B3 cung cấp bằng chứng HTTP–FL với MLP; B2 có offline audit về round-trip/malformed; C3 cung cấp mã adapter simulator và báo cáo tích hợp. Tuy nhiên, snapshot main chưa có đường gọi C3 ledger trong B3 API; nhánh C3 có adapter tùy chọn nhưng các điều kiện binding G4 ↔ metadata, commit/rollback và gate bắt buộc còn cần thống nhất. Chưa có snapshot W09-C1/C4 hoặc log tích hợp toàn tuyến độc lập cho các tình huống failure trên cả CNN/MLP. Vì vậy chưa xác nhận cổng tích hợp W09 đã nghiệm thu.

| Hạng mục | Kết quả đã đối chiếu | Trạng thái |
|---|---|---|
| W09-A2: 28 lượt / 92 sự kiện | Kiểm lại SHA theo LF, đối chiếu 28/28 nhóm số lượng gửi/nhận với log; 8/8 tamper và 12/12 replay/metadata bị từ chối ở L1 trong phạm vi ca đã thử | OBSERVED_OFFLINE_MARKED_MOCK |
| W09-A3: tính toán before/after | Chạy lại hàm đánh giá trên A2 artifact đã chuẩn hóa LF; 14/14 trường cấp cao của kết quả trùng nội dung JSON đã bàn giao, gồm 28 lượt, 10 cặp và KPI | INDEPENDENT_ARTIFACT_RECOMPUTATION |
| W09-A4: tamper/replay | 36/36 bản ghi CSV–JSON nhất quán, khớp expected/actual theo dữ liệu log; 4/4 valid-hash poisoning qua L1 đúng kỳ vọng | OBSERVED_MOCK_EVIDENCE |
| B1/B2/B3 | API B1, serializer B2, HTTP B3 có mã; B2 4 checkpoint round-trip, 23/23 malformed binary, 8/8 metadata theo JSON; B3 2 client MLP tổng 5.120 mẫu theo report | PARTIAL_INTEGRATION_EVIDENCE |
| C2/C3 | C2 test source và C3 adapter/receipt/read-back trên snapshot; C3 báo cáo 22 test, 30/30 verify cases, MLP API demo; log C3 sinh cục bộ không nằm trong ZIP | SOURCE_REVIEW / REPORTED_ONLY |
| C1/C4 | Chưa tìm thấy nguồn W09 trong ZIP / các nhánh đã fetch được cung cấp | PENDING_UPSTREAM |
| Fabric / production | Sổ cái in-memory hoặc mock; không có xác minh mật mã danh tính, consensus, lưu trữ bền vững hay telemetry đầy đủ | NOT_VERIFIED / PENDING_MENTOR |

**Điểm khoa học cốt lõi:** Hash khớp xác nhận nội dung trùng với cam kết/hash đã lưu theo miền băm xác định. Không chứng minh client đã huấn luyện trung thực, trọng số lành tính hoặc model không bị poisoning. Không được chuyển kết luận OBSERVED/MOCK thành PASS end-to-end hoặc quyết định nghiệm thu Mentor.

## 2. Snapshot, nguồn chứng cứ và phương pháp kiểm tra

Nguồn là gói cục bộ `W09_A1_Input_20261230_220720.zip` (82 entry, gồm 1 manifest snapshot và 81 ZIP thành phần; CRC toàn bộ archive hợp lệ). Các snapshot được lấy từ Git trên máy thành viên lúc 22:07 ngày 30/12/2026; chữ ký commit bên dưới lấy từ SNAPSHOTS.txt. Gói chỉ xuất tệp văn bản chọn lọc, không có lịch sử Git, raw HCRL, checkpoint .pt, các PNG hoặc log .log sinh cục bộ. Không coi nhánh remote đồng nghĩa PR OPEN hoặc MERGED.

| Vai / nguồn | Ref đã xuất | Commit đầy đủ | Phân loại tại snapshot |
|---|---|---|---|
| Main | origin/main | fc40d5abd13393ff39cad92c0b17392ddcb84bd4 | PRESENT_ON_MAIN — nền A1 |
| A2 | origin/feature/P3-W09-A2-tampered-fl-run | ccfe21045f7cfdef8ff8642b684d7c20a6c2fb69 | BRANCH_SNAPSHOT; A2 W09 chưa có thư mục tương ứng trên main đã xuất |
| A3 | origin/feature/P3-W09-A3-before-after-metrics | acdb76352090ec9c82f2cdb88c91e69145274362 | BRANCH_SNAPSHOT |
| A4 | origin/feature/P3-W09-A4-tamper-replay-tests | d3e86d90535413ebeb001a742bdb233f3603e232 | BRANCH_SNAPSHOT |
| B1 | origin/feature/P3-W09-B1-test-payload | 50eb1e971eff001e9b07695cbd6b91e79509ddf9 | BRANCH_SNAPSHOT; PR #80 theo brief 27/12 |
| B2 | origin/feature/P3-W9-B2-hash-roundtrip-malformed | 7604fc6d1af3ab2aacdecfb80b513f83145ec3bc | BRANCH_SNAPSHOT |
| B3 | origin/feature/P3-W09-B3-client-hash-api | e9368c3a818081b3f9be0b16181f08f01e5a424a | PRESENT_ON_MAIN đối với API và test W09-B3 đã đối chiếu byte LF |
| C2 | origin/feature/P3-W09-C2-server-hash-verification | 80f879fdff4cedb9abd99e4fb5afd4ca1c5ef6c2 | BRANCH_SNAPSHOT; nền server khác main |
| C3 | origin/feature/P3-W9-C3-integrate-W09-FL-hash-ledger-audit | 3d031a81cebfe277d4d97307e72b1c30bec157af | BRANCH_SNAPSHOT; adapter ledger mới chưa có trên main đã xuất |
| W08-C3 | origin/feature/P3-W8-C3 | 604f0d344c60e0e7919fbd89f5ef9aba078741b0 | PRESENT_ON_MAIN cho simulator (PR #76 theo brief) |
| C1 / C4 | Chưa có snapshot W09 | — | PENDING_UPSTREAM / PENDING_REVIEW |

Mốc `ff9be2b` và 336/336 test lõi là thông tin nền trong kế hoạch 27/12; không phải kết quả A1 chạy lại. GitHub PR #76/#80 được dẫn theo brief; trạng thái GitHub hiện tại chưa được xác minh độc lập. Cần kiểm tra PR, commit mới và reviewer thật trước merge. Mọi đường dẫn dẫn chứng dưới đây tương đối gốc repo của snapshot tương ứng.

### 2.1. Kiểm tra độc lập trên gói đầu vào

- Kiểm tra SHA-256 theo từng manifest. Gói Windows đã lưu tệp văn bản CRLF, nên raw-byte hash không khớp manifest LF; chuẩn hóa CRLF → LF trong bản sao kiểm toán (không đổi repo upstream) cho kết quả A2 **11/11**, A3 **20/20 tệp văn bản hiện diện** (3 PNG không được xuất, chưa kiểm chứng), A4 **3/3**. Tổng 34/34 tệp hiện diện khớp sau chuẩn hóa, không tuyên bố raw-byte match. A4 manifest tương đối thư mục results/w09_a4; A2/A3 tương đối root. 3 PNG chưa xác minh bằng mắt hay SHA.
- Rà 125 lượt tệp Python chọn lọc trên 10 snapshot (có trùng nhau giữa các nhánh), parse với `ast.parse(..., feature_version=(3,10))`: 125/125 cú pháp hợp lệ. Phạm vi: path chứa W09/Week09, src/fl/server.py, validation.py, aggregation.py, transport.py, contracts.py, src/w08_b1/hash_metadata.py, from_package.py, blockchain/simulator.py, src/federated/serialization.py. Không đồng nghĩa chạy thành công hoặc lint sạch. BOM có ở server.py trong snapshot và test C2; đọc bằng utf-8-sig cho AST, không sửa ngoài thư mục A1.
- Kiểm tra 8 điều kiện trên module metadata B1 thật bằng fixture tổng hợp trong bộ nhớ: valid, exact retry, sai weights digest, sai metadata digest, record không tồn tại, round cũ, phạm vi allowlist và tính không bị ràng buộc bởi model_signature. Tất cả 8 giá trị trả về phù hợp với code hiện tại, không phải 8 kiểm thử toàn tuyến.
- Đối chiếu sidecar checkpoint với models_audited của A2 (4 trường model_id, model_version, model_signature, state_dict_sha256 cho mỗi model: 8/8 trường khớp), checkpoint_sha256 A4 với sidecar main (2/2). Không có file .pt trong export nên không tính lại digest checkpoint hay tải weights thật ở máy A1.
- Tái tính A3 từ 3 artifact A2 chuẩn LF bằng module thực `evaluate_w09_a3_from_artifacts`: 14/14 trường đầu ra khớp bản JSON A3 theo so sánh object (JSON gốc có thêm trường generated_outputs). Đồng thời đối chiếu 25 cột chung ở 28/28 dòng CSV A2 và A3 (700/700 ô khớp chuỗi). 28/28 nhóm log khớp số submitted và accepted; A4 CSV/JSON 36/36 bản ghi khớp; B2/B3 JSON được đọc và đối chiếu với tài liệu.
- Test do owner báo cáo (không phải A1 chạy lại): `reports/a3/week09/W09_A3_TEST_REPORT.md` ghi 40/40 W09-A3, 145/145 hồi quy A3 W06–W09 và W09-A2 (gồm 23/23 W09-A2). A1 chỉ tái tính artifact.
- Runtime rà soát: Python 3.12.16, NumPy; không có torch, pytest, Ruff và Pyrefly; không chạy lại full training, checkpoint inference, unit/integration test torch hoặc Docker. Kết quả chạy của các owner được gắn nhãn REPORTED/OBSERVED, không ghi thành kết quả pytest của A1.

| Snapshot | Số lượt file Python AST py310 | Đạt cú pháp |
|---|---:|---:|
| Main | 14 | 14 |
| A2 | 14 | 14 |
| A3 | 16 | 16 |
| A4 | 12 | 12 |
| B1 | 13 | 13 |
| B2 | 10 | 10 |
| B3 | 13 | 13 |
| C2 | 7 | 7 |
| C3 | 19 | 19 |
| W08-C3 | 7 | 7 |
| Tổng (lượt tệp, gồm trùng) | 125 | 125 |

## 3. Đối chiếu hợp đồng liên nhóm (G3/G4/G5/G6)

| Giao diện | Quy tắc chuyển tiếp / nguồn | Kết luận review |
|---|---|---|
| G3 → G4 (A2/B3/C2) | `docs/fl_contract.md` và `docs/model_interface.md`: khóa model_id, model_version, model_signature, state_dict_keys, profile, scaler, task/round và global_model_hash; n_k = số mẫu client thực sự sử dụng theo contract | Validator kiểm tra signature, shape/dtype/device/finite/hash; demo CNN23 (B,16,23), MLP23 (B,23) làm đối chứng. Không hoán đổi trạng thái giữa hai model |
| G4 → G5 (B1/B3) | `metadata_from_update_package` trong `src/w08_b1/from_package.py` → v2 metadata; client_id → participant_id; weights_sha256 → weights_hash; submitted_at_utc → timestamp | Cần binding độc lập G4/metadata tại server; xem P0-02 |
| G4 serialize (B2/C3) | `src/federated/serialization.py`, `src/fl/transport.py`: deterministic binary v1; decode kiểm header/checksum; reorder keys theo server trước validator | Main đã có decoder khác snapshot B1/C3/C2; cần rebase/test trên cùng base, không ghi đè serializer mới bằng bản cũ |
| G5 ledger record (C3) | `docs/blockchain/hash_contract.md` Draft v0.2; `blockchain/simulator.py`: writer/reader/participant allowlist, task-scoped update ID, nonce/round participant, idempotent exact retry | Simulator hiện diện trên main, chưa phải Fabric; C3 adapter W09 ghi/đọc receipt trước gọi submit, chưa bắt buộc với mọi route |
| G6 verify (B1/C2/C3) | `docs/W08-C2-VERIFY-HOOK-ERROR-MODEL.md`, `src/w09_b1/verify.py::verify_payload`, `src/fl/validation.py::UpdateValidator` | B1 verify nhận record, trả status; C2 server làm semantic validation; 2 tầng cần được nối nhất quán trên cùng luồng thật |
| G6 → FedAvg (C2/A2) | `src/fl/server.py::finalize_round`, `src/fl/aggregation.py::fedavg` | Chỉ accepted_updates vào FedAvg theo n_k; quorum và kết quả finite; không cập nhật global khi round fail. Không suy ra toàn round đứng yên nếu vẫn đủ client lành |

### 3.1. Bốn miền digest phải phân biệt

| Giá trị | Dữ liệu được băm | Chủ thể / giới hạn |
|---|---|---|
| `weights_sha256 / weights_hash` | SHA-256 canonical state_dict theo sorted keys, tên/shape, dữ liệu CPU float32 little-endian C-order và prefix format do `compute_state_dict_sha256` định nghĩa | A2/B1/C2; không băm toàn file .pt; không thay thế validation dtype/shape/finite trước tổng hợp |
| `serializer_checksum_sha256` | checksum trong header binary SGOD: metadata length + metadata bytes + tensor bytes | B2/C3; phát hiện payload hỏng nhưng không phải chữ ký/danh tính |
| `payload_sha256 / transport_payload_sha256` | SHA-256 toàn bộ binary payload `envelope["weights"]` | B3/B2; khác semantic weights hash; B3 có tạo và chuyển JSON nhưng handler main/C3 chưa dùng làm điều kiện so khớp |
| `metadata_hash` | canonical JSON v2 (sorted keys, compact separators, UTF-8 không BOM, ensure_ascii=False, cấm NaN/Inf) | B1/C3; cần đối chiếu digest với bản ghi phù hợp task/update; không phải payload hash hoặc signature |

Digest file checkpoint (checkpoint_sha256) và global model hash phục vụ nguồn gốc/đối chứng, không dùng thay các miền kể trên. Chuẩn `sgod-torch-bin-v1` là phiên bản code hiện tại; ví dụ `v1` trong hash_contract Draft v0.2 chưa tự động trở thành alias chính thức.

### 3.2. Metadata v2 và ranh giới tin cậy

- 13 trường bắt buộc đầu vào hash: contract_version, task_id, model_id, model_version, round_id, update_id, participant_id, weights_hash, hash_algorithm, serialization_version, num_samples, nonce, timestamp.
- 4 trường tùy chọn: dataset_version, data_schema_version, label_mapping_version, training_config_hash. Khi xuất hiện, kể cả null, được đưa vào hash theo B1. Các trường loại khỏi digest: metadata_hash, signature, server_id, transaction_id, received_at, recorded_at.
- `model_signature` bắt buộc G3/G4 nhưng không thuộc REQUIRED_FIELDS/OPTIONAL_FIELDS v2. A1 đã kiểm tra fixture: đổi giá trị model_signature không đổi metadata_hash B1. C2 vẫn cần so signature với global package. Không thêm trường vào digest v2 tùy ý (PENDING_CONTRACT_REVISION).
- B1 validate yêu cầu round >= 1, định dạng timestamp ISO-8601 UTC qua regex; C3 canonical chấp nhận round >= 0 và parse datetime, từ chối trường ngoài danh mục và kiểm tra optional string. B1 bỏ qua trường mở rộng khi hash, C3 từ chối. A2 offline gate chặn trường ngoài allowlist. Cần đồng bộ chính sách reject/normalize và vector B1–C3; không giả định tương đương trên mọi input.
- Nonce scope C3: (task_id, participant_id, nonce); update ID scope: (task_id, update_id); một participant/round/task tối đa một update. Retry chính xác chỉ tái trả receipt cũ, không được tính lần thứ hai vào FedAvg. Hash không tự xác thực identity; allowlist mock không phải chứng thực mật mã.

## 4. Sơ đồ luồng verify và aggregation

### 4.1. Luồng mục tiêu CFG-B (đặc tả/đề xuất, không tuyên bố toàn bộ đã tích hợp)

```mermaid
sequenceDiagram
    participant S as FLServer C2
    participant C as Client B3
    participant Z as Serialize B2/C3
    participant M as Metadata B1
    participant L as Ledger C3 simulator
    participant V as Verify gate
    S->>C: G3 global package + model contract
    C->>C: Local fit on train; G4 state_dict + n_k
    C->>Z: Serialize canonical weights
    C->>M: Build metadata v2 + semantic hash
    M->>L: Register commitment with authorized identity
    L-->>M: Receipt / prior receipt if exact retry
    C->>V: G4 binary envelope + metadata
    V->>Z: Decode, checksum, reorder, finite/schema
    V->>L: Read hash record, check provenance/replay
    V->>V: Bind G4 ↔ verified metadata; check task/model/signature
    alt Reject / quarantine
        V-->>C: accepted=false + stable error + audit
        Note over S: No append to accepted_updates
    else Verified (L1; optional L2/L3 under separate policy)
        V->>S: Submit validated package once
        S->>S: UpdateValidator → mark accepted
    end
    alt Quorum + aggregate success
        S->>S: FedAvg accepted only; update global
    else Insufficient clients / aggregate failure
        S->>S: Preserve previous global; record round_failed
    end
```

Quy tắc bất biến: không có đường đi từ rejected/quarantined package đến accepted_updates. Khi có update hợp lệ khác và đủ quorum, global có thể đổi dù một update bị reject. Khi toàn round không đủ quorum hoặc FedAvg lỗi, global state trước round phải giữ nguyên, audit và bộ đếm failure vẫn có thể thay đổi.

### 4.2. Luồng thực tế quan sát từ từng snapshot

| Luồng | Thứ tự và bằng chứng | Ranh giới |
|---|---|---|
| Main B3 API (776dfec7b6b1, SHA LF rút gọn) | build metadata + payload → `check_submission` ghi MockLedger → decode/reorder + recompute semantic hash → `verify_update` → `FLServer.submit_update` → finalize | Bằng chứng B3 có HTTP JSON report và tests; không gọi PermissionedHashLedger C3 trong handler main; không rollback preflight khi decode/verify lỗi |
| C3 W09 API (c5dc3b6de8be) | preflight B1 MockLedger → decode/semantic verify → ghi C3 ledger (nếu được truyền) → read-back/verify_metadata → submit C2 → receipt + audit | Đã có rollback B1 reservation lỗi decode/hash đối với record mới. C3 ledger tùy chọn; ghi trước C2 acceptance; cần policy fail/retry và liên kết metadata–G4 |
| A2 offline | `FLIntegrityGate` → ledger record đã tạo trước → strict metadata ↔ G4 binding → UpdateValidator → L2/L3 nếu chọn → fedavg trực tiếp | Log 92 sự kiện, marked_local_mock_v2, không phải HTTP FLServer live |
| C2 W09 | 2 test source MLP: round-trip accept và hash-mismatch reject/no global change; server snapshot cũ chỉ verify checkpoint MLP | Chưa có log chạy C2 W09 trong export; không dùng test này để xác nhận CNN/session hoặc C3 ledger |
| B1 standalone | verify_payload(metadata, bytes, record, expected_round/model/version) | Đọc record do caller cung cấp; không tự tạo receipt, không tự check nonce khi verify; check_submission làm bước ghi |
| C3 demo theo report | MLP, 2 client, read-back VERIFIED, 5120 samples; smoke kiểm valid/weights mismatch/invalid hash | REPORTED_ONLY: các JSON/JSONL kết quả được ghi local và không commit; A1 chưa chạy lại |

### 4.3. Chặn trước tổng hợp và bảo toàn trạng thái

Rà `src/fl/server.py::submit_update`: nếu server stopped, round không active hoặc validator ném lỗi thì ghi rejected_updates, không append accepted_updates. Validator.validate không mutate model/accepted set; mark_accepted chỉ sau validate. finalize_round dùng valid_count và n_k, gọi FedAvg với reference_state; FedAvg kiểm tensor finite, kết quả finite. Trường hợp thiếu quorum hoặc exception trong FedAvg trả round_failed và global hash trước/sau giữ nguyên theo mã. C2 integration test `test_w09_c2_rejects_hash_mismatch_after_c3_roundtrip` có assert accepted_updates rỗng, round_failed, hash_before == hash_after, ghi reason; đây là test source chưa chạy lại.

**Không quá phạm vi bảo đảm:** `global_state = new_state` trước `model.load_cpu_state_dict(new_state)` nằm ngoài try FedAvg; cần C2/C4 test lỗi nạp state sau aggregate và áp dụng commit nguyên tử/rollback nếu cần. C3 record/read-back thành công không đồng nghĩa update được C2 chấp nhận; audit phải phân biệt RECEIVED/VERIFIED/ACCEPTED/REJECTED. Chưa xác minh race giữa request song song và finalize, hoặc replay xuyên lần khởi động simulator.

## 5. Ma trận reject và ánh xạ mã lỗi

Mã dưới đây ghi theo từng lớp/owner; không thay mã nguồn và không bắt buộc đổi hợp đồng. `INVALID` tại B1/B3/C3 HTTP là mã tổng quát, không phải lúc nào cũng bằng WEIGHTS_HASH_MISMATCH; `L1A`/L1B của A4 là nhãn kịch bản. Mọi reject trong mục tiêu phải không append accepted_updates; nếu còn đủ client lành thì round vẫn có thể hoàn tất. Trạng thái observed chỉ thuộc evidence được chỉ định.

| Điều kiện | Tầng / mã thực tế | Evidence | Trạng thái |
|---|---|---|---|
| Gói không đúng kiểu/identity | UpdateValidator: INVALID_PACKAGE_TYPE, TASK_ID_MISMATCH, INVALID_CLIENT_ID, INVALID_UPDATE_ID, INVALID_NONCE | Main validation.py; A2 binding tests | SOURCE; PENDING_ONLINE |
| Hash sai định dạng | B1 INVALID_METADATA; C2 INVALID_WEIGHTS_HASH | B1 code, B2 metadata malformed; C3 smoke theo báo cáo | OBSERVED_B2 / REPORTED_C3 |
| Contract/serialization sai version; sai thuật toán | B1 VERSION_MISMATCH / UNSUPPORTED_HASH_ALGORITHM; C3 canonical raise contract error | B1 payload generator, B2 8 metadata cases | SOURCE/OBSERVED_B2 |
| Payload hỏng/cụt/header/checksum | Serializer SerializationError; B1 INVALID; HTTP C3_DECODE_ERROR; A2/A4 PAYLOAD_CORRUPTED | A2 2/2; A4 2/2; B2 23/23 malformed binary | OBSERVED_OFFLINE |
| Tensor shape / key schema / dtype/device/contiguous sai | C2 STATE_DICT_KEYS_MISMATCH, TENSOR_SHAPE_MISMATCH:key, TENSOR_DTYPE_MISMATCH:key, TENSOR_DEVICE_MISMATCH:key, TENSOR_NOT_CONTIGUOUS:key, INVALID_TENSOR:key; A4 STATE_DICT_SCHEMA_MISMATCH/DTYPE_MISMATCH | A4 2/2 missing-key + 2/2 dtype; B2 reorder gate | OBSERVED_OFFLINE / extra variants SOURCE |
| NaN/Inf | C2 NON_FINITE_TENSOR:key; A2/A4 NON_FINITE_TENSOR | A2 NaN 2/2; A4 NaN/Inf 4/4; B2 semantic gates | OBSERVED_OFFLINE |
| Weights hash semantic khác | B1 INVALID; C2 WEIGHTS_HASH_MISMATCH; A2/A4 WEIGHTS_HASH_MISMATCH; HTTP INVALID | A2 4/4 mismatch LSB/exponent; A4 4/4; C2 hash-mismatch test source | OBSERVED_OFFLINE; PENDING_COMBINED |
| Metadata bị sửa, digest khai báo sai | B1 METADATA_MISMATCH; A2/A4 METADATA_MISMATCH, HTTP 400 | A2 2/2 metadata; A4 2/2 num_samples; B3 JSON tampered_metadata | OBSERVED_OFFLINE / B3 HTTP |
| Sai task/model/version/signature hoặc n_k | C2 TASK_ID_MISMATCH, MODEL_ID_MISMATCH, MODEL_VERSION_MISMATCH, MODEL_SIGNATURE_MISMATCH, INVALID_NUM_SAMPLES; B1 verify model mismatch METADATA_MISMATCH; A2 strict binding | A2 2/2 version, A4 2/2 version; A2 source binding checks, model signature fixture | PARTIAL_EVIDENCE; P0-02 |
| Round cũ/khác | B1 ROUND_MISMATCH; C2/A2 ROUND_ID_MISMATCH; A4 ROUND_MISMATCH | A2 2/2 stale, A4 2/2 stale | OBSERVED_OFFLINE |
| Trùng client/round/task | C2 DUPLICATE_CLIENT_UPDATE; C3 DuplicateUpdateError DUPLICATE_CLIENT_UPDATE; A4 DUPLICATE_CLIENT_UPDATE | A4 2/2; A2 unit test source; A2 replay group ghi NOT_FOUND/NONCE_REUSE thay vì mã này | OBSERVED_OFFLINE; C3 PENDING_ONLINE |
| Trùng update_id khác nội dung | B1 DUPLICATE_UPDATE; C3 DUPLICATE_UPDATE_CONFLICT (HTTP LEDGER_WRITE_ERROR) | A4 2/2; B1 generator | OBSERVED_OFFLINE; map code OPEN |
| Dùng lại nonce | B1 NONCE_REUSED; C3/A2 NONCE_REUSE (có thể bọc LEDGER_WRITE_ERROR) | A2 2/2; A4 2/2 | OBSERVED_OFFLINE; alias OPEN |
| Retry chính xác | B1 trả VALID; C3 trả receipt cũ; C2 phải từ chối đếm trùng hoặc gateway trả idempotent response cũ | 8 metadata fixture gồm exact retry; B3 JSON duplicate probe METADATA_MISMATCH (không chứng minh exact retry/dedup end-to-end) | PENDING_IDEMPOTENT_E2E |
| Record chưa tồn tại | B1 verify_payload/verify_update NOT_FOUND; A2/A4 NOT_FOUND | A2 4 sự kiện NOT_FOUND, A4 2/2 unrecorded; B1 fixture | OBSERVED_OFFLINE; main API tự register khi preflight nên chưa chứng minh missing precommit online |
| Không được phép writer/reader/participant | C3 WRITER_NOT_AUTHORIZED / READER_NOT_AUTHORIZED / PARTICIPANT_NOT_AUTHORIZED; B1 allowlist INVALID_METADATA; A4 UNAUTHORIZED_PARTICIPANT | A4 2/2; B1 fixture, A2 allowlist test source | PARTIAL; không phải xác thực danh tính mạng |
| Read-back sai hoặc ledger lỗi | C3 API LEDGER_READBACK_MISMATCH / LEDGER_WRITE_ERROR (503); không submit | C3 handler source; report C3 demo; log failure local chưa xuất | PENDING_ONLINE_FAILURE |
| Valid-hash poisoning | L1 VALID; A2 three_layer_gate QUARANTINE_SUSPECTED_POISONING | A2 4/4 L1 bypass, 4/4 quarantine; A4 4/4 L1 bypass | OBSERVED_OFFLINE; L2/L3 online chưa xác nhận |
| Round/server không active, quorum/aggregate fail | SERVER_STOPPED, ROUND_NOT_ACTIVE, round_failed, AGGREGATION_FAILED:... | Main server; C2 test source preserves hash; C4 chưa có evidence | PENDING_C1_C4 |

Các mã G3–G6 dạng ERR_* trong fl_contract là nhãn giao thức rộng; bản mapping cụ thể nên giữ code gốc, layer, reason và correlation ID, tránh chuyển mọi lỗi thành INVALID hoặc coi status VALID của hash là trạng thái đã FedAvg.

## 6. Đối chiếu A2/A3/A4 và số liệu bảo mật

### 6.1. Định danh mô hình và điều kiện dữ liệu

| Mô hình | Config | Hash state_dict (prefix) | Nguồn |
|---|---|---|---|
| MLP 23f | mlp_baseline v1.0.0; b2_baseline_a_23; frame 2D; train_only_standard_scaler; T=1 theo A2 | 033a4e57e5cb | checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json |
| 1D-CNN 23f Demo | cnn1d_seq v2.0.0; b2_baseline_a_23; L=16; train_only_log1p_clip_standard_scaler; T=0,40 | dc8c2f225d04 | checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json |

A2 báo cáo HCRL C1 purged temporal split: train 70.923, val 12.011, test 15.002; 3 client x 512 = 1.536 samples local fit, round_id=2, seed=42, probe 2.000 mẫu đầu validation. Probe có Normal 1.319, DoS 644, Fuzzy 37, Gear/RPM 0. Theo code, three_layer_gate bắt buộc probe_x/y/logits riêng, không fallback eval/test; dữ liệu thô và split IDs không nằm trong gói, nên chưa kiểm toán độc lập 0 leakage hoặc tái chạy HCRL. Các ngưỡng vẫn PENDING_MENTOR.

### 6.2. Kiểm tra KPI từ JSONL A2 và A4

| Chỉ số / mẫu số chính xác | A2 (tính trực tiếp từ log) | A4 (đối chiếu 36 rows) |
|---|---:|---:|
| Tổng số tình huống/record | 28 lượt, 92 submissions (68 accepted, 24 rejected gồm 4 quarantine) | 36 ca (18 × 2 model); 36/36 expected=actual |
| L1 phát hiện/chặn transit tampering | 8/8 (4 semantic mismatch, 2 payload corrupted, 2 non-finite) | 14/14 (gồm shape/dtype/NaN/Inf) |
| no_verify transit | 0/4 bị chặn, 4/4 accepted | Không làm đối chứng no_verify riêng ở artifact này |
| Replay + metadata bị reject | 12/12 | 16/16 |
| Pure replay (subset trong A2) | 6/6 | Báo cáo gộp replay + metadata |
| Benign FRR | 0/12 ở intact-only; 0/52 honest client submissions trong active gates (A3) | 0/2 clean |
| Valid-hash poisoning qua L1 | 4/4, đúng ranh giới | 4/4, đúng kỳ vọng |
| L2/L3 quarantine | 4/4, chỉ three_layer_gate offline | Không triển khai L2/L3 trong suite |

Mẫu số khác nhau vì A4 kiểm thử theo tình huống độc lập, A2 log theo submissions. Không cộng dồn các KPI của A2/A4 để tuyên bố độ chính xác thống kê hay chống toàn bộ tấn công. A3 gọi HMDR sau L1 8/8 theo nhóm transit bị phát hiện/chặn (trong đó 4 là lỗi hash cụ thể); khi báo cáo HMDR theo nghĩa hẹp hash mismatch chỉ dùng denominator phù hợp, không đánh đồng mọi malformed rejection là hash mismatch.

### 6.3. Macro-F1 before/after và đối chứng cơ chế

Số phần trăm dưới đây lấy từ A2 JSON / A3 tính lại, làm tròn 2 chữ số; pp = điểm phần trăm. Đối chứng giữ nguyên model, base global hash, seed và scope. Within-round đo trước/sau cập nhật; counterfactual đo hai chế độ trên cùng kịch bản, không trộn hai trục.

| Điều kiện | CNN23 after Macro-F1 | MLP23 after Macro-F1 | Ghi chú |
|---|---:|---:|---|
| Global before | 97,94% | 95,46% | Before snapshot |
| Intact L1 / intact L123 | 98,01% | 95,88% | 3 client, 1536 samples |
| Transit exponent, no_verify | 83,06% | 80,75% | 3 client; within-round Δ −14,88 pp / −14,71 pp |
| Transit exponent, L1 | 98,01% | 95,86% | 2 client, 1024 samples; counterfactual +14,95 pp / +15,12 pp |
| Valid-hash sign-flip, L1 | 0,01% | 0,00% | 3 client; L1 không chứng minh benign |
| Valid-hash sign-flip, L123 | 98,01% | 95,86% | 2 client, 1024 samples; counterfactual +98,00 pp / +95,86 pp |
| Valid-hash head, L1 | 0,02% | 0,00% | 3 client |
| Valid-hash head, L123 | 98,01% | 95,86% | Quarantine theo A2; counterfactual +97,98 pp / +95,86 pp |

Đối chiếu global hash sau tổng hợp: hai ca L123 poisoning của mỗi model trùng hash sau các lượt L1 reject chỉ tổng hợp hai client lành (MLP prefix 754e7fe8b6; CNN prefix 57ba5b1dfe). LSB không verify trên CNN đổi global hash so với intact (8a5f9aa190 vs a12c5932cf) dù Macro-F1 gần như giữ nguyên; MLP global hash không đổi do làm tròn. Đây là lý do hash check và metrics chất lượng phải độc lập; không suy ra sai đổi bit luôn làm suy giảm chỉ số phát hiện IDS.

Nguồn: A2 `w09_a2_fl_integrity_matrix.csv`, `w09_a2_fl_integrity_summary.json`, `w09_a2_verify_audit_log.jsonl`; A3 `w09_a3_within_round_before_after.csv`, `w09_a3_defense_counterfactual_pairs.csv`, `w09_a3_before_after_summary.json`; A4 `w09_a4_tamper_replay_matrix.csv`, `w09_a4_tamper_replay_report.json`, `w09_a4_test_log.txt`. A3 output latency/bandwidth CFG-B vs CFG-A giữ PENDING_CFG_B_ONLINE_TELEMETRY, không nội suy overhead từ offline.

## 7. Review giao diện nhóm B/C và danh sách điểm mở

### 7.1. Evidence định lượng B1/B2/B3/C2/C3

| Nguồn | Đã có | Giới hạn |
|---|---|---|
| B1 | `src/w09_b1/verify.py`, `scripts/w09_b1_payloads.py`, `tests/w09_b1/test_payloads.py`: 15 verify + 3 submit ca/mô hình × 2 = 36 ca thiết kế; C3 report 30/30 verify cases chạy qua ledger | Chưa có manifest payload byte thực trong export; không ghi 36/36 thực thi độc lập. Cần thống nhất phiên bản và ordering |
| B2 | `results/federated/week09/w09_b2_hash_roundtrip_malformed_audit.json`: PASS theo owner, 4/4 checkpoints MLP23/22 + CNN23/22; 23/23 malformed; 3 semantic gates true; 8/8 metadata cases | 4 checkpoint hashes được đối chiếu trong JSON, không tính lại từ .pt; offline, không thay E2E |
| B3 | `outputs/w09_b3/test_results.txt`: 1 unittest PASS theo owner; `w09_b3_api_report.json`: 2 honest client HTTP 200/VALID, 2560 samples/client; 2 probe HTTP 400/METADATA_MISMATCH; round completed, 5120 samples, hash before/after khác | B3 main API chưa gắn C3 ledger. Probe tên duplicate_update_rejected trả metadata mismatch, không phải evidence exact retry nonce/dedup. MLP scaled W06, không phải full CNN |
| C2 | `tests/integration/test_w09_c2_server_hash_verification.py`: 2 test source MLP (accepted round completed, mismatch round failed + hash preserved) | Snapshot server/serializer khác main, test file BOM; không có test output W09, chưa chạy lại |
| C3 | `reports/c3/week09/C3_W09_hash_ledger_audit.md`: 22 tests PASS, 30/30 verify cases, HTTP smoke + 2 client MLP readback VERIFIED, 5120 samples, theo báo cáo | JSON/JSONL local không commit, không trong input. Simulator in-memory; không xác minh độc lập; lịch C3 ghi khác brief cần xác nhận ngoài task |
| W09-C1/C4 | Chưa có branch snapshot / evidence W09 | PENDING_UPSTREAM; không nhận xét kết quả chưa thấy |

### 7.2. Findings cần chủ trì đóng trước khi nghiệm thu tích hợp

Mức ưu tiên dưới đây là đề xuất của A1 khi review source, không tự thay đổi nhiệm vụ owner. Các nhận định source không phải chứng cứ chạy lỗi thực tế; yêu cầu xác nhận bằng fixture/test được nhóm duyệt.

| ID / mức | Nhận định và dẫn chứng | Owner đề xuất | Điều kiện đóng |
|---|---|---|---|
| P0-01 — OPEN | Main B3 chỉ dùng B1 MockLedger. C3 W09 thêm ledger tùy chọn trong ClientHashAPIServer, direct FLServer.submit_update vẫn chỉ kiểm validator. Chưa có đường gate bắt buộc CFG-B; C2 snapshot mới nhất được gửi là server nền MLP cũ. | B3/C2/C3 | Khóa route CFG-B có gate mandatory (hoặc reject khi không có verified receipt); bảo toàn CFG-A đối chứng riêng; chạy trên main sau khi ghép |
| P0-02 — OPEN | Main/C3 client_hash_api.py::handle_submission so semantic hash với metadata, nhưng không thấy so đầy đủ các trường envelope/package với metadata đã ghi (task, round, model, version, client↔participant, update_id, n_k, nonce, timestamp); UpdateValidator đối chiếu context server nhưng không ràng buộc với ledger record. A2 offline đã có binding P1-01, cần dùng làm chuẩn đối chiếu. | B1/B3/C2/C3 | Kiểm tra binding từng trường trước chấp nhận; invalid/khác record phải reject, không đổi accepted count. Giữ model_signature gate riêng theo contract v2 |
| P0-03 — OPEN | Main preflight check_submission ghi reservation trước decode; lỗi không rollback. C3 branch có rollback cho decode/verify nhưng chưa thấy rollback/finalize reservation ở ledger write/readback fail hoặc C2 reject. C3 ledger ghi trước submit có thể tồn tại record đã verify nhưng chưa accepted; retry/idempotency ranh giới chưa khóa. | B3/C3/C2 | Thống nhất lifecycle/correlation ID, rollback reservation chưa committed hoặc trạng thái rejected rõ, receipt cũ không đếm hai lần; failure tests C4 cho partial failures/lifecycle |
| P0-04 — PENDING_ONLINE | C1/C4 vắng snapshot, C3 log/smoke và real API demo local chưa xuất; W09-C2 chỉ có 2 test source, chưa thấy actual 3-layer CNN HTTP + verify + ledger + aggregate. | C1/C2/C3/C4 | Cấp log test với commit pin, simulator mode, accept/reject/receipt, counts, hash before/after, quorum, CNN/MLP, Docker result. Không nghiệm thu từ report-only |
| P1-01 — OPEN | Decoder main (SHA LF 9f370ae65773) khác B1/C2/C3 (697d87e401e3). Main có kiểm version kiểu int, metadata entry và byte_length nghiêm hơn; nhánh C2 server/validator cũng khác main (còn MLP). | B2/C2/C3 | Rebase/merge theo main mới nhất, giữ decoder và server đa profile mới, so diff, re-run malformed + CNN/MLP; xác minh không conflict qua PR thực |
| P1-02 — OPEN | payload_sha256 do B3 tạo/truyền nhưng không được so trong handler main/C3. Serializer checksum và semantic hash vẫn hoạt động; đây là thiếu bằng chứng ràng buộc transport digest, không được suy ra mọi hash kiểm tra đều vô hiệu. | B2/B3/C2 | Chốt field bắt buộc hay telemetry; nếu bắt buộc thì verify full binary digest trước decode và audit; nếu chỉ telemetry ghi rõ policy |
| P1-03 — OPEN | B1/C3 không đồng nhất round 0, timestamp, unknown field/optional string, exact retry và alias mã lỗi; C3 canonical đọc lại nhưng không trực tiếp so metadata_hash khai báo trong write_hash. Preflight hiện có check B1, standalone interface vẫn cần lock. | B1/C3/C2 | Vector canonical + policy reject, timestamp UTC chuẩn, scope và table ánh xạ mã; không tự mở rộng v2; PENDING_MENTOR cho thay contract |
| P1-04 — OPEN | finalize_round bảo toàn global nếu FedAvg exception nhưng load_cpu_state_dict sau gán global_state nằm ngoài try; chưa thấy transactional rollback khi install state lỗi. Giới hạn request đồng thời/round finalize chưa có integration proof. | C2/C4 | Test fail ở aggregate/commit stage, atomic global update, no partial state, race/dedup check |
| P1-05 — W10 | Layer3 val-only probe thiếu Gear/RPM, 1 offline round, không có threshold chính thức, chưa có overhead và multi-round eval. | A2/A3/A4/C2 | Probe phân tầng 5 lớp trên val, nhiều seed/client/round, đánh giá robustness và telemetry; test giữ khóa |
| P2-01 — OPEN | W09-C2 test source có UTF-8 BOM; base server cũng BOM. Export CRLF nên chỉ so hash LF; C3 log .log và PNG A3 không có trong ZIP. | Owner liên quan / C4 | Kiểm BOM/LF ở Git blob khi ghép, chạy Ruff py310 + pytest toàn repo theo DoD; cấp PNG/log nếu reviewer cần |

Các điểm P0 là cổng chốt, không phủ định các phép thử offline đã đạt. Không yêu cầu A1 sửa src, tests, docs chung; người phụ trách upstream điều chỉnh tại thư mục riêng sau xác nhận.

## 8. Review chéo A1 ↔ C4 (REQ-08)

**Trạng thái:** `PENDING_W09_C4_ARTIFACT_AND_REVIEW`. Kế hoạch chỉ định A1 review integration failure tests/Docker của C4, C4 review báo cáo A1. Danh sách refs đã cung cấp chỉ tới C4 W08, chưa có W09-C4. Không nhận xét việc đạt/không đạt của C4 nếu chưa thấy bài, không approve PR và không tự ghi reviewer đã xác nhận.

Checklist review C4 khi nhận snapshot:

- [ ] Pin commit main + integration refs; xác nhận build/Docker reproducible, không dùng checkpoint giả mà không đánh dấu.
- [ ] Chạy cả happy path và reject path với profile CNN23/MLP23 trên cùng CFG-B simulator; phân biệt real HCRL vs synthetic fixture.
- [ ] Test mismatch hash/metadata, version, schema, malformed, NaN/Inf, missing record, authorization, exact retry và duplicate/replay; trường hợp G4/metadata không khớp phải fail-closed.
- [ ] Fault injection ledger write/read-back, timeout, quorum thiếu và lỗi aggregate/commit; xác nhận không aggregate rejected/quarantined, hash trước/sau giữ đúng quy tắc, no double count/retry/race.
- [ ] Ghi correlation task/round/client/update, code/layer, receipt, accepted count/n_k, global hash trước/sau; lưu log kết quả chạy và Docker exit status, phân biệt simulation.
- [ ] Xác nhận không ghi raw weights/CAN vào ledger, log không có bí mật, test/ruff/AST và SHA256 đúng version; review bidirectional và gửi nhận xét vào task W09-C4.

Cần owner C4 gửi branch/PR, đường dẫn test, Docker/runbook và test log; A1 bổ sung nhận xét/chốt checklist khi có dữ liệu. C4 review A1 sau khi bản hiện tại được gửi nội bộ. Reviewer sign-off: chưa có.

## 9. Phạm vi chuyển tiếp W10 và cổng nghiệm thu

1. **Integrity trước FedAvg:** Đóng P0-01..04, khóa một luồng CFG-B simulator có verify gate bắt buộc và evidence end-to-end. Ghi rõ nguồn gốc commitment, identity/role, fail-closed và policy exact retry. Chỉ gói hợp lệ và được chấp nhận được tổng hợp.
2. **Phân biệt blockchain simulator và thực:** Có receipt mô phỏng không đồng nghĩa Fabric. Nếu Mentor yêu cầu chain thật thì cần xác nhận platform, auth, consensus, durable audit, key management và read-back test trên testnet. PENDING_MENTOR.
3. **L2/L3, Byzantine/poisoning:** Các kết quả 4/4 chỉ là quan sát giới hạn W09. Đề xuất W10 thử Krum/Median hoặc cơ chế robust aggregation + L2/L3 với nhiều tỷ lệ client độc hại, nhiều seed/round và non-IID; đánh giá cả benign FRR, utility, FNR, no defense vs defense. Không tự chốt kỹ thuật/threshold hoặc tuyên bố chống mọi poisoning.
4. **Đánh giá tái lập:** Tách train/val/test, validation probe đủ lớp, so sánh counterfactual cùng baseline/split/seed, latency và bytes_tx/rx theo SEC-M05 CFG-B/CFG-A có log thật; giữ Test khóa; PENDING_CFG_B_ONLINE_TELEMETRY.
5. **Reviewer/nhóm trưởng:** Xác nhận mốc 31/12 theo brief, trạng thái PR, không tự phê duyệt quyết định PENDING_MENTOR (hash contract official lock, ngưỡng, nền chain, robust defense). Ghi bổ sung C4 review đúng 2 chiều.

## 10. Hướng dẫn tái lập, chất lượng và Definition of Done

### 10.1. Lệnh tham chiếu (chạy từ gốc đúng snapshot/integration ref do owner xác nhận)

Các lệnh dưới đây là cổng đề nghị reviewer chạy khi có Python/dependency, checkpoints và scenario đã cấp quyền; A1 **chưa** chạy các lệnh pytest/Ruff/Docker này. Không merge tất cả nhánh riêng vào main để chạy review. Dùng worktree/từng ref hoặc nhánh tích hợp do C1/nhóm trưởng chuẩn bị. Một số test cần file dữ liệu/checkpoint do nhóm cấp.

```powershell
git status
git log -1 --oneline
python -m pytest tests/w09_a2 -q
python -m pytest tests/w09_a3 -q
python -m pytest tests/w09_a4 -q
python -m pytest tests/w09_b1 -q
python -m pytest tests/federated/test_w09_hash_roundtrip_and_malformed.py -v
python -m pytest tests/w09_b3 tests/blockchain -q
python -m pytest tests/integration/test_w09_c2_server_hash_verification.py -q
python scripts/w09_c3/run_w09_c3_payload_audit.py
python scripts/w09_c3/run_w09_c3_api_smoke.py
ruff check --target-version py310
```

C1/C4: chạy đúng lệnh theo runbook W09 của owner khi nhận được, hiện chưa có đường dẫn đã xác minh.

SHA-256 LF của 3 đầu vào A2 dùng khi tái tính (theo manifest đã đối chiếu):

```text
70e6908688b9ad04021be88fc08831980b6a1d6a9a1fdb5b840aaa96fd667a01  results/w09_a2/w09_a2_fl_integrity_matrix.csv
05501c6cb927678a0780e4c690ff8c2c294627cd7ebafa54adb59a1705c30c3b  results/w09_a2/w09_a2_fl_integrity_summary.json
74e49fca1274f09ba60c5372ed3686455169a90f3c42e2456c384a74df2b0b6a  results/w09_a2/w09_a2_verify_audit_log.jsonl
```

Tái tính A3 không cần train/checkpoint, trên snapshot A3 có 3 artifact A2 ở root đã xác minh LF (nạp snapshot A2 vào thư mục review riêng, không commit tệp người khác):

```python
from pathlib import Path
from src.w09_a3.before_after_metrics import evaluate_w09_a3_from_artifacts
result = evaluate_w09_a3_from_artifacts(Path("."))
print(result["headline_findings"])
print(result["security_kpis"]["all_models"])
```

Kiểm manifest của **báo cáo A1** từ root repo (đúng tệp LF):

```powershell
Get-FileHash -Algorithm SHA256 reports/a1/week09/A1_W09_Verify_Aggregation_Flow_Review.md
Get-Content reports/a1/week09/SHA256SUMS.txt
git status --short
git diff --cached --check
```

Nếu Windows chuyển LF thành CRLF, kiểm byte chuẩn LF trước khi đánh giá manifest; không tự sửa digest để che sai lệch. Báo cáo kết luận dựa trên snapshot cụ thể, mọi commit/manifest mới phải review lại.

### 10.2. Ma trận DoD đề xuất

| Gate | Evidence hiện tại | Tình trạng |
|---|---|---|
| Hoàn thiện sơ đồ luồng, hợp đồng & reject matrix | §3–5, mapping evidence và trạng thái từng loại | COMPLETE_FOR_REVIEW |
| Kiểm tra đồng bộ A2/A3/A4 & B/C | §2, §6–7; so số liệu và source, C1/C4 chưa có | PARTIAL — OPEN_BLOCKERS |
| Trung thực bảo mật, trạng thái simulator, hash ≠ benign | §1, §3, §6, §9 | COMPLETE_FOR_REVIEW |
| Rà toàn luồng client→ledger→verify→FedAvg on combined ref | B3/C3 evidence riêng và findings; chưa có log combined independent | PENDING_ONLINE_E2E |
| Quality gates | AST chọn lọc 125/125; SHA LF input 34/34 present; A3 recompute 14/14; A4 36/36 đối chiếu; upstream test evidence riêng | PARTIAL — pytest/Ruff/Pyrefly/Docker chưa chạy độc lập |
| Phạm vi A1 & integrity gói | Chỉ 2 tệp trong reports/a1/week09; UTF-8 LF không BOM; manifest báo cáo | READY_FOR_INTERNAL_REVIEW — diff/merge check ở PR thật còn chờ |
| Review chéo C4 (REQ-08) & C4 review A1 | Checklist §8; chưa có snapshot/sign-off | PENDING_C4 |
| Tạo PR và ClickUp | Chỉ thực hiện sau khi Tấn/reviewer cho phép, gắn link PR thực và status đúng | PENDING_INTERNAL_APPROVAL |

**Kết luận cuối:** Hồ sơ A1 đủ nội dung rà soát trên 10 snapshot đã cung cấp và có kiến nghị cụ thể cho cổng REQ-09. Không xác nhận hoàn thành nghiệm thu toàn nhóm W09. Gửi Tấn và C4 rà soát bản này; cập nhật theo evidence mới và ý kiến reviewer trước mở PR. Không tự merge, tick DoD hay đóng task C4 khi chưa có xác nhận.
