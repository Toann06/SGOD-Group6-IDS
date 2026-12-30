# SGOD-P3-W08-A1 — Threat Model cho luồng cập nhật trọng số và ranh giới bảo mật

| Thuộc tính | Nội dung |
|---|---|
| Dự án | SGOD FL-BC-IDS — UTH, Nhóm 6 |
| Mã task | SGOD-P3-W08-A1 (ClickUp: z8tj1hzwg3) |
| Owner | Nguyễn Quốc Việt (A1) |
| Giai đoạn | GĐ3 — Tuần 8, 21–27/12/2026 (hạn 27/12/2026) |
| Phiên bản | v0.1 — bản trình review |
| Ngày lập | 21/12/2026 |
| Nhánh dự kiến | `docs/P3-W08-A1-weights-threat-model` |
| Trạng thái | `DESIGN_COMPLETE_HOLD_FOR_REVIEW` — hoàn thiện đặc tả threat model; chưa nghiệm thu các cơ chế bảo mật |

## 1. Mục đích và phạm vi

Mục tiêu của A1 tuần 8 là xác định tài sản bảo vệ, tác nhân đe dọa, trust boundary, tình huống sai lệch và yêu cầu kiểm soát của luồng **G3/G4/G5/G6**, làm đầu vào để A2 chọn phép kiểm đầu ra, A3 xây chỉ số/matrix đánh giá và A4 xây tình huống kiểm thử bảo mật có kiểm soát. Theo kế hoạch nhóm, W08-A1 có thể thực hiện độc lập, không phải chờ chốt model W07.

Ba lớp kiểm soát phải phân biệt:

1. **Integrity — toàn vẹn đường truyền và lưu trữ:** SHA-256 và bản ghi on-chain giúp đối chiếu weights nhận được với cam kết đáng tin cậy. Hash khớp chỉ chứng minh sự nhất quán của nội dung được băm với tham chiếu.
2. **Freshness — chống phát lại:** định danh phiên/vòng/client, nonce, update_id, trạng thái vòng và sổ chống trùng để bảo đảm một cập nhật đúng ngữ cảnh chỉ đóng góp tối đa một lần.
3. **Model robustness — phòng thủ đầu độc mô hình:** xác thực nguồn gửi, kiểm tra hợp đồng, kiểm tra chất lượng cập nhật và kết quả tổng hợp. **Blockchain hash tự thân KHÔNG chặn được nút biên bị chiếm quyền gửi weights độc hại nhưng có hash hợp lệ.**

Không tấn công hệ thống thật, không sinh mã khai thác/đầu độc, không sử dụng dữ liệu CAN gốc và không thay đổi thuật toán A2, A3, A4, B3, C2, C3. Không chốt thuật toán tổng hợp mới, ngưỡng poisoning, số client, nền tảng Blockchain hoặc quyết định Mentor. Mọi cơ chế mới trong tài liệu ở mức PROPOSED/OPEN cho đến khi được phê duyệt và có evidence tích hợp.

### 1.1. Nguồn chứng cứ nội bộ và cách đọc trạng thái

- **E1:** Kế hoạch phân công chi tiết A1 và quy ước kỹ thuật W06–W08 do nhóm cung cấp ngày 17/12/2026. Yêu cầu W08 phân tách ba lớp trên, giao báo cáo và SHA256SUMS đúng namespace.
- **E2:** Bản chụp `SGOD_W05_MAIN.zip` đã bàn giao trước đó (SHA-256: `a656cd560e86c3a2e38c6231566cf008670876f51393c959116472cee6c9a528`), đặc biệt `docs/fl_contract.md`, `docs/blockchain/hash_contract.md` Draft v0.2, `docs/federated/weights_serialization.md`, mã nguồn C2/C3 và log test. Đây là snapshot lịch sử, **không phải checkout main mới nhất tại W08**.
- **E3:** Bản xuất `docs/model_interface.md` v1.0 (W05-A1, trạng thái TECHNICAL_LOCK_PENDING_MENTOR); bản xuất nhận trong W06, hash có thể khác Git do encoding PowerShell. Kế thừa bridge reorder keys và canonical weights hash, không sửa interface trong W08.
- **E4:** Review A1 W06 (PR #55 đã tạo, chờ review) và hồ sơ A2/A3: MLP 1.0.0 (frame_2d), CNN/LSTM 2.0.0 (sequence_3d), checkpoint lựa chọn trên Val; CNN23 chỉ là ứng viên tích hợp PROPOSED. Threat model áp dụng theo model_signature/contract đang khóa, không phụ thuộc kết quả chọn cuối.
- **E5:** Tài liệu tham khảo bên ngoài tại mục 11 (NIST SHS, replay resistance và taxonomy AML).

Quy ước: **CODE_PRESENT_IN_SNAPSHOT** = thấy logic trong E2, chưa xác thực runtime mới; **REPORTED** = kết quả log/tài liệu thành viên cung cấp; **PROPOSED** = yêu cầu thiết kế mới; **OPEN/NOT_RUN** = thiếu bằng chứng hoặc còn cần phối hợp. Không dùng PASS của W04/W05 thay thế nghiệm thu W08/GĐ3.

## 2. Tài sản, tác nhân và giả định tin cậy

### 2.1. Tài sản cần bảo vệ

| ID | Tài sản | Thuộc tính cần bảo vệ | Hậu quả nếu bị xâm phạm |
|---|---|---|---|
| AS-01 | Global checkpoint W_(t-1), W_t, model config/signature | Integrity, authenticity, version, availability | Local training sai nền hoặc triển khai IDS sai phiên bản |
| AS-02 | Local update W_t^(k), delta và weights hash | Integrity, authenticity, confidentiality | Tổng hợp sai hoặc lộ thông tin từ cập nhật mô hình |
| AS-03 | task_id, round_id, client_id, update_id, nonce, num_samples, base-model reference | Authenticity, freshness, binding, correctness | Cộng lặp, sai vòng, sai trọng số FedAvg |
| AS-04 | Bản ghi Blockchain/hash, trạng thái finality, sổ dedup | Integrity, availability, auditability | Xác minh nhầm, mất truy vết hoặc không đóng vòng được |
| AS-05 | Dataset/partition, scaler, profile/class order, Val/Test khóa | Confidentiality, provenance, quality | Leakage, đánh giá sai, chất lượng IDS suy giảm |
| AS-06 | Danh tính client/server, khóa xác thực và quyền ghi/đọc | Confidentiality, authenticity, authorization | Giả mạo client hoặc thay thế cam kết/hash |
| AS-07 | Audit log, kết quả kiểm định và round status | Integrity, availability, traceability | Không truy ra nguyên nhân, báo cáo sai kết quả |

### 2.2. Tác nhân đe dọa và giả định

| Tác nhân | Khả năng giả định (mô hình phòng thủ) | Giới hạn / giả định |
|---|---|---|
| Tác nhân trên đường truyền | Gói tin có thể hỏng, bị thay thế, bị trì hoãn hoặc gửi lặp | Không giả định có thể phá SHA-256; đường truyền và metadata cần xác thực |
| Client lỗi vô ý | Mất kết nối, retry, lỗi dtype/shape, sai profile/phiên bản, dữ liệu dị biệt | Phân biệt lỗi kỹ thuật và hành vi ác ý, không quy kết từ kết quả bất thường đơn lẻ |
| Client được cấp quyền nhưng bị chiếm quyền | Có thể cung cấp update sai chất lượng, hash/metadata nhất quán hoặc khai báo num_samples thiếu trung thực | Không tin chất lượng chỉ vì xác thực thành công; có rủi ro dư ngay cả khi mọi hash hợp lệ |
| Thành phần xác minh/ledger không sẵn sàng | Thiếu/trễ bản ghi, timeout, trạng thái chưa xác nhận | Không coi lỗi hạ tầng là phát hiện poisoning; không fail-open ở CFG-B |
| Server/khóa quản trị bị chiếm quyền, hoặc nhiều nút thông đồng | Có thể làm mất nguồn tham chiếu đáng tin hoặc phá giả định phòng thủ | Rủi ro dư nghiêm trọng; ngoài phạm vi đảm bảo W08, cần quản trị khóa/giám sát và phân quyền riêng |

Giả định để diễn giải integrity on-chain: cơ chế đồng thuận/finality, quyền ghi và danh tính tham chiếu của ledger được bảo vệ theo thiết kế được duyệt; bản ghi được đọc từ nguồn xác thực đúng task/network/contract. Không mặc định Blockchain tuyệt đối bất biến, luôn sẵn sàng hoặc có thể khắc phục một server bị chiếm quyền. Blockchain mô phỏng chỉ kiểm tra logic trạng thái, không thể chứng minh an ninh mạng phân tán thực.

Mô hình phân loại rủi ro theo STRIDE ở mức thiết kế: giả mạo danh tính (S), sửa dữ liệu (T), chối bỏ/truy vết (R), lộ thông tin (I), từ chối dịch vụ (D), leo thang quyền (E). Không phải đánh giá xác suất định lượng.

## 3. Luồng dữ liệu và ranh giới tin cậy G3/G4/G5/G6

### 3.1. Sơ đồ logic

```text
              TB1: server / client / mạng truyền (OFF-CHAIN)
    [C2 FL Server] -- G3: W_(t-1) + round context + hash --> [B3 Client k]
          ^                                                   |
          |                   Train-only partition            |
          |                                                   v
          +-- G4: W_t^(k) + metadata + weights hash ----------+
          |
          v
    [Kiểm định hợp đồng, nguồn gửi, freshness, canonical hash]
          |
          | CFG-B: TB2 ranh giới Server <-> C3 / Ledger
          +-- G5: đăng ký cam kết hash + metadata định danh --> [Ledger]
          |                                                        |
          +<-- G6: tra bản ghi đúng context, kiểm hash/finality ----+
          |
          v
    [Cổng kiểm tra chất lượng / quarantine — PROPOSED]    TB3
          |
          v
    [Tập update được phép tổng hợp S(t) -> FedAvg -> Val gate]
          |
          v
    [Commit global checkpoint hoặc giữ nguyên mô hình trước]
                  |
                  +-- G3 cho vòng tiếp theo
```

G5/G6 thể hiện đặt cam kết và kiểm chứng lại cam kết theo hợp đồng C3. Nếu C3 triển khai thành phần đăng ký khác, cần thống nhất chủ thể có quyền ghi và binding danh tính. Mã nguồn snapshot chỉ xác nhận serializer/transport C2/C3; sơ đồ không khẳng định smart contract đã triển khai.

| Cổng | Dữ liệu / chủ thể | Ranh giới & kiểm soát thiết kế | Khi không đạt |
|---|---|---|---|
| **G3** Server → Client | GlobalWeightsPackage: task, round, model identity/signature, state_dict, global_model_hash, round config | Xác thực nguồn server; đúng vòng/model; dtype, key/shape, finite, hash trước load; đối chiếu model/base reference từ nguồn tin cậy | Không load, không train theo gói lỗi; log nguyên nhân |
| **G4** Client → Server | ClientUpdatePackage: local state_dict, task/round/client/update/nonce, n_k, canonical weights hash | Xác thực client được phép; kiểm hợp đồng, dedup, freshness, canonical hash sau decode/reorder; đóng băng snapshot kiểm định | Từ chối hoặc cách ly; không đưa vào S(t) |
| **G5** Ghi cam kết Blockchain | C3/Server có quyền ghi: hash, định danh, version, metadata tối thiểu; transaction_id, recorded_at | Chỉ chuyển bản cập nhật đã qua precheck; đúng ledger, quyền ghi, chống trùng và xác nhận bản ghi | Pending/failed, không đánh dấu verified |
| **G6** Kiểm chứng Blockchain | Server/C3 tra bản ghi đã xác nhận theo context và tự recompute hash | So weights hash với cam kết, metadata, danh tính/context, version, freshness và finality; xác minh chính bytes sẽ aggregate | INVALID/NOT_FOUND/PENDING hoặc lỗi context → không aggregate ở CFG-B |

TB1 cần kênh được xác thực/bảo vệ, TB2 bảo vệ quyền ghi và nguồn tham chiếu của cam kết, TB3 xem xét chất lượng mô hình trước khi cho phép phát hành. TB3 không đồng nhất với bảo mật Blockchain. Đối với CFG-A (FL thuần), G5/G6 **NOT_APPLICABLE**, vẫn phải có integrity/authentication/freshness cơ bản tại G3/G4; không gán VERIFIED_ON_CHAIN. CFG-B (FL + Blockchain) thêm cổng xác minh cam kết và không bỏ qua G6 khi chain gặp lỗi.

### 3.2. On-chain / off-chain

Kế thừa C3 Draft v0.2: on-chain là cam kết SHA-256 và metadata định danh cần thiết: contract_version, task_id, model_id/version, round_id, update_id, participant_id, weights_hash, hash_algorithm, serialization_version, nonce, num_samples khai báo, metadata_hash nếu triển khai, recorded_at và tham chiếu giao dịch. Dùng client ID giả danh được cấp quyền, không ghi thông tin cá nhân. Việc có lưu đầy đủ num_samples/nonce hay cam kết metadata và giữ phần chi tiết off-chain cần C3/nhóm xác nhận (minimize disclosure nhưng vẫn có binding và audit).

Off-chain: toàn bộ weights, checkpoint, manifest, scaler_stats, profile, metrics, log chi tiết và raw CAN/HCRL. Không đưa private keys, credentials hoặc raw data lên chuỗi hay Git. Hash không mã hóa dữ liệu, không bảo đảm bí mật hay ngăn suy luận thông tin từ weights; bảo mật truyền/lưu, giới hạn truy cập và retention là kiểm soát riêng.

## 4. Lớp A — Toàn vẹn đường truyền / cam kết SHA-256

### 4.1. Phân biệt các miền hash

| Giá trị | Miền đầu vào | Vai trò |
|---|---|---|
| `global_model_hash`, `weights_sha256`, `state_dict_sha256` | A2/C2 canonical state_dict: key names, shape, float32 little-endian C-order bytes theo chuẩn `sgod-torch-bin-v1` | Định danh nội dung trọng số G3/G4; server tự tính lại |
| C3 payload integrity checksum | Metadata length + metadata JSON bytes + tensor bytes theo wire format v1 | Phát hiện hỏng payload ở serializer; không thay canonical weights hash |
| Hash toàn payload C3 (nếu bổ sung) | Toàn bộ bytes của wire envelope/payload được định nghĩa | Miền riêng; không truyền trường này làm weights_sha256 |
| `checkpoint_sha256` | File .pt đã lưu | Kiểm tra bytes artifact/checkpoint, không thay hash ngữ nghĩa tensor |
| `metadata_hash` (nếu triển khai) | Canonical JSON theo danh sách trường của contract_version v2 | Ràng buộc định danh và giá trị hash với metadata đã cam kết; không xác nhận khai báo trung thực |
| `model_signature` | Schema/kiến trúc và định danh cấu trúc model theo A2 | Xác minh tương thích; **không phải chữ ký số danh tính** |

Theo NIST FIPS 180-4 [R1], digest dùng để đối chiếu sự thay đổi của dữ liệu. SHA-256 có đầu ra 256 bit, nhưng độ dài/hash match không tự cung cấp xác thực nguồn. Checksum do bên gửi đính kèm không phải một cam kết độc lập nếu cả dữ liệu và checksum đều có thể bị thay thế trước khi nhận. Nếu G5 chỉ đăng ký giá trị đã nhận, phải xác thực nguồn, metadata và kiểm tra giá trị cam kết gắn đúng payload trước khi ghi. Một bản ghi chain được tạo sau khi nội dung đã sai không chứng minh nội dung nguyên thủy hợp lệ.

### 4.2. Quy tắc liên nhóm bắt buộc trước khi aggregate (thiết kế)

1. Kiểm tra envelope, version, kích thước/giới hạn tài nguyên; reject dữ liệu không hợp lệ trước khi cấp phát hoặc nạp model. C3 binary decoder kiểm tra format/checksum; chỉ giải mã dữ liệu tensor, không nạp đối tượng tùy ý.
2. Sau decode, xác thực đủ key/shape/dtype; C3 sắp xếp theo tên, C2 yêu cầu thứ tự đăng ký của model. Kế thừa W05-A1: dùng cầu nối `reorder_state_dict_for_model(decoded_sd, expected_keys)` hoặc API tương thích của model đã khóa. Không tự cast sai dtype để hợp thức hóa input.
3. Tính lại `compute_state_dict_sha256` đúng chuẩn A2/C2, so với hash tham chiếu đáng tin. C2 ghi nhận `WEIGHTS_HASH_MISMATCH` trong snapshot nếu không khớp. G5/G6 phải dùng **đúng miền canonical weights hash**, không dùng SHA-256 toàn bytes C3 thay thế. Ánh xạ `weights_hash ← weights_sha256` theo FL contract; C3 phải xác nhận version của thuật toán canonical hash và version wire serializer là hai khái niệm, không so digest của miền khác nhau.
4. Canonical metadata dùng contract version cố định; C3 v2 định nghĩa field allowlist, UTF-8, sort keys, không NaN/Inf, phân biệt null với absent và loại bỏ metadata_hash/signature/server fields theo contract. Ánh xạ tên `participant_id ← client_id`, `timestamp ← submitted_at_utc`. Thêm binding fields mới chỉ sau khi thống nhất phiên bản.
5. G5 ghi cam kết của update đã kiểm tra, chỉ coi đã ghi nhận khi xác nhận theo chính sách ledger. G6 đọc record đúng task/round/client/update/version, kiểm tra context/hash bằng dữ liệu thực nhận; `VALID` của hash không phải ACCEPTED_FOR_AGGREGATION. Giữ snapshot bất biến giữa verify và FedAvg: không tái sử dụng đối tượng mutable chưa kiểm tra lại.
6. Nếu payload hỏng, hash/metadata mismatch hoặc record chưa xác nhận: loại/cách ly khỏi S(t), lưu audit và không tự động sửa weights/hash cho khớp. Nếu chain không tìm thấy cam kết hoặc không truy cập được, ghi NOT_FOUND/PENDING/UNAVAILABLE phù hợp; không fallback âm thầm sang CFG-A.

**Biên bảo vệ:** Lớp A chống sai lệch nội dung *so với tham chiếu được cam kết và xác thực*. Không bảo đảm freshness, không chứng minh model học đúng, không ngăn client có quyền tạo update sai từ đầu.

## 5. Lớp B — Chống phát lại / sai ngữ cảnh

NIST SP 800-63B-4 [R2] mô tả nguyên tắc freshness thông qua nonce/challenge trong xác thực. Áp dụng nguyên tắc đó cho FL cần trạng thái phía verifier, binding danh tính/context và chống trùng; không chỉ gửi thêm một chuỗi nonce.

### 5.1. Định danh, scope và phiên bản

| Trường | Ý nghĩa và ràng buộc |
|---|---|
| `task_id` | Định danh phiên FL duy nhất, không tái sử dụng khi khởi tạo phiên mới |
| `round_id` | Round active của server; bắt đầu huấn luyện từ 1, tăng đơn điệu; 0 dành cho init theo FL contract |
| `client_id` / `participant_id` | Phải thuộc client được phép tham gia task/round, gắn với danh tính đã xác thực, không tin string tự khai |
| `update_id` | Duy nhất trong task theo C3 v2; cùng ID với nội dung khác là xung đột |
| `nonce` | Duy nhất theo (task_id, participant_id) trong C3 v2, không chỉ trong round; verifier lưu trạng thái để thực thi |
| `model_id`, `model_version`, `model_signature` | Khớp model được khóa. Không đồng nhất model_version với round_id |
| `base_model_hash` | PROPOSED: liên kết G4 với đúng global checkpoint G3 đã phát của round; cần nâng contract/binding rõ ràng vì snapshot ClientUpdatePackage chưa chứa trường này |
| `num_samples` | int dương, không bool; khớp mẫu/window huấn luyện thực tế theo protocol B1/B3. Là metadata có tác động FedAvg, cần provenance/binding |
| Timestamp | UTC và record time của verifier hỗ trợ audit/hạn nhận; không dùng thời gian client đơn độc để xác nhận freshness |

### 5.2. Trạng thái và xử lý retry

- G3: client xác nhận task/round hiện hành, identity server, model signature, checkpoint hash; không tiếp tục train từ gói cũ sau khi đã hoàn tất vòng. Nếu client restart, cần khôi phục trạng thái tin cậy hoặc đồng bộ lại trước khi nhận.
- G4: server kiểm tra active round, allowlist/danh tính client, uniqueness của tuple (task_id, round_id, client_id), update_id và nonce theo scope trên. Cặp đúng vòng nhưng sai base model/contract không được aggregate theo đề xuất mới.
- Một retry đúng cùng update_id, nonce, canonical hash và metadata đã cam kết có thể trả kết quả trước (idempotency); **không tạo thêm một phần tử của S(t), không tăng n_k/total_samples**. Trùng identity nhưng nội dung hoặc metadata khác: từ chối và ghi audit, không ghi đè bản accepted.
- Cần reservation/commit atomic với sổ dedup và G5/G6, kiểm tra race/retry đồng thời; lưu trạng thái đủ để phục hồi server/round. Không đánh dấu vĩnh viễn một client đã accepted khi check còn pending; tách PENDING, REJECTED và ACCEPTED, chính sách timeout/cleanup theo nhóm.
- Ledger xác nhận bản ghi cũ không làm bản ghi đó hợp lệ cho vòng mới. Việc kiểm lại đúng hash, cùng bytes, hoặc nonce không trống không chứng minh gói mới. Cần xác thực danh tính và binding toàn bộ ngữ cảnh tại G3/G4/G5/G6; chữ ký số hoặc authenticated transport/session binding là PROPOSED, không xem là sẵn có.

**Bằng chứng snapshot:** `src/fl/validation.py::UpdateValidator.validate()` kiểm tra task/round/model/signature, client/update/nonce nonempty, canonical weights hash và không chấp nhận trùng tuple (task, round, client). `mark_accepted()` lưu tuple; `reset_round()` tăng round và clear set. Không thấy sổ nonce/update_id độc lập qua vòng, xác thực allowlist/danh tính, persistence, base_model_hash trong ClientUpdatePackage của snapshot. Đây là điểm OPEN khi đối chiếu phiên bản mới, không tuyên bố lỗ hổng còn tồn tại trên main hiện tại. C3 Draft v0.2 §6.4 yêu cầu scope mạnh hơn; cần C2/C3 đồng bộ.

**Biên bảo vệ:** Lớp B chống gói cũ/duplicate hoặc sai context trong phạm vi xác thực và sổ trạng thái. Một update hoàn toàn mới từ client được cấp quyền vẫn có thể làm suy giảm mô hình; freshness không phải kiểm tra chất lượng.

## 6. Lớp C — Phòng thủ Model Poisoning và chất lượng cập nhật

Theo NIST AI 100-2e2025, §2.3.4 [R3], client bị kiểm soát có thể gửi cập nhật bất lợi cho global model trong FL; tác động có thể là suy giảm chất lượng chung hoặc sai lệch có mục tiêu. Đầu độc mô hình (weights/parameters) khác đầu độc dữ liệu huấn luyện (data poisoning). W08 tập trung luồng weights; các kiểu tấn công chỉ được mô tả về mục tiêu phòng thủ, không trình bày cách tạo payload tấn công.

### 6.1. Vì sao Blockchain hash không đủ?

Giả sử một nút biên có danh tính hợp lệ phát hành update có chất lượng xấu từ trước khi tạo cam kết. C3 có thể lưu đúng hash của update đó; C2 tính lại vẫn khớp. Nếu đúng round và nonce thì freshness cũng có thể đạt. Từ hai kết quả đó chỉ suy ra nội dung khớp cam kết và đúng ngữ cảnh theo verifier, **không suy ra update đáng tin về ngữ nghĩa**. Cần quality gate độc lập và kết quả kiểm thử của A2/A3/A4; không gắn status POISONING_DETECTED chỉ vì hash mismatch, cũng không gắn status SAFE_MODEL vì hash match.

### 6.2. Phòng thủ nhiều tầng (PROPOSED; chưa chốt thuật toán)

| Tầng | Biện pháp | Kết luận / giới hạn |
|---|---|---|
| Kỹ thuật hợp đồng | Kiểm shape/keys/model/float32/finite/domain, metadata; không nhận checkpoint sai kiến trúc | Loại input lỗi cấu trúc; update hữu hạn đúng schema vẫn có thể sai chất lượng |
| Danh tính & provenance | Xác thực client, phân quyền, policy tham gia vòng, đối chiếu n_k theo partition/vết huấn luyện; kiểm base model | Hạn chế giả mạo và khai sai; client hợp lệ bị chiếm quyền vẫn là rủi ro |
| Sàng lọc chất lượng update | A2 nghiên cứu phép kiểm output/weights, kiểm độ sai lệch so baseline/global theo cùng profile; chính sách ngưỡng, reason, quarantine do nhóm xác nhận | Không tự kết luận từ độ lệch lớn; Non-IID hợp lệ có thể khác đáng kể |
| Tổng hợp có điều kiện | Chỉ dùng các cập nhật được cho phép, cân theo n_k, kiểm finite sau aggregate. Có thể nghiên cứu clipping/robust aggregation ngoài baseline FedAvg nếu nhóm quyết định | FedAvg không tự chống poisoning; thay thuật toán phải version/config và đánh giá riêng |
| Val/holdout gate | So global candidate với global trước/clean baseline theo protocol A3, Accuracy/Macro-F1/FPR/FNR lớp và stability. Đóng băng Test; không chọn ngưỡng bằng Test | Chỉ đánh giá trên dữ liệu đại diện; suy giảm nhỏ/targeted có thể không hiện trong metric chung |
| Response/rollback | Quarantine update hoặc candidate global, giữ checkpoint tốt gần nhất, audit và review trước release | Chưa đảm bảo nhận diện mọi client xấu; không gán nhãn malicious tự động |

FedAvg kế thừa: với S(t) là các update duy nhất đã được phép aggregate và n_k > 0, \(W_t = \sum_{k\in S(t)} (n_k/\sum_{j\in S(t)}n_j) W_t^{(k)}\). Snapshot C2 dùng float64 accumulator và float32 output, chặn NaN/Inf; n_k kiểu int dương. Tính hợp lệ kiểu dữ liệu n_k không đồng nghĩa số mẫu được khai trung thực. Không tự đặt số client hay ngưỡng bắt buộc; nếu dưới min_fit_clients theo cấu hình đã duyệt thì giữ W_(t-1) và đánh dấu round_failed, không chia 0, không coi là vòng thành công.

Cần phân biệt hai commit: `accepted_for_aggregation` là cho phép góp vào candidate round theo quy trình, `released_global_checkpoint` sau quality gate là một quyết định riêng. Snapshot `FLServer.finalize_round()` cập nhật state khi FedAvg thành công; việc stage candidate → Val gate → commit/rollback có điều kiện là PROPOSED, chưa có evidence triển khai W08. Không gọi checkpoint frozen chỉ vì hash đã ghi nhận; freeze/version theo Model Interface và selection protocol A2/A3.

W08 không đặt ngưỡng Δ metric, không chọn robust aggregation hay tỷ lệ client bất thường thay A2/A3/A4. Mọi threshold phải được chọn bằng validation/clean controls trước khi chạy test khóa, có đường xử lý thiếu lớp, có báo false alarms/missed detections và ảnh hưởng model. Không công bố chứng minh chống mọi poisoning.

## 7. Sổ rủi ro và tiêu chí kiểm định ở mức yêu cầu

Độ nghiêm trọng là đánh giá tác động định tính đề xuất: HIGH = có thể thay đổi integrity/chất lượng IDS hoặc vòng FL; MEDIUM = suy giảm khả dụng/traceability đáng kể. Likelihood chưa đo. Ma trận sau xác định *kỳ vọng* của cổng bảo vệ, **không phải kết quả test A4**. Tất cả case còn NOT_RUN trên W08; mã trạng thái cụ thể dưới đây phải đối chiếu API, không tự đổi enum nhóm.

| ID / STRIDE / mức | Đe dọa hoặc điều kiện | Lớp & kiểm soát mong đợi | Expected outcome / rủi ro dư |
|---|---|---|---|
| TM-01 T HIGH | G3 global weights hoặc G4 update không khớp hash tham chiếu đáng tin | A; checksum + canonical hash, context authenticated | REJECT trước load/aggregate. Nếu tham chiếu cũng bị thay đổi trước khi cam kết, hash một mình không bảo đảm |
| TM-02 T HIGH | Gói weights đúng nội dung nhưng model/profile/version/key/dtype không tương thích | A + contract guard | REJECT, không tự chuyển kiến trúc hoặc ép dtype. Canonical digest không thay thế contract |
| TM-03 T/R HIGH | Metadata hoặc num_samples không khớp cam kết | A/B; metadata binding, provenance | METADATA_MISMATCH/REJECT; khai sai ngay từ đầu còn phải kiểm provenance |
| TM-04 T/R HIGH | Một update cũ hoặc sai task/round được nhận lại | B; active context + base binding | REJECT; hash có thể vẫn VALID; server restart cần state phục hồi |
| TM-05 T/R HIGH | Retry hợp lệ, hoặc update thứ hai cùng client/round | B; idempotency + dedup atomic | Trả kết quả cũ hoặc reject; S(t) không tăng. Xử lý concurrent/resume |
| TM-06 S/E HIGH | Client string/metadata chưa xác thực hoặc không có quyền | A/B; identity/authorization | REJECT; không chỉ kiểm nonempty/hash. Credential bị chiếm là rủi ro dư |
| TM-07 T HIGH | Client xác thực gửi update mới, hợp lệ về cấu trúc và toàn vẹn nhưng giảm chất lượng model | C; sàng lọc + Val gate + quarantine theo chính sách duyệt | INTEGRITY_VALID có thể xảy ra; quality status riêng; chưa có đảm bảo phát hiện |
| TM-08 D HIGH | Blockchain unavailable, record thiếu/chưa final hoặc verify timeout trong CFG-B | A/B; fail-closed, retry có giới hạn theo policy | PENDING/NOT_FOUND/UNAVAILABLE; không aggregate update chưa verified |
| TM-09 D MEDIUM | Gói lỗi/thiếu client làm S(t) dưới min_fit_clients | A/B/C; resource limits, quorum, graceful stop | ROUND_FAILED, không đổi global/không chia 0; không giả FAIL thành PASS |
| TM-10 I HIGH | Weights/log/metadata chứa thông tin nhạy cảm bị lộ | Phân quyền, truyền/lưu bảo mật, on/off-chain minimization | Không lưu raw CAN, private keys, weights on-chain; FL/hash không tự bảo đảm privacy |
| TM-11 R/E HIGH | Sổ dedup hoặc nguồn cam kết bị sửa/xóa, sai quyền ledger | TB2; audit, ACL, identity, persistence/finality | Không tin bản ghi sai context, review incident; server/ledger bị kiểm soát ngoài bảo đảm W08 |

### 7.1. Handoff cho nhóm A2/A3/A4 và C2/C3

- A2 (W08-A2): phép kiểm tác động trên output/weights, lựa chọn baseline/config, cách đánh giá model trước/sau và giới hạn. A1 chỉ cung cấp yêu cầu kiểm tra độc lập chất lượng.
- A3 (W08-A3): định nghĩa metric và security test matrix, ghi kết quả từng lớp A/B/C riêng; phân biệt expected/observed và SYNTHETIC/REAL. Gợi ý metadata chung: test_id, threat_id, gate, baseline_ref, verdict, reason, origin, sample_count và artifact hash. Thiết kế detection rates và ngưỡng chính thức thuộc A3/A2.
- A4 (W08-A4): thiết kế các case sửa weights/replay/poisoning có kiểm soát trên môi trường thử nghiệm đã được cho phép, kết quả kỳ vọng theo threat IDs, không chạy trên hệ thống thật. Có clean control và ca lỗi kỹ thuật/Non-IID hợp lệ để đánh giá false positives.
- B3/C2: xác nhận policy identity, freshness, n_k, shared model_signature/scaler; cung cấp evidence G3/G4, rejection, dedup khi retry và round failure, adapter sequence_3d nếu chọn model chuỗi.
- C3: thống nhất miền hash, version, on-chain record, write authorization, finality, metadata binding và trạng thái G5/G6. Chỉ thử nghiệm mô phỏng nếu label SYNTHETIC/MOCK; chưa tuyên bố blockchain thật.

Tối thiểu mỗi log kiểm định cần task_id, round_id, client_id giả danh, update_id, model version/signature, hash tham chiếu/hash tính lại (khi phù hợp), integrity_status, freshness_status, identity_status, quality_status, accepted_for_aggregation, reason, tx_ref/state (CFG-B), event time (UTC) và origin. Các trạng thái logic (PROPOSED) như NOT_APPLICABLE, NOT_RUN, PENDING, VALID, INVALID, REJECTED, FLAGGED và APPROVED phải tách theo từng lớp; không gộp thành một cờ an toàn duy nhất. Không đưa raw weights/dữ liệu hoặc khóa xác thực vào log.

## 8. Đối chiếu triển khai hiện có (snapshot E2) và gap cần đóng

| ID | Bằng chứng đã xem | Trạng thái | Việc cần xác nhận ở bản mới |
|---|---|---|---|
| GAP-01 | `src/federated/serialization.py::serialize_weights()/deserialize_weights()`: versioned binary, checksum SHA-256; sorted names/little-endian | CODE_PRESENT_IN_SNAPSHOT | C3 xác nhận canonical state_dict hash vs checksum và bridge, giới hạn tài nguyên/độ dài envelope |
| GAP-02 | `src/fl/transport.py`: encode/decode G3/G4; dtype float32 và finite, metadata envelope | CODE_PRESENT_IN_SNAPSHOT | Authenticated transport/binding metadata và xác thực nguồn; adapter không tự xác thực danh tính |
| GAP-03 | `src/fl/validation.py`: G4 task/round/model signature, keys, shape, dtype, CPU, contiguous, finite, canonical hash, duplicate client tuple | CODE_PRESENT_IN_SNAPSHOT | Nonce/update_id uniqueness theo C3, allowlist/auth, persistent dedup/retry atomic, base checkpoint binding |
| GAP-04 | `src/fl/server.py`: submit_update gọi validator, state lifecycle và preserve old weights khi thiếu accepted clients | CODE_PRESENT_IN_SNAPSHOT | Tách pending/accepted, tích hợp G5/G6 trước FedAvg; evidence round fail nếu chain unavailable |
| GAP-05 | `src/fl/aggregation.py`: FedAvg cân n_k và finite checks; E3 quy định no mix model/profile | CODE_PRESENT_IN_SNAPSHOT | n_k provenance, quality/promotion gate; không tự coi FedAvg robust |
| GAP-06 | `docs/blockchain/hash_contract.md` Draft v0.2 §7–11 mô tả register/verify/giới hạn; `blockchain/contracts/` trong snapshot chỉ có .gitkeep | PROPOSED/OPEN | Phiên bản triển khai ledger thật/mô phỏng, quyền ghi, giao dịch/finality, mã lỗi và log G5/G6 |
| GAP-07 | E3 quy tắc canonical hash và reorder keys; W06 model MAJOR 2.0.0 nếu chọn sequence | REPORTED / DESIGN | Kiểm tra đúng model/version/profile và artifact bytes hiện hành, không mix MLP/CNN/LSTM trong round |
| GAP-08 | Chưa có kết quả W08-A2/A3/A4 trong bộ chứng cứ | OPEN | Chọn validation method, test matrix, thresholds và đo tác động theo trách nhiệm từng người |

Không tự nhận sửa GAP-01..08 trong W08-A1. Bản review hiện chỉ xác định ranh giới và yêu cầu kiểm soát; khi có code mới cần đối chiếu lại các gap, tránh đánh giá phiên bản hiện hành dựa duy nhất trên snapshot cũ.

## 9. Evidence kiểm tra tài liệu và phạm vi test

| Hạng mục | Kết quả | Phạm vi |
|---|---|---|
| Đọc và đối chiếu source/contract | DONE | E2/E3, G3/G4 package, validator/serializer/server, G5/G6 draft |
| AST Python 3.10 | 6/6 PASS | Parse đúng file snapshot: src/fl/contracts.py, server.py, transport.py, validation.py, aggregation.py và src/federated/serialization.py; không phải chạy chức năng |
| SHA-256 nguyên lý | 3/3 PASS (SYNTHETIC) | Kiểm bằng thư viện hashlib trên chuỗi bytes vô nghĩa: cùng nội dung cùng digest; hai nội dung khác cho digest khác trong fixture; mismatch với digest tham chiếu đã lưu. Không có model, service hay chain thật |
| Phạm vi log C2/C3 cũ | REPORTED: 56 passed, 2 warnings | `results/weights_serialization/fl_combined_test_results.txt` trong E2: serialization 15, endian 2, package adapter 4, TCP loopback 1, FL Server 29, Local Client 5. Đây là bộ test kết hợp lịch sử, không phải test riêng A1/W08 |
| Kiểm thử thực G3/G4/G5/G6, replay, poisoning | NOT_RUN | Không có checkout W08/running ledger/fixture bảo mật và Torch/pytest trong môi trường soạn báo cáo; không báo cáo số phát hiện hoặc tỷ lệ bảo vệ |
| Ruff/Pyrefly/pytest full repo | NOT_RUN | Nhánh A1 chỉ thêm hai file docs; cần chạy quality gates từ repo thật trước review theo quy định nhóm, không mượn kết quả test cũ làm PASS |
| Integrity gói bàn giao | Kiểm bằng SHA256SUMS | UTF-8 không BOM, LF; verify bytes báo cáo, không tự hash SHA256SUMS |

Dấu vân tay file nguồn quan trọng trong E2 (phục vụ định danh bản chụp review, không phải hash update hoặc chứng chỉ an toàn):

| Tệp | SHA-256 |
|---|---|
| docs/fl_contract.md | `bf775827c38ac4270744dfd0f368973b8c49292c64589116ff44c6fe69163f6a` |
| docs/blockchain/hash_contract.md | `bdbd8c749a710af28ce7dc0e3bec81ef6db52b6e0209ecceaea8d7af475880ff` |
| docs/federated/weights_serialization.md | `51becbe33914e70f5be78497e42243a4d529e0c7931eb594a50982c501cb9128` |
| src/fl/validation.py | `1e68e05d6a04ac77dfe07f4af5a862ef51966993f6db3ff2fbaa13badccf3d10` |
| src/fl/server.py | `c3e44b65b6cb4532655e120abec284300acba94fb53b3e0d616036a8277df401` |
| src/federated/serialization.py | `588e15850ee6ce6bf153bae8b8008d6c330b8b46fa7ffb714127474779365dae` |
| results/weights_serialization/fl_combined_test_results.txt | `7f69ea1c11360b4869fc6d007273b034581135341cc8b5ad4f83e4ef5fba8edc` |

## 10. DoD, quyết định mở và kết luận

| Yêu cầu W08-A1 theo kế hoạch | Trạng thái |
|---|---|
| Threat Model cho G3/G4/G5/G6, tài sản và trust boundary | DONE — thiết kế §2–3 |
| Toàn vẹn đường truyền SHA-256 on-chain chống sửa lén | DONE — đặc tả §4 và điều kiện nguồn tham chiếu |
| Chống replay round_id/client_id/nonce | DONE — đặc tả §5, idempotency, scope và gap |
| Model poisoning; Blockchain hash không tự chặn nút biên bị chiếm quyền | DONE — phân tích và giới hạn §6 |
| Handoff yêu cầu để các phần A2/A3/A4 triển khai kiểm định | DONE — §7, chưa làm thay phần thành viên khác |
| Đầu ra docs-only đúng namespace + SHA256SUMS | DONE — hai file tại reports/a1/week08/ |
| Xác thực thực thi, smart contract, replay persistence, quality gate, security tests | OPEN/PROPOSED — chờ evidence và reviewer |
| PR, ClickUp, merge/approval | Chờ Owner tạo PR và Reviewer xác nhận; không tự tuyên bố được duyệt |

Các quyết định cần nhóm/Mentor duyệt: model/profile/label/sequence và scaler theo các D/DEC đang PENDING_MENTOR; nền tảng blockchain/finality, cơ chế nhận dạng và quyền, binding/hash version, nonce policy/persistence, timeout/quorum, kiểm chứng n_k, phương pháp đánh giá/ngưỡng poisoning, chính sách quarantine/rollback. Không có quyết định nào tự động được phê duyệt bởi báo cáo này.

Kiểm tra gói bàn giao từ gốc repo bằng `sha256sum -c reports/a1/week08/SHA256SUMS.txt` (Git Bash/Linux) hoặc đối chiếu `Get-FileHash reports/a1/week08/A1_W08_Weights_Threat_Model.md -Algorithm SHA256` với SHA256SUMS (PowerShell). Chỉ stage hai tệp của W08-A1, kiểm `git diff --cached --check` và quality gates nhóm trước khi mở PR.

**Kết luận:** W08-A1 hoàn thành threat model ở mức thiết kế, phân tách rõ integrity, freshness và model robustness. Blockchain chỉ bổ sung khả năng kiểm chứng cam kết và audit nếu giả định tin cậy thỏa mãn; nó không thay thế xác thực danh tính, trạng thái chống replay hoặc kiểm định chất lượng mô hình. Đề nghị Reviewer xác nhận ranh giới bảo vệ, chuyển các yêu cầu mở cho đúng Owner và chỉ đóng nghiệm thu từng cơ chế khi có evidence thực nghiệm phù hợp.

## 11. Tài liệu tham khảo

- [R1] NIST, *Secure Hash Standard (SHS)*, FIPS 180-4, 2015. https://doi.org/10.6028/NIST.FIPS.180-4 — cơ sở SHA-256 và kiểm chứng thay đổi nội dung.
- [R2] NIST, *Digital Identity Guidelines: Authentication and Authenticator Management*, SP 800-63B-4, mục Replay Resistance. https://pages.nist.gov/800-63-4/sp800-63b.html — tham chiếu nguyên tắc freshness và nonce; không phải tuyên bố SGOD tuân thủ đầy đủ NIST 800-63.
- [R3] NIST, *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*, AI 100-2e2025, §2.3.4 Model Poisoning. https://doi.org/10.6028/NIST.AI.100-2e2025 — taxonomy và giới hạn bảo vệ mô hình FL.

Tài liệu nội bộ sử dụng đường dẫn tương đối trong E2/E3, không phát hành lại weights, source code thành viên khác hoặc dữ liệu HCRL.
