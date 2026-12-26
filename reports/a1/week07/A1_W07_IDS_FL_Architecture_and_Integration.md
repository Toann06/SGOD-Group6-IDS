# SGOD-P2-W07-A1 — Kiến trúc tổng thể IDS + Federated Learning và biên bản review tích hợp cuối GĐ2

| Thuộc tính | Nội dung |
|---|---|
| Dự án | SGOD FL-BC-IDS — Hệ thống phát hiện xâm nhập mạng CAN bằng học liên kết và kiểm chứng tính toàn vẹn bằng Blockchain |
| Đơn vị | Trường Đại học Giao thông Vận tải TP.HCM (UTH) — Nhóm 6 |
| Nhiệm vụ | SGOD-P2-W07-A1 — REQ-05; cập nhật kiến trúc IDS + FL và review tích hợp cuối GĐ2 |
| Owner | Nguyễn Quốc Việt (A1) |
| Phiên bản | v0.2 — đã qua review A2 và đồng bộ trạng thái PR trên GitHub (26/12/2026) |
| Tuần / mốc rà soát | 21–27/12/2026 / 26/12/2026 |
| Reviewer | Trương Trọng Tấn (A2 — đã duyệt kỹ thuật 26/12/2026); chờ nhóm trưởng duyệt khi merge PR |
| Trạng thái | `REVIEW_COMPLETE_WITH_OPEN_BLOCKERS` — hồ sơ kiến trúc đã qua review A2, sẵn sàng mở PR; chưa nghiệm thu FL CNN end-to-end |
| Nhánh dự kiến khi được phép | `docs/P2-W07-A1-ids-fl-architecture` |

## 1. Mục tiêu, phạm vi và kết luận điều hành

Cập nhật kiến trúc IDS + FL từ W04–W06 thành kiến trúc thực tế cuối GĐ2, thống nhất cổng dữ liệu, model contract, G3/G4, kiểm định và đánh giá. Kế thừa `docs/model_interface.md` v1.0 và `docs/fl_contract.md`, không tự sửa hai hợp đồng đã bàn giao bởi A1; các phần mở rộng sequence được mô tả và truy vết tại tài liệu W07 này.

Theo thông báo nhóm và `configs/w06/experiment_config_w06.json` ngày 24/12, **nhóm chọn 1D-CNN 23f làm mô hình Demo chính; MLP 23f là baseline đối chứng/dự phòng**. Đây là quyết định kỹ thuật trong nhóm, không phải quyết định nghiệm thu của Mentor. A2 giữ trạng thái `DEMO_RELEASE_CANDIDATE_PENDING_MENTOR`; D-02, DEC-007 và các quyết định Mentor chưa có bằng chứng xác nhận vẫn giữ nguyên trạng thái.

**Kết luận review tại snapshot 26/12:**
- **PASS_DESIGN / PRESENT_ON_MAIN:** đã có adapter 3D A2, loader/bridge sequence của PR #61, nhánh nạp CNN/LSTM trong FLServer, runner, benchmark C2. Trước khi tích hợp #61, server cũ chỉ đi theo verifier khung 2D (MLP); tại main hiện tại đã có đường nạp sequence 3D. Không đồng nhất sự có mặt của code với việc chạy thành công.
- **BLOCKER P0:** RC manifest B1 #53 còn tham chiếu hash config MLP cũ; cần tạo lại và xác nhận manifest theo config CNN trên main. B3 W07 vẫn pin MLP 23f trong config demo, C2 #65 cũng benchmark MLP; **không có bằng chứng 5-client nhiều vòng CNN thật trong bundle đã đọc**.
- **PASS_EXPORTED_EVIDENCE (phạm vi đã ghi):** đánh giá tập trung 6 cấu hình trên HCRL 100k, 3 seeds; FL MLP SCALED W06 (12 runs) và W07-B3 (2 runs × 5 vòng); C2 microbenchmark MLP trên loopback; không dùng các số liệu này thay cho FL CNN full-scale.
- **OPEN:** phân mảnh chuỗi sau partition theo từng frame; lựa chọn phương án xây dựng cửa sổ/partition và chạy lại CNN, kiểm tra scaler, guard/padding, đồng bộ manifest, hiệu năng trên máy Demo. Phạm vi C3 blockchain G5/G6 thuộc GĐ3, không được tuyên bố đã vận hành trong GĐ2.

A1 chỉ thực hiện review kiến trúc/giao diện, đối chiếu tài liệu, mã nguồn và evidence; không huấn luyện thay A2, không làm partition thay B1/B2, không thay thuật toán FedAvg, không chốt tham số ngoài phạm vi và không phê duyệt PR thay Reviewer.

## 2. Căn cứ và snapshot tái lập review

Dữ liệu review là gói export văn bản Git do thành viên nhóm cung cấp ngày 26/12/2026 (7 snapshot độc lập) kết hợp đối chiếu trực tiếp trạng thái PR trên GitHub ngày 26/12/2026 ở vòng review A2. Kết luận sự hiện diện của code dựa trên nội dung snapshot và trạng thái merge xác minh trên GitHub.

| ID | Ref / đầu mối | Commit snapshot | Phạm vi |
|---|---|---|---|
| E0 | origin/main | `82613725e236dab521677a55e36f193ac3bd6579` | Hợp đồng A1; đã chính thức MERGED #59, #60, #61, #62, #64, #65 |
| E1 | PR #60 — W07-A2 (`MERGED` 26/12) | `85126f4a50074d2455fa7689edb6a117df82f122` | Demo RC, adapter, canonical ID, calibration/stress |
| E2 | PR #61 — W06-C3 (`MERGED` 26/12) | `aaf4ba10384a59857b82894067fb30cb34245bef` | FLServer hỗ trợ sequence, bridge, runner, integration test |
| E3 | PR #53 — W07-B1 (`OPEN`) | `836eee07ec8b9d1f6c01541d2e85027475591b33` | Partition RC, node table, manifest và evidence cũ |
| E4 | PR #65 — W07-C2 (`MERGED` 26/12) | `05d87b782a51c4a774fc0a6beebedc4d1f1461a9` | Benchmark transport/FedAvg MLP |
| E5 | PR #69 — W07-A3 (`OPEN`, `MERGEABLE`) | `2b1a6dff7af26c2b82091035cc74fa892361edc8` | `feature/P2-W07-A3-phase2-final-metrics` — tổng hợp kết quả tập trung, RC, FL sơ bộ |
| E6 | PR #68 — W07-B3 (`OPEN`) | `185faf141cd05906dd5c2641d6e9417d7122f385` | `feature/P2-W07-B3-fl-stability-and-export` — 5-round stability và artifact export MLP |

> **Cập nhật trạng thái GitHub (26/12/2026):** PR `#60`, `#61`, `#65` đã chính thức `MERGED` vào `main` (`8261372`). Ngoài 7 snapshot E0–E6 đã rà soát chi tiết trong báo cáo này, trên GitHub cũng đã mở **PR #71** (`feature/P2-W7-B2-reproducibility-validation`, `OPEN`) phục vụ đối chiếu tiếp các hạng mục `P0-1`/`P0-2`, cùng cụm W08 (`#67`, `#70`, `#72`) thuộc GĐ3.

### 2.1. Các nguồn kỹ thuật trọng tâm

| ID | Tệp theo đường dẫn từ gốc repository |
|---|---|
| E0 | `docs/model_interface.md`, `docs/fl_contract.md`, `reports/a1/week06/A1_W06_Experiment_Design_Review.md`, `configs/w06/experiment_config_w06.json`, `configs/w04_a3/experiment_config.json` |
| E0 | `models/w06_a2/sequence_features.py`, `models/w06_a2/sequence_models.py`, `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json`, `docs/W6-C1.md`, `src/w05_b3/b1_stream.py`, `results/w06_a3/model_comparison_summary.csv`, `results/w06_prelim_scaled/` |
| E1/E0 | `reports/a2/week07/Bao_cao_SGOD_P2_W07_A2.md`, `src/w07_a2/demo_release_adapter.py`, `results/w07_a2/w07_a2_demo_release_manifest.json`, `w07_a2_calibration_sweep.csv`, `w07_a2_input_perturbation_stress.csv` (cùng thư mục results) |
| E2/E0 | `src/fl/server.py`, `src/fl/validation.py`, `src/fl/aggregation.py`, `src/integration/fl_e2e_bridge.py`, `src/fl/transport.py`, `src/federated/serialization.py`, `scripts/w06_run_fl_rounds.py`, `tests/integration/test_w06_cnn_runner.py`, `docs/c3/week06/C3_W06_REPRODUCIBILITY.md` |
| E3 | `docs/w07_b1/README_W07_B1.md`, `results/w07_b1/partition_manifest.json`, `demo_node_table.csv`, `verify_log.txt` (cùng thư mục results), `scripts/w07_b1_build_manifest.py`, `scripts/w07_b1_verify.py` |
| E4/E0 | `docs/W07-C2-FL-BENCHMARK.md`, `scripts/w07_c2_fl_benchmark.py`, `outputs/w07_c2_benchmark/benchmark_summary.json`, `benchmark_samples.csv` |
| E5 | `reports/a3/week07/A3_W07_Phase2_Final_Metrics_Report.md`, `results/w07_a3/w07_a3_centralized_metrics_summary.csv`, `w07_a3_fl_scaled_convergence_summary.csv`, `w07_a3_phase2_final_summary.json` |
| E6 | `docs/w07_b3/w07_b3_stability_and_export.md`, `configs/w07_b3/w07_b3_demo_config.json`, `outputs/w07_b3/summary/`, `outputs/w07_b3/test_results.txt`, `tests/w07_b3/test_w07_b3_stability.py` |

**Quy ước:** PASS_DESIGN = đã đọc thấy thiết kế/cơ chế trong mã; PASS_EXPORTED_EVIDENCE = đối chiếu nhất quán dữ liệu xuất; PASS_SYNTHETIC = kiểm tra cụ thể trên dữ liệu giả lập, không phải dữ liệu REAL; REPORTED = kết quả tác giả khác báo cáo; OPEN/BLOCKED = còn thiếu bằng chứng/kết nối; PROPOSED = chưa chốt.

## 3. Kiến trúc tổng thể IDS + FL cập nhật cuối GĐ2

### 3.1. Sơ đồ luồng dữ liệu và các ranh giới

Sơ đồ biểu diễn topology logic; client là node mô phỏng, không khẳng định đã triển khai trên 5 ECU/xe vật lý hoặc truyền qua mạng LAN thật.

```mermaid
flowchart TD
    RAW["HCRL CAN traces"] --> C1["C1: Parse, CAN validation, schema 1.0.0"]
    C1 --> SPLIT["Split purged temporal + manifest — B1/C1"]
    SPLIT --> TR["Train only"]
    SPLIT --> VAL["Global Validation"]
    SPLIT --> TE["Global Test — khóa đến cuối"]
    TR --> PAR["B1/B2: partition, export 18f + metadata"]
    PAR --> CLIENT["K=5 FL client logic (B3)"]
    CLIENT --> PRE["B2/A2: causal 23f + frozen scaler + lazy L16"]
    PRE --> FIT["1D-CNN 23f local fit; n_k thật"]
    CK["A2: frozen .pt + .meta.json"] --> SERVER["C2: FLServer / global weights"]
    SERVER -->|"G3: state_dict + round/model signature"| FIT
    FIT -->|"G4: state_dict + n_k + hash via C3"| CHECK["C2 validator: reject invalid updates"]
    CHECK --> AGG["FedAvg accepted updates only"]
    AGG --> SERVER
    SERVER --> EVAL["A3: global validation metrics / best round"]
    VAL --> EVAL
    EVAL -->|"best model fixed"| FINAL["One final test / final report"]
    TE --> FINAL
    PRE --> DEMO["A2 inference: logits, temperature, probabilities"]
    DEMO --> A4["A4: FP/FN, robustness, reliability"]
    CHECK -. "GĐ3: integrity hook only" .-> BC["G5/G6: Blockchain metadata + hash"]
```

- **CFG-0 Centralized:** A2 train/val chọn checkpoint trên lát cắt 100k, A3 đánh giá Test; MLP23 là baseline, CNN23 là ứng viên Demo.
- **CFG-A FL thuần (GĐ2):** khởi tạo global model từ checkpoint đã khóa, train trên các client partition Train, G3/G4 off-chain, FedAvg, chấm global Val mỗi round, Test chỉ sau chọn best round.
- **CFG-B FL + Blockchain (GĐ3):** kiến trúc chừa trust boundary G5/G6. Chỉ hash/metadata cần thiết trên chuỗi, không đưa CAN thô, X/y hoặc full weights lên blockchain. GĐ2 chưa đưa ra bằng chứng transaction/verify-hook blockchain; hash chỉ kiểm tra toàn vẹn, không thay xác thực nguồn, replay protection hoặc defense chống model poisoning. Không gọi local G3/G4 serialization là blockchain.
- Raw data boundary: dữ liệu Train/sequence, nhãn và metadata dòng nằm phía client; trong mô phỏng global Val/Test được giữ riêng cho evaluator. C2 trao đổi trọng số và metadata, không lấy train frames của client.
- Topology hiện hành là runner/bridge mô phỏng quá trình nhiều client, C3 round-trip serialization và C2 server trong môi trường local. Flower adapter, mạng thật, Docker nhiều node và runtime testnet là những phạm vi khác; không tự suy diễn từ TCP loopback hoặc Docker một container.

### 3.2. Phân công module và giao diện bàn giao

| Thành phần | Đầu vào → đầu ra | Hiện trạng và trách nhiệm |
|---|---|---|
| C1 — ingest, validation | CAN timestamp, ID, DLC, bytes → frame 18f + y + metadata/keys | Giữ schema 1.0.0, validate miền/mask/nhãn. W06-C1 profile 3 readers và kiểm tra I/O, không chứng minh CNN training 5 nodes. |
| B1 — split/partition | Global Train → client IDs, indices, exports và manifest | Purged temporal, K=5, kịch bản IID/Non-IID; manifest RC cần rebuild theo config mới. |
| B2 — data contract | X/y/metadata/keys → batch/raw stream 18f | Bảo toàn canonical identity, thứ tự và membership; review phương án khắc phục fragmentation; tránh ghi nhầm raw feature thành model feature. |
| A2 — model & adapter | 23f causal sequence / 23f frame → 5 logits | `CANConv1DNet`, `DemoSequenceModelAdapter`, checkpoint + meta, frozen scaler/calibration. |
| B3 — bridge/local fit | G3 + client stream → G4, n_k, local metrics | `src/integration/fl_e2e_bridge.py`, runner W06, exporter W07. 5 vòng W07 hiện là MLP. |
| C2 — server, aggregation | G4 → accepted/rejected, global weights, round status | `src/fl/server.py`, validator, weighted FedAvg và audit log; #65 microbenchmark MLP. |
| C3 — serialization | state_dict CPU float32 → bytes có định dạng, checksum → state_dict | G3/G4 qua `sgod-torch-bin-v1`; reorder key theo model meta; G5/G6 thuộc GĐ3. |
| A3 — evaluation | model + Val/Test đúng protocol → metrics, bảng, biểu đồ | Tách 100k centralized với FL scaled/full; ghi provenance và trạng thái đang chờ. |
| A4 — robustness | prediction/label, input guard → FP/FN, reliability, edge evidence | Guard 3D và giới hạn Demo; cùng A2/C1 xử lý các điểm raw padding/dtype. |
| C4 — release/runtime | code + config + artifact manifest → môi trường Demo tái lập | Chốt môi trường, quality gates, Docker/máy Demo; không tuyên bố đạt khi chưa có log. |
| A1 — kiến trúc/review | Hợp đồng + evidence liên nhóm → kiến trúc, biên bản và action | Đối chiếu tại snapshot, không tự phê duyệt Mentor/merge. |

## 4. Model Interface v1.0 — phần đối chiếu và mở rộng sequence

### 4.1. Profile, shape và contract pinning

| Trường | Demo chính — CNN23 | Baseline đối chứng — MLP23 | CNN22 / LSTM |
|---|---|---|---|
| model_id / version | `cnn1d_seq` / 2.0.0 | `mlp_baseline` / 1.0.0 | CNN22 cùng model_id/version nhưng khác profile/signature; LSTM có `lstm_seq` |
| input_mode | sequence_3d | frame_2d | sequence_3d |
| feature_profile | b2_baseline_a_23 | b2_baseline_a_23 | b2_baseline_b_22 hoặc 23 theo sidecar |
| Input X | float32 (B,16,23), B >= 1 | float32 (B,23) | Không trộn F/L hoặc architecture |
| Target y / Output | int64 (B,), logits float32 (B,5) | Tương tự | Tương tự khi multiclass |
| Scaler | train_only_log1p_clip_standard_scaler | train_only_standard_scaler | Dùng đúng scaler_stats của chính checkpoint |
| Checkpoint | checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt | checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt | Chỉ phục vụ ablation/đối chứng, không đưa chung round |
| Vai trò | GROUP_CONFIRMED demo candidate; PENDING_MENTOR | baseline/fallback | nghiên cứu, không tự chốt |

Thứ tự cột chính xác: 18f = `can_id_int`, `dlc`, `data_0..7`, `payload_mask_0..7`; nối tiếp 5 temporal = `inter_arrival_time`, `global_iat`, `can_id_freq_1s`, `rolling_mean_iat`, `rolling_std_iat`. 22f bỏ riêng `can_id_int` (đặc trưng timing vẫn còn phụ thuộc ID gián tiếp). Không thay đổi feature order dựa vào kích thước mảng. Nhãn thực dùng trong RC: normal=0, dos=1, fuzzy=2, gear=3, rpm=4; 5 lớp cho mọi client kể cả client thiếu lớp. Metadata source_file/source_line/timestamp/label, split, segment chỉ phục vụ identity/tiền xử lý, không trực tiếp đưa vào X. Giữ schema_version và model_interface_version = 1.0.0 theo sidecar.

CNN23: GroupNorm, hidden_dim 64, 2 convolution blocks kernel 3, gelu, dropout 0.2, average pooling + last-frame fusion; transpose (B,L,F) → (B,F,L) bên trong model. Đầu ra 5 logits. Cửa sổ quá khứ kết thúc tại t, không nhìn khung sau t. Không gọi convolution trong từng cửa sổ là causal convolution từng bước (causal đúng ở mức cửa sổ không chứa tương lai).

### 4.2. Checkpoint được đối chiếu

Metadata CNN23, seed train 43 (chọn trên Val; không nhầm với seed phân vùng/training FL 42):

| Trường | Giá trị (metadata/RC, không phải hash file .pt tính lại) |
|---|---|
| checkpoint_frozen / training_origin | true / REAL |
| model_signature | `d65c897f2fb9143576725796e75c96dfd784cfab255b983dbd3da0d17dd1e6ee` |
| checkpoint_sha256 | `40a7e17a14b8d0f51c7b4a2dc0e875486db2e9aed0ac2741ede2d8696b624b8d` |
| state_dict_sha256 | `dc8c2f225d04323aeca369a169463f151b7d489a97250fdb45eca7defeff82a5` |
| C3 wire_payload_sha256 (trọng số RC) | `91ba073ce8c3486b7cb168a3eb7d6907569c8be8bbd10654018e8bff470c9cdc` |
| split_manifest_sha256 (lát cắt 100k A2) | `68e21aa393f3ecd007fade35b91a533341445b8d5d08bcb999874aa63f634619` |
| Tensor / params / raw bytes | 14 tensors / 25.797 params / 103.188 bytes float32 |
| Calibration | T=0.40, giữ nguyên checkpoint W06 |

A1 đã đối chiếu 3 sidecar CNN23/CNN22/MLP23 với RC manifest (ID, version, mode, L, profile, hash công bố, frozen, origin, số cột, scaler mean/std và số tham số); tính lại model_signature CNN23/CNN22 từ canonical JSON metadata và param shapes, trùng cả 2. Không được gọi là đã nạp/verify trọng số thật vì file .pt bị loại khỏi gói export. Hash file checkpoint, hash canonical state_dict (theo model registration order), hash binary C3 payload là ba phạm vi khác nhau.

`verify_checkpoint(..., require_frozen=True, verify_sha256=True)` của W05/W06 dùng `weights_only=True` và kiểm metadata/shape/scaler/signature/hash. Khi đổi kiến trúc/profile phải chọn verifier đúng nhánh, đúng signature. Signature hiện không băm toàn bộ giá trị scaler_stats; cần pin sidecar/manifest + scaler version/stat hash ngoài signature. Không aggregate các client khác scaler dù state shape tương thích.

### 4.3. Preprocessing và sequence

- Global split trước; partition chỉ Train. `src/w05_b3/b1_stream.py` đọc metadata và kiểm timestamp finite, source_line integer không âm, mapped_label; không thay source_line do shuffle. B1 manifest ghi `line_offset_c1_minus_b1=1`: phải dùng quy tắc chuyển đổi về cùng identity 0-based trong contract, tránh đếm offset hai lần. Không sửa trực tiếp raw/metadata đã hash.
- `prepare_client_sequence_tensors()` yêu cầu source_lines, sử dụng `build_causal_23_and_22_with_segments()` với reset tại đổi source_file, timestamp gap > 1.0 s, source_line chênh > 1 hoặc lặp/đảo. Từng split/client dùng state riêng. W06 builder hỗ trợ source_line; đây là phần bổ sung từ mục OPEN của W05-A1.
- Temporal log1p + clip (IAT tối đa 1 s, freq tối đa 5000), sau đó transform với mean/std fit trên Train của checkpoint. Không tự fit mỗi client, Val/Test, không dùng fixed_protocol_scaling thay W06 scaler hoặc scaler MLP thay CNN. B1/B2 giữ raw 18f, không pre-scale trước bridge nếu checkpoint yêu cầu raw.
- `CausalSequenceDataset`: từ 2D đã scale tạo từng (L=16,F=23) theo nhu cầu, padding trái bằng 0.0 ở không gian đã chuẩn hóa, y là nhãn frame cuối. Không materialize toàn bộ N×16×23; chỉ riêng tensor float32 cho 9.777.415 Train frame sẽ khoảng 14,39 GB (chưa gồm metadata/optimizer/copies; ước lượng từ N×16×23×4).
- **Inference path:** raw guard → build causal features → log1p/clip → frozen scaler → lazy window → model. Với window đã scale phải gọi đường `already_scaled=True` của adapter, không scale lại hoặc áp raw guard lên giá trị đã scale. Không pad 0 ở raw rồi scale cả padding (không tương đương padding 0 trong không gian scaled).
- Kết quả review guard: A2 guard raw 3D đã kiểm NaN/Inf, shape/rỗng, CAN ID 11-bit, DLC, byte và mask. Tuy nhiên probe tách hàm xác nhận raw guard hiện chấp nhận float64 và byte khác 0 ngoài DLC nếu mask vẫn đúng; `predict_logits` còn cast float32, tuỳ chọn bỏ guard. Yêu cầu A2/A4/C1 đồng bộ điều kiện dtype, padding data_i=0 khi i>=DLC, chiều/order, trusted scaled path tại entry. OPEN, không thay code ngoài phạm vi A1. Chỉ gọi giới hạn đã kiểm, không kết luận đã có lỗi trên dữ liệu HCRL thật.

## 5. Luồng FL, G3/G4 và kiểm định liên nhóm

### 5.1. Vòng đời round

1. C2 FLServer nạp checkpoint frozen qua verifier tương ứng, khóa model_id/version/signature và state_dict key/shape. B3 client lấy G3 (`task_id`, round_id, model_id/version/signature, global_state_dict, global_model_hash, local_epochs/batch_size/lr).
2. Serial hóa G3 qua C3, giải mã và reorder theo expected_keys trước load. Client B3 dùng raw 18f + metadata, tạo causal sequence theo profile/scaler pin; MLP có nhánh frame riêng, không reshape MLP thành CNN.
3. Local fit từ cùng global weights: `run_local_sequence_fit()` / `run_local_mlp_fit()`, weighted CE cục bộ, optimizer Adam. `n_k` = số index cửa sổ/frame hợp lệ duy nhất thực sự train trong round; không tính lặp epochs, không gán số group/batch, không dùng partition_size nếu bị giới hạn batches. Class weights áp vào loss, không thay n_k.
4. G4 gồm task_id, round_id, client_id, update_id, model_id/version/signature, updated_state_dict, num_samples, weights_sha256 canonical, nonce, local_metrics. C3 transport round-trip; `transport_and_submit_g4()` khôi phục thứ tự state_dict trước C2 submit.
5. Validator kiểm model/task/round/signature, client/update/nonce không rỗng, num_samples nguyên dương, duplicate client trong round; key order, shape, CPU float32 contiguous finite, canonical weights_sha256. Không aggregate update bị reject; log lý do. Validator hiện chưa cung cấp xác thực mật mã danh tính client hoặc replay chống đối thủ xuyên round/phiên, không coi nonce nonempty là bằng chứng replay protection GĐ3.
6. FedAvg trên tập accepted A_r: W_(r+1) = sum_{k in A_r} [n_k / sum_{j in A_r} n_j] W_(r+1,k). Code accumulate float64 rồi cast float32. Dưới min_fit_clients hoặc aggregation failure: giữ global cũ, ghi round_failed, đếm lỗi liên tiếp; dừng ở ngưỡng cấu hình. Main bổ sung audit JSONL tùy chọn qua round_log_path; log lỗi ghi riêng, cần kiểm writer trong môi trường Demo.
7. A3/B3 chấm global Val mỗi vòng, best macro-F1, hòa chọn val_loss thấp. Save best_round + best weights/hash, early stopping patience 5. Test chỉ sử dụng sau chọn best, khi có `--final-test` trên full protocol; không dùng test chỉnh model, scaler, T hay chọn round.

### 5.2. So với hợp đồng W04/W05 và tích hợp PR #61

| Mốc | Kiểm tra từ code xuất | Kết luận |
|---|---|---|
| Snapshot #53 và #60 (trước hỗ trợ CNN server) | `src/fl/server.py` chưa có nhánh verify_sequence_checkpoint | FLServer cũ nạp MLP 2D; riêng adapter 3D A2 không đủ để chạy FL CNN qua server. |
| PR #61 | Server đọc model_id trong sidecar; cnn1d_seq/lstm_seq → verifier W06. Bridge có prepare_client_sequence_tensors, run_local_sequence_fit; runner dispatch theo sequence model. | PASS_DESIGN; #61 là dependency bắt buộc để #60 chạy FL 3D. |
| Main 26/12 | Server/bridge giữ nhánh 3D và thêm round_log_path, xử lý aggregation exception, audit duration. Ba file runner/config/test CNN byte-identical #61; code server/bridge không byte-identical do phần log tích hợp bổ sung. | PRESENT_ON_MAIN theo snapshot, không còn blocker thiếu code loader 3D. Không tuyên bố test runtime đã pass. |
| Test có trong #61/main | `tests/integration/test_w06_cnn_runner.py` tạo 2 client synthetic (16/20 mẫu), 1 round, max_train_batches=1, eval_max_rows=6; kiểm model_id, mode, final_test round, smoke flag. | Test code có thật; chỉ chứng minh một round smoke nếu chạy PASS. C3 tài liệu nêu 65 expected passes; A1 chưa rerun do thiếu runtime/checkpoint. |
| Adapter A2 #60 | Adapter và RC manifest byte-identical main; hỗ trợ inference 2D/3D, load/export weights; A2 báo roundtrip C3/FedAvg 3/3 mô hình. | PASS_EXPORTED_EVIDENCE cho metadata; REPORTED cho chạy thật của A2, không coi là 5-client FL E2E. |
| Giao diện thực tế | Runner gọi verify_sequence_checkpoint/sequence functions trong bridge, không phải gọi trực tiếp DemoSequenceModelAdapter cho toàn vòng train. | Hai đường chia sẻ checkpoint/model/preprocess; phải kiểm equivalence forward/feature/scaler, không mô tả adapter A2 là server. |

Đối chiếu trực tiếp trạng thái GitHub ngày 26/12/2026 xác nhận **PR #60 (W07-A2), PR #61 (W06-C3) và PR #65 (W07-C2) đã chính thức `MERGED` vào `main` (`8261372`)**; PR `#68` (W07-B3) và PR `#69` (W07-A3) đang `OPEN`; PR `#53` (W07-B1) đang `OPEN` và vẫn là blocker P0 cần đồng bộ config CNN. Không yêu cầu merge lại `#61`; yêu cầu xác nhận pin commit và chạy smoke trên `main` mới nhất.

## 6. Dataset, partition RC và blocker manifest

### 6.1. Hai quy mô thực nghiệm không được trộn

| Phạm vi | Train | Validation | Test | Cách dùng |
|---|---:|---:|---:|---|
| A2/A3 tập trung HCRL 100k (sau purge/exclude) | 70.923 | 12.011 | 15.002 | 3 seeds, so sánh model tập trung; RC seed 43 CNN23 |
| B1 full FL dataset | 9.777.415 | 1.912.480 | 2.027.224 | Partition chỉ Train; cùng global Val/Test; test khóa |
| B3/W06 scaled | khoảng 2% Train theo block | 191.377 dòng theo tài liệu W06 (khoảng 10%) | không dùng | SCALED PRELIM, fine-tune MLP, không phải full CNN |

Protocol theo config W06 kế thừa W04 locked: HCRL Car Hacking, purged temporal 70/15/15, purge_gap_frac 0.01, shared_tail exclude, K=5 và IID+Dirichlet alpha=0.5, partition seed=42. Tỉ lệ là chính sách split trước purge/exclude; count thực không buộc cộng lại đúng 70/15/15. Đây là baseline kỹ thuật nhóm, formal Mentor status giữ theo hồ sơ gốc. Non-IID nsiid vs thuần, quy mô Demo, scaler policy phối hợp và chính sách sequence partition còn OPEN; không tự quyết định.

B1 node table (n_k FULL, không dùng trực tiếp làm trọng số cho run scaled):

| Node | IID n_k | NSIID alpha=.5 n_k | NSIID weight | Dirichlet thuần alpha=.5 n_k | Pure weight |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.955.484 | 2.325.412 | 0,237835 | 815.593 | 0,083416 |
| 2 | 1.955.482 | 1.964.598 | 0,200932 | 2.593.673 | 0,265272 |
| 3 | 1.955.481 | 1.782.338 | 0,182291 | 750.815 | 0,076791 |
| 4 | 1.955.484 | 1.852.856 | 0,189504 | 1.065.463 | 0,108972 |
| 5 | 1.955.484 | 1.852.211 | 0,189438 | 4.551.871 | 0,465550 |
| Tổng | 9.777.415 | 9.777.415 | ~1 | 9.777.415 | ~1 |

A1 đối chiếu 3 scenario: mỗi scenario 5 client, sum n_k = 9.777.415, tổng class_count khớp n_k mỗi node, weight_fraction = n_k / tổng (sai số làm tròn <= 1e-6). IID mỗi node ~0,2. NSIID node 4 rpm=0, fuzzy=153; pure node 5 chiếm ~46,6% trọng số, dữ liệu lệch. Không giảm số classes của model cục bộ; khai báo scenario_client_id phân biệt hai kịch bản label có client_id giống nhau. Kiểm tra này chỉ trên manifest thống kê; chưa đọc lại client_*.npy/real X/y/metadata để xác nhận overlap, provenance hoặc hashes gốc.

### 6.2. P0 — B1 manifest chưa khớp config CNN (#53 ↔ #61)

| Trường | PR #53 B1 | Main / #61 |
|---|---|---|
| Model default | MLPBaseline LayerNorm [128,64], MLP23 checkpoint W05 | CANConv1DNet CNN23, sequence_3d L=16, checkpoint W06 |
| Manifest status | w07-1.0.0-rc1, RELEASE_CANDIDATE_PENDING_A3; source_commit=null | Chưa có manifest RC CNN đã xác nhận trong E0 |
| Config SHA-256 (chuẩn LF, đối chiếu export) | `9cceea06a005dd4e59e85d138ffd0a57b6af9774092ed3ce3b86f5d2d5385c7a` | `62923ee07cd0970c4f879b0b4bbd2a4e6908a171a4f7a5d7ae14e6be825a497b` |
| Điểm mở scaler | fixed_protocol_scaling (A3) vs train_only_standard_scaler (A2 W05) | CNN23 yêu cầu train_only_log1p_clip_standard_scaler + frozen stats |

File config trong bundle review có CRLF; A1 tính raw hash và hash sau chuẩn LF để so với manifest (không sửa nguồn). Hash raw #53 = `e81a6e04f69389c161fc5c32436c4fe25887fa3e0e5e5e4c49b7869e79f61e5a`, main = `fc4e2601078a8896134e765193bb2bf0c34b83f48ce7647210a4f0bbccbc6172`. Sau normalize LF, #53 khớp hash RC cũ, main vẫn khác. Vì vậy mismatch là thay đổi nội dung config thật, không chỉ khác line ending.

**Yêu cầu chặn nghiệm thu:** B1/B2 phối hợp A2/A3/C3 chốt scenario và pipeline sequence, xác minh input exports/scaler; cập nhật manifest theo đúng commit/config CNN, ghi source_commit, raw SHA-256 đúng bytes theo quy ước repo, checkpoint/profile/L, data scale, split/export hashes, run lineage. Không sửa tay duy nhất trường hash để che mismatch. Dựng lại manifest bằng script B1, verify trên artifact thật, kết quả phải được Reviewer B2 xác nhận trước status FROZEN.

### 6.3. P0 — fragmentation của CNN sau partition

Bản GĐ2 partition theo frame có thể làm đứt source_line, khiến reset state liên tục. A3 E5 dẫn chẩn đoán W06-B2 PR #50: khoảng 80,06% cửa sổ IID L=16 chỉ còn 1 frame thực, 0% đủ 16 frame; Macro-F1 tụt mạnh. Nhóm nhắn thêm mức giảm 99,18% → 58,24% ở chẩn đoán đó; chưa có PR #50 artifact/raw log trực tiếp trong bundle, nên mức giảm trên là REPORTED, không dùng làm kết quả chính thức.

Giải pháp cần review với B2/A2/B1 (PROPOSED, không sửa thuật toán):
- Giữ ranh giới Train/Val/Test trước mọi cửa sổ; nếu dùng Option 4 xây cửa sổ trước phân phối theo quyết định nhóm, chỉ lấy lịch sử thuộc cùng Train split/trace/segment, cutoff tại t, ghi rõ nếu các window Train của các client chia sẻ lịch sử frame thì không còn giả định riêng tư frame-disjoint; không chia sẻ X/y qua server, kiểm tra data ownership và ghi provenance.
- Hoặc block-level partition theo thời gian/file, phân cho từng client đoạn liên tục, kiểm overlap/coverage, class distribution và thống kê chiều dài cửa sổ hiệu dụng. Giữ seed/manifest mới nếu thay partition. Tuyệt đối không bỏ reset chỉ để đạt chỉ số đẹp.
- Với cả hai phương án: báo histogram effective L (1..16), tỷ lệ full-length, reset counts, số mẫu endpoint và n_k thật, canonical membership, purge/no leakage. Chạy lại CNN pilot đã có cấu hình và tiêu chí chấp nhận, xác minh không dùng frame Val/Test/held-out trong context Train. Không suy diễn Option 4 đã được phê duyệt từ A3.

## 7. Kết quả định lượng và giới hạn Demo (phân tầng evidence)

### 7.1. Tầng 1 — Centralized Test 15.002 mẫu, seeds 42/43/44, mean ± sample std (ddof=1)

Nguồn E0 `results/w06_a3/model_comparison_summary.csv` và E5. A1 tính lại 6×10 cặp mean/std từ ba seed và so với bảng A3; bảng rút gọn dưới đây dùng tỉ lệ %, std cùng đơn vị.

| Model | Accuracy (%) | Macro-Precision (%) | Macro-Recall (%) | Macro-F1 (%) | Benign FPR (%) |
|---|---:|---:|---:|---:|---:|
| MLP 23f | 98,73 ± 0,19 | 90,85 | 99,69 | 94,51 ± 0,83 | 1,54 |
| MLP 22f | 98,77 ± 0,10 | 92,22 | 98,27 | 94,50 ± 0,77 | 1,15 |
| **1D-CNN 23f** | **99,47 ± 0,03** | **96,57** | 99,35 | **97,84 ± 0,12** | 0,43 |
| 1D-CNN 22f | 99,21 ± 0,11 | 96,40 | 98,52 | 97,34 ± 0,17 | 0,47 |
| LSTM 23f | 99,30 ± 0,24 | 96,30 | 98,74 | 97,32 ± 1,40 | 0,42 |
| LSTM 22f | 99,31 ± 0,12 | 96,33 | 98,71 | 97,39 ± 0,25 | 0,43 |

CNN23 Macro-F1 hơn MLP23 khoảng 3,34 điểm phần trăm, benign FPR giảm khoảng 71,8% tương đối. Không quy riêng kết quả cho architecture CNN: sequence L16, preprocessing log1p_clip, weighted CE và label smoothing khác MLP. CNN23 còn FNR Gear ~1,50%, RPM ~1,21%, DoS ~0,11%. CNN22 DoS FNR ~1,38%; loại ID trực tiếp không loại hoàn toàn phụ thuộc ID. Dữ liệu HCRL một xe, partition mô phỏng, không chứng minh generalization nhiều xe hoặc thời gian thực production.

### 7.2. Tầng 2 — Demo RC và robustness

| Mô hình | Params | C3 weights payload | CPU batch=256 (RC JSON mean) |
|---|---:|---:|---:|
| CNN23 | 25.797 | 104.340 B (101,89 KiB) | 2,199 ms |
| CNN22 | 25.605 | 103.572 B (101,14 KiB) | 2,3304 ms |
| MLP23 | 12.037 | 49.003 B (47,85 KiB) | 0,2923 ms |

A2 báo 3/3 roundtrip C3 và C2 FedAvg bảo toàn hash trong phép kiểm adapter. Số latency lấy từ RC JSON, khớp A3; bảng narrative A2 có số khác (CNN23 2,2038 ms, CNN22 1,9229 ms, MLP 0,2910 ms) — A2 đã xác nhận dùng số RC JSON (`2,199 ms`) làm chuẩn thống nhất khi lên slide Demo. Không lấy 0,0086 ms/khung (batch throughput) làm end-to-end latency từng CAN frame; chưa gồm tiền xử lý, buffering, I/O, FL train, transport/validation. RC payload là **model weight bytes** không phải toàn G3/G4 wire frame.

Sau calibration CNN23 T=0,40, Test Macro-F1 0,979384 ở checkpoint seed 43; ECE-10 từ 0,150188 (T=1) xuống 0,001879; Brier 0,041257 → 0,008870, số lỗi tự tin cao (conf>=0,9) tăng 31 → 55. T tối ưu NLL trên Val=0,35 (lưới 0,15..2,00, 186 điểm), Test ECE 0,003563, 56 lỗi. Giữ T=0,40 theo RC định trước; không tune bằng Test và không coi ECE thấp là giảm toàn bộ lỗi. Khi global model thay đổi qua FL, T checkpoint ban đầu không tự chứng minh calibration của global mới; cần đánh giá/tune bằng Val riêng, đóng băng trước final Test.

Stress A2 (HCRL Test, seed 42, nhiễu 5% = 750 frames):
- Payload jitter ±1/±5: 0% flip rate trong kịch bản đã đo, không tuyên bố kháng mọi nhiễu.
- IAT ×10: CNN23 flip rate 0,1466%, Macro-F1 0,979490.
- CAN-ID spoof 11-bit ngẫu nhiên: CNN23 Macro-F1 từ 0,979384 xuống 0,892812 và FPR 0,017737. Đây là giới hạn nhạy cảm đáng nêu; không dùng 0% payload flips để tuyên bố robust tổng quát.
- A4 tiếp tục FP/FN, OOD và guard; không chứng minh defense chống poisoning của FL.

### 7.3. Tầng 3 — FL SCALED W06, MLP23 (12 runs)

Nguồn E0 `results/w06_prelim_scaled/fl_runs_scaled.csv`, `fl_comparison_scaled.csv`, từng run_config, E5 summary. 4 kịch bản × 3 seeds, 2% Train/10% Val, một partition seed 42, seed huấn luyện 42/43/44, Test chưa dùng. Mean ± population std (ddof=0) trên Val tại best round:

| Scenario | Mean rounds (best round) | Macro-F1 R0 | Macro-F1 Best | FPR Best | Lỗi / reject TB |
|---|---:|---:|---:|---:|---:|
| IID | 30,3 (25,3) | 0,9538 | 0,9869 ± 0,0014 | 0,0053 | 0 / 0 |
| NSIID alpha 0,1 | 27,3 (22,3) | 0,9538 | 0,9875 ± 0,0008 | 0,0047 | 0 / 0 |
| NSIID alpha 0,5 | 22,0 (17,0) | 0,9538 | 0,9817 ± 0,0015 | 0,0072 | 0 / 0 |
| Dirichlet thuần alpha 0,5 | 30,3 (25,3) | 0,9538 | 0,9838 ± 0,0017 | 0,0063 | 0 / 0 |

A1 đối chiếu 12 run configs MLP23, scaled_subsample=true, final_test=false; mean/std best F1 tính từ CSV per-run đã làm tròn khớp summary trong dung sai 0,00011. Không suy ra FL tốt hơn centralized vì khác tập đánh giá, mô hình và cách chọn (Val best); đây là fine-tune từ checkpoint tập trung chứ không train từ đầu. Một partition seed, chưa kết luận ý nghĩa thống kê hay quan hệ đơn điệu giữa alpha và F1.

### 7.4. Tầng 4 — W07-B3 5-round stability & artifact export

Nguồn E6 `configs/w07_b3/w07_b3_demo_config.json` (explicit checkpoint MLP23), `stability_report.json` + `checkpoint_manifest.json` + `fl_runs_scaled.csv` + `client_round_all_scaled.csv` (scaled MLP, seed 42, 5 client, 5 rounds mỗi scenario).

| Scenario | Rounds hoàn thành | Best round | Best Val Macro-F1 | Best Val FPR | Min accepted | Failed / rejected |
|---|---:|---:|---:|---:|---:|---:|
| IID | 5 | 5 | 0,976717 | 0,009219 | 5 | 0 / 0 |
| NSIID alpha=0,5 | 5 | 5 | 0,974721 | 0,010037 | 5 | 0 / 0 |

Stability report ghi all_stable=true (ngưỡng B3 F1>=0,95/FPR<=0,02, 5 accepted/round, 0 fail, checkpoint tồn tại/hash). A1 độc lập đối chiếu 10 nhóm (scenario, round), 50 client updates trong CSV, mỗi nhóm đúng 5 client accepted, n_k dương <= partition_size, weight_fraction đúng theo n_k (dung sai 1e-6), payload mỗi update = 49.003 B đúng MLP. Hai checkpoint hashes trong manifest khớp stability JSON; không có file .pt để tính lại. Không có final Test hoặc CNN run trong snapshot E6. W07-B3 cần chuyển demo config sang CNN23 sau khi B1/scaler/sequence đã chốt, verify và xuất evidence mới; giữ nguyên bảng legacy MLP có nhãn baseline.

### 7.5. Tầng 5 — C2 PR #65 benchmark MLP

Nguồn E4/E0, Python 3.13.18, CPU, 3 warm-up, 20 iterations, TCP loopback, synthetic client weight updates từ checkpoint MLP23 thật. Không phải chạy local train hoặc multi-node network.

| Metric | Mean (ms) | P95 (ms) |
|---|---:|---:|
| G3 encode | 0,3790 | 0,5595 |
| G3 decode | 0,3249 | 0,4553 |
| G4 encode | 0,2248 | 0,2976 |
| G4 decode | 0,2744 | 0,3813 |
| TCP round-trip | 1,5512 | 2,2153 |
| FedAvg 2 clients | 0,5175 | 0,6851 |
| FedAvg 5 clients | 0,9887 | 1,1769 |
| FedAvg 10 clients | 1,7785 | 1,8301 |

G3 wire frame 65.755 B; G4 65.876 B; tổng 131.631 B. Effective loopback throughput 678,858 Mbps (tổng bytes / mean RTT; không phải băng thông LAN). A1 tính lại mean/P95 từ 80 CSV rows cho 4 nhóm TCP/FedAvg (20 mỗi nhóm); số encode/decode theo JSON của C2, không có samples riêng để tính lại. C2 báo regression 45 passed; chưa rerun độc lập. **Action C2:** benchmark lại cùng RC CNN23 frozen, ghi model_id/version/signature, L/profile, payload vs full wire, thời gian encode/decode/validation/aggregation, RTT và máy Demo. Không suy rộng latency MLP sang CNN.

### 7.6. CNN FL full-scale — kết quả chưa có

E5 ghi `PENDING_W06_B2_FULL_SCALE`: 9 lượt chính thức (3 scenario × 3 seeds), sau thống nhất Option 4; lượt IID seed42 chẩn đoán được tách riêng. Không có file log full-scale CNN thực đủ provenance trong 7 snapshot. A1 không nội suy hoặc điền số giả, không chuyển trạng thái READY_FOR_DEMO end-to-end. Chỉ được trình diễn tập trung CNN23 và FL MLP baseline hiện có với nhãn đúng; nếu chưa đủ CNN FL evidence thì Demo FL CNN phải giới hạn smoke/conditional hoặc ghi BLOCKED, theo xác nhận nhóm trưởng.

## 8. Biên bản review tích hợp cuối GĐ2 (26/12/2026)

**Mục đích:** rà soát handoff A2 ↔ B1/B2/B3 ↔ C1/C2/C3, đánh giá A3/A4 và release C4; biên bản tài liệu, không phải biên bản cuộc họp/biểu quyết đã được các bên ký. Căn cứ chính là snapshot E0–E6 và log/evidence xuất tương ứng.

| ID | Điểm giao tiếp / tiêu chí | Trạng thái | Kết luận / hành động |
|---|---|---|---|
| IR-01 | B1/C1 → B2/B3: split, raw 18f, metadata, 5-class y | PASS_DESIGN / OPEN_REAL | Schema đúng hợp đồng; xác minh offset, raw/export SHA-256 và split coverage thật; chưa có binary. |
| IR-02 | A2 ↔ A1: CNN23 model profile, mode, version, signature | PASS_EXPORTED_EVIDENCE | Sidecar + RC đồng nhất; formal approval còn pending, verify .pt trên runtime thật. |
| IR-03 | A2 ↔ C2/C3: CNN3D checkpoint loader (PR #61) | PRESENT_ON_MAIN / RUNTIME_OPEN | Server trước #61 chỉ MLP; main mới có sequence loader. Chạy lại test CNN + regression MLP. |
| IR-04 | B2/B3 ↔ A2: shared scaler, source_line, lazy L16 | PASS_DESIGN / BLOCKED_DATA | Logic đã có; fragmentation và phương án context partition chưa chốt, guard/padding còn cần đồng bộ. |
| IR-05 | B1 RC #53 ↔ #61 config CNN | BLOCKED (P0) | Config hash khác thực; re-export/rebuild + xác nhận B2/A3/A2, source_commit và data scale. |
| IR-06 | B3 ↔ C2: local training, n_k, FedAvg accepted updates | PASS_EXPORTED_EVIDENCE MLP / OPEN CNN | 2×5 rounds MLP, 50 accepted G4. Đổi config demo B3 sang CNN có phê duyệt và chạy lại. |
| IR-07 | C3 ↔ C2: canonical key/hash & transport | PASS_DESIGN / REPORTED | Reorder sau decode; 3/3 adapter A2 reported; kiểm mismatch, duplicate/reject, no global change on fail. Không equate payload hash. |
| IR-08 | C2 #65 transport benchmark | PASS_EXPORTED_EVIDENCE MLP / OPEN CNN | 80 samples TCP/FedAvg khớp; đo CNN RC thực, không lấy latency MLP làm CNN. |
| IR-09 | A3 ↔ B3/C2: evaluate Val/Test và full-scale | PARTIAL / BLOCKED_FULL | 6 centralized/12 scaled MLP/2×5 round MLP có evidence; 9 full CNN pending. |
| IR-10 | A2/A4 ↔ C1: inference guard/reliability | PARTIAL / OPEN | Guard raw 3D, canonical IDs và calibration có cơ sở; còn padding/dtype, T sau FL, latency end-to-end. |
| IR-11 | C1/C4: runtime, RAM, Docker/demo host | REPORTED / OPEN | C1 báo test hồi quy 257 pass/1 skip (37 riêng task), 3 readers, không chứng minh 5 CNN clients. B1 Docker MLP smoke reported; CNN Docker/máy Demo chưa có evidence. Python 3.11+ là runtime cần đồng bộ do legacy datetime.UTC; AST py310 không đảm bảo chạy Python 3.10. |
| IR-12 | G5/G6 boundary | DESIGN_ONLY | Nối tiếp GĐ3; xác thực, replay, tamper/hash verification, poisoning defense không tự coi đã triển khai. |

### 8.1. Đóng các điểm mở W06-A1

| Điểm W06 | Hiện tại | Trạng thái |
|---|---|---|
| G1 canonical ID | A2 normalize pair source_file/int(source_line), báo 0 overlap/duplicate trên 70.923/12.011/15.002; probe tách hàm A1 chặn a:01 vs a:1 và không cắt ID dài. | PASS_SYNTHETIC / REPORTED_REAL; còn kiểm offset/file alias thực. |
| G2 provenance/purge | B1 manifest và counts có đầy đủ trường, kiểm 40/40 reported; config hash lỗi khi cập nhật CNN. | OPEN — raw membership/hashes và purge thật chưa rerun, rebuild RC. |
| G3 reset/guard/FL | sequence builder có reset, B3 bridge/main hỗ trợ 3D, guard A2 có; fragmentation và padding/dtype còn mở. | PARTIAL; cần pilot CNN thực. |
| G4 freeze/Test | Sidecar/RC metadata khớp; A3 3 seeds, Test 15.002; FL scaled test unused. | PARTIAL; thiếu .pt/.npz/raw, CNN best checkpoint và final Test. |
| W06-R5 calibration | W07 sweep validation-only, T=0,40 RC; stress nhiễu có evidence. | PASS_EXPORTED_EVIDENCE, follow-up calibration global model/FP/FN. |

## 9. Action list và cổng chuyển tiếp Demo

| Ưu tiên | Owner phối hợp | Đầu việc | Definition of Done / evidence |
|---|---|---|---|
| P0-1 | B1 + B2 + A2/A3 | Rebuild manifest #53 theo config CNN #61/main; xác nhận NSIID vs pure, data scale, scaler | source_commit/config/checkpoint/split/export hashes đúng bytes, kiểm membership/counts và verify log; B2 review; status RC/FROZEN đúng quyết định. |
| P0-2 | B2 + B1 + A2/B3 | Giải quyết fragmentation; Option 4 hoặc block proposal | Quy tắc history theo Train/split/file/client, effective-window histogram, kiểm leakage, compare pilot theo cùng seed/protocol, nhóm duyệt trước full. |
| P0-3 | B3 + C2 + C3 + A2 | Pin CNN23 RC và server/bridge mới, chạy integration smoke | Verify .pt & meta, 1 synthetic round (#61 test) và regression MLP; sau đó ít nhất 3 round thực trên demo scenario IID/Non-IID K=5 theo thống nhất, log accepted/rejected/n_k/hash/scope, không ghi full nếu scaled/smoke. |
| P0-4 | B3 + C2 + A3 | Stability/benchmark cuối GĐ2 | Cập nhật config/export CNN, best round/manifest, per-round/client metrics, checkpoint hash thực; C2 benchmark CNN và ghi máy. B3 ngưỡng 5/5, 0 fail, Val F1>=0,95, FPR<=0,02 là gate đã dùng cho legacy; xác nhận trước khi áp chính thức sang CNN. |
| P1-1 | A2 + A4 + C1 | Guard/parity inference và scaler/padding | Test dtype, invalid shape, nonzero masked bytes, 11-bit ID/DLC, finite, no double-scale, reset/zero padding; log confidence errors, test boundary. |
| P1-2 | A3 + B2 | Tổng hợp 9 full CNN runs khi có | Kịch bản/seed thống nhất trước, max 50 rounds, local epoch 1, early stopping 5; seed 42/43/44; chọn Val, final Test một lần, metrics phân tầng, không lấy diagnostic làm chính thức. |
| P1-3 | C4 + C1/B3/C2 | Runtime & reproduction | Requirements/commit/CPU RAM/load time, lazy sequence, Docker/smoke máy Demo thật; Ruff py310, pyrefly, pytest và artifact hashes có log. |
| P1-4 | A1 + Reviewer + nhóm trưởng | Khóa biên bản review kỹ thuật | Reviewer xác nhận blocker/owner, check quyết định Mentor còn pending; chỉ mở PR sau khi nhóm duyệt bản nội bộ. |

**Điều kiện GO/NO-GO:** GO cho review tài liệu và Demo tập trung CNN23/baseline MLP với giới hạn công bố; GO có điều kiện cho FL CNN smoke sau P0-1..3, không được gọi là FL CNN full kết quả chính thức; NO-GO cho tuyên bố hoàn thành FL CNN GĐ2 hoặc blockchain production khi chưa có evidence P0-4/full và reviewer xác nhận. Nếu thời gian Demo không đủ, đề xuất trình bày ba tầng bằng chứng có nhãn và liệt kê blocker, không điền số giả.

Tham số kế thừa: FedAvg n_k, 50 rounds tối đa, local_epochs=1, patience=5, seed 42/43/44, checkpoint theo Macro-F1 Val/tie-break val_loss. Batch 512/lr 0,001/min_fit_clients 2/init checkpoint là trạng thái PROPOSED trong config W06; B3 demo gate 5/5 accepted không đồng nghĩa min_fit_clients=5. Full run không bật scaled_subsample, max_train_batches, eval_max_rows; nếu chạy ngắn hoặc scaled phải giữ smoke/provenance. Chia nhỏ demo gate và full science gate.

## 10. Kiểm tra độc lập trong vòng review A1

Môi trường review Python 3.12.16, NumPy, thư viện chuẩn. Bundle không có .pt/.npy/.npz/raw HCRL, không có 4 PNG của A3 (export text only), không có PyTorch/pytest/Ruff/pyrefly. A1 không tự ghi PASS cho test chưa chạy.

| Kiểm tra đã thực hiện | Kết quả thực tế |
|---|---|
| So sánh source snapshots | 7/7 file mục §2/§5.2 byte-identical main vs #60/#61/#65 (2 adapter/RC, 3 runner/config/test, 2 benchmark script/summary). Server/bridge main khác #61 do logging/handling nhưng còn branch verify_sequence_checkpoint; kiểm old #53/#60 không có branch này. |
| Sidecar | 3/3 model identity + declared hash/frozen/origin; 3/3 dims, param totals, scaler std và keys; 2/2 model_signature CNN tính lại từ metadata khớp. Chưa hash bytes checkpoint. |
| B1 | 3/3 scenario thống kê 5 node; tổng, class_counts, weight fractions đúng. Config hash cũ khớp sau LF nhưng lệch CNN config mới (reproduced blocker). |
| A3 centralized | 6×10 metric mean/std tính lại từ 3 seeds, khớp dữ liệu A3 sau làm tròn (dung sai 1e-6). |
| FL W06 | 12 run configs MLP scaled, final_test=false; 4 nhóm mean/pop std/zero fail/reject khớp CSV trong dung sai làm tròn. |
| W07-B3 | 10 nhóm/50 G4 accepted kiểm từ CSV, trọng số n_k đối chiếu; 2/2 run summary ↔ manifest khớp. |
| C2 | 80/80 sample rows (TCP, FedAvg 2/5/10), tính lại 4 mean và 4 p95 khớp; không benchmark lại. |
| SHA256SUMS A2 | 11/11 text khớp **chỉ sau normalize CRLF→LF**; 0/11 raw bytes match. |
| SHA256SUMS A3 | 11/11 text khả dụng khớp sau normalize CRLF→LF, 4 PNG thiếu, 0/11 raw bytes match. Không tuyên bố 15/15. |
| Probe functions từ source A2 (AST trích đúng hàm, không import model) | Canonical a:01/a:1 overlap bị reject; long ID không bị truncate. Raw guard 1 hợp lệ/5 invalid (ID, DLC, byte, mask, NaN) kiểm được; tái hiện OPEN float64 và nonzero masked byte được chấp nhận. |
| Probe window functions (AST trích hàm compute_segment_starts/build_causal_window_at) | PASS_SYNTHETIC: padding trái đúng và không qua segment, không chạy torch Dataset. |
| AST Python 3.10 syntax | 21/21 tệp upstream chọn lọc parse được (server, validation, aggregation, transport, bridge, runner, sequence_features/models, adapter, tests A2/CNN, C2 benchmark, B1 scripts, B3 source/scripts/test và A3 source/scripts). Chỉ kiểm syntax, không nói runtime py310. |
| B3 unit test | **2/2 PASS** chạy thật trên snapshot E6 bằng unittest (fixture giả lập stability gate, không train). |
| Full pytest, Ruff, pyrefly, checkpoint load, CNN multi-round, dataset leakage từ raw, Docker | NOT_RUN tại A1 vòng này; lý do thiếu runtime/binary/full repo; đề nghị chạy trên bản checkout đủ artifact. |

Để tái lập kiểm tra runtime sau khi có repo/đúng dependency và artifact (reviewer chạy, không phải kết quả đã thực hiện của A1):

```powershell
git fetch origin
git rev-parse origin/main
git status
python --version
python -m pytest tests/w07_a2/test_w07_a2_demo_release.py tests/integration/test_w06_cnn_runner.py tests/integration/test_fl_e2e_w05.py tests/test_fl_server.py tests/unit/federated/test_model_change_compatibility.py -q
python -m unittest discover -s tests/w07_b3 -v
python -m pytest -q
ruff check --target-version py310
pyrefly check
```

Chỉ chạy B3 W07 test khi snapshot/branch đã có module tương ứng (main tại E0 chưa có W07-B3). B1 verify/build cần dữ liệu và script #53 đồng bộ config; thực hiện theo README B1, không thay bản RC hiện tại trước khi được duyệt. Nếu đọc SHA trên Windows, đối chiếu đúng bytes theo quy ước LF Git và kiểm file nhị phân nguyên trạng; không dùng LF normalize cho file .pt/.npy hay để che thay đổi nội dung. Ghi log với version/commit, số pass/fail/skip, lý do skip/test chưa chạy; không tự phê duyệt quality gate của repo từ review text-only.

## 11. Bàn giao, trách nhiệm và kết luận

Sản phẩm A1 W07 gồm tài liệu này tại `reports/a1/week07/A1_W07_IDS_FL_Architecture_and_Integration.md` và `reports/a1/week07/SHA256SUMS.txt`, chuẩn UTF-8/LF, không thêm dataset/log cá nhân, không sửa source/config/hợp đồng đã có. Phiên bản v0.2 đã qua vòng review kỹ thuật của A2 và đồng bộ trạng thái PR thực tế trên GitHub ngày 26/12/2026; sẵn sàng mở PR `docs/P2-W07-A1-ids-fl-architecture` để nhóm trưởng/Reviewer duyệt merge (không tự chuyển các quyết định Mentor sang nghiệm thu chính thức).

Kết luận: kiến trúc GĐ2 đã đồng bộ ở mức contract và code với hướng CNN23, mẫu đối chứng MLP23, bridge 3D và server sau #61. Đã có căn cứ mạnh từ centralized RC và FL legacy để trình bày tiến độ, nhưng P0 manifest, sequence continuity, CNN multi-round + benchmark phải hoàn tất trước tuyên bố FL CNN end-to-end. A1 đề nghị nhóm trưởng điều phối B1/B2/A2/B3/C2/C3/A3 xác nhận các action P0; C4 kiểm runtime/reproducibility; giữ toàn bộ quyết định Mentor chưa duyệt ở trạng thái PENDING/OPEN.

**Trạng thái tạo PR:** Đã qua review kỹ thuật nội bộ (A2, 26/12/2026); sẵn sàng mở PR `docs/P2-W07-A1-ids-fl-architecture` vào `main` để nhóm trưởng kiểm duyệt cuối cùng.
