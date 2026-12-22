# SGOD-P3-W08-B1 — Chuẩn bị metadata model/client/round cho hash

Owner B1 · Reviewer đề xuất B2 · REQ-08 · phiên bản `w08-b1-0.1` · 22/12/2026
**Trạng thái: bản nháp để B+C thống nhất định dạng hash (23/12).** Chưa tích hợp module Blockchain thật của C; mọi phần mô phỏng ghi rõ `MOCK`.

## 1. Phạm vi
B1 chuẩn bị **dữ liệu đầu vào** cho hash: metadata của model, client và round, cùng cách tính `metadata_hash` (hash_contract §4.2, §4.2.1) và kiểm tra hợp lệ (§8.2). Không thuộc phạm vi B1: tuần tự hóa trọng số (A2/C2/B2), ghi/đọc sổ cái (C), Fabric hay mô phỏng và ngưỡng benchmark (chờ mentor).

## 2. Đầu vào đã đọc
`docs/blockchain/hash_contract.md` (Draft v0.2) · `docs/fl_contract.md` (bảng ánh xạ trường hash) · `docs/model_interface.md` · `checkpoints/w05_a2/*.meta.json` · `src/fl/{contracts,validation}.py` · `src/integration/fl_e2e_bridge.py` (nơi sinh `update_id`, `nonce`) · log FL thật `outputs/w06/{docker_smoke,iid_K5_seed42_s42,label_K5_a0.5_nsiid_seed42_s42}/` · `results/w07_b1/partition_manifest.json`.

## 3. Nguồn từng trường (thật hay mock)
| Trường (hash_contract v2) | Nguồn | Trạng thái |
|---|---|---|
| `contract_version`, `hash_algorithm` | hằng số `v2`, `SHA-256` | thật |
| `task_id` | `run_config.json` → `args.task_id` | thật |
| `model_id`, `model_version`, `serialization_version` | `checkpoint.meta.json` (`mlp_baseline`, `1.0.0`, `sgod-torch-bin-v1`) | thật |
| `round_id`, `participant_id`, `num_samples`, `weights_hash` | `client_round_metrics.csv` (`weights_sha256` do `compute_state_dict_sha256` ghi lúc chạy) | thật |
| `update_id`, `nonce` | **tái tạo theo công thức của bridge** (`{task}-r{round}-{client}`, `nonce-{round}-{client}`) vì log không lưu | suy ra từ code, không phải giá trị đã log |
| `timestamp` | **log chưa ghi `submitted_at_utc`** → dùng placeholder `1970-01-01T00:00:00Z` | **MOCK** (đánh dấu `mock_fields`) |
| `dataset_version` | `hcrl-partition-<manifest_version>/<scenario>` | thật (từ manifest W07) |
| `data_schema_version`, `label_mapping_version` | `schema_version` của checkpoint; `hcrl-5class-v1` | thật / quy ước B1 |
| `training_config_hash` | SHA-256 JSON chuẩn hóa của `local_epochs, batch_size, learning_rate, early_stopping_patience, min_fit_clients, init, seed, scaled_subsample` | thật |

Thông tin truy vết **không băm** (nằm ở `sidecar`): `partition_size`, `manifest_n_k`, hash file chỉ mục client trong manifest, `model_signature`, `global_model_hash_before`, `seed`.

## 4. Chạy
```
python scripts/w08_b1_build_metadata.py --runs outputs/w06/docker_smoke outputs/w06/iid_K5_seed42_s42 outputs/w06/label_K5_a0.5_nsiid_seed42_s42 --out results/w08_b1
python scripts/w08_b1_golden_vectors.py          # vector đối chiếu cho C
python -m pytest tests/w08_b1 -q -rs             # cần torch và outputs/w06 để không skip
python scripts/w08_b1_mutation_check.py          # phá cố ý logic, test phải bắt được
```
Test cần torch (so `compute_state_dict_sha256` của checkpoint thật với metadata) tự bỏ qua khi thiếu torch: chạy trên Colab hoặc Docker để xác nhận.

## 4a. Dùng từ module khác
Import từ `src.w08_b1.hash_metadata`: `build_metadata` (dựng bản ghi), `check_submission(meta, MockLedger(), expected_round=...)`, `verify_update(meta, ledger, recomputed_weights_hash=...)`. Bên gọi tự tính `weights_hash` từ trọng số nhận được. `MockLedger` là mô phỏng; định dạng hash còn là bản nháp.

## 5. Bằng chứng (22/12/2026)
- **126 test**: hợp lệ, sai format, sai lệch (kể cả khi không gửi kèm `metadata_hash`); **14 đột biến** phải bị phát hiện.
- Kết quả chạy đầy đủ: `logs/w08_b1_test_results.txt` (commit được test ghi ở đầu log).
- **Nhất quán trên log FL thật** (`results/w08_b1/consistency_log.txt`, 3 run, 270 bản ghi): hash toàn cục liên tục từ hash checkpoint ban đầu qua mọi round; tổng `num_samples` bằng `total_samples` của round; tập client nhận khớp `accepted_client_ids`; `num_samples` bằng `partition_size` và ≈2% `n_k` của manifest (bản SCALED).
- **Vector đối chiếu** cho C: `results/w08_b1/golden_vectors.json` (6 trường hợp, tính độc lập bằng `json.dumps`).

## 6. Phát hiện cần B+C quyết định (23/12)
| # | Phát hiện (bằng chứng) | Đề xuất |
|---|---|---|
| 1 | **Trùng `update_id`/`nonce` giữa các lần chạy**: `update_id` không chứa seed/run và `task_id` mặc định chỉ theo kịch bản. 15 `update_id` trùng giữa `docker_smoke` và `iid_K5_seed42_s42` với trọng số khác nhau; sổ cái thật sẽ trả `DUPLICATE_UPDATE`/`NONCE_REUSED` | `task_id` thêm mã run (seed hoặc UUID); `nonce` sinh ngẫu nhiên (§6.2) |
| 2 | **`nonce` xác định trước** (`nonce-{round}-{client}`), chỉ đảm bảo không trùng trong một run | Sinh ngẫu nhiên đủ mạnh, hoặc ghi rõ nonce chỉ để chống trùng lặp |
| 3 | **Định dạng `timestamp`**: code ghi `isoformat()` (`…+00:00`, có micro giây), ví dụ hợp đồng dùng `Z`; hai dạng cho hai hash khác nhau (vector E) | Chọn **một** dạng (đề xuất `…Z`) và chuẩn hóa trước khi băm (`normalize_timestamp`) |
| 4 | **Tên `serialization_version`**: `fl_contract` và checkpoint dùng `sgod-torch-bin-v1`, `hash_contract` §4.4 ví dụ dùng `v1`. Bộ tuần tự hóa chuẩn của B2 có thể đổi tên | Thống nhất tên; B1 đang chỉ chấp nhận `sgod-torch-bin-v1` |
| 5 | **Trường ngoài danh sách §4.2.1** (`model_signature`, hash mô hình toàn cục gốc) không được băm: cùng bản cập nhật có thể gắn với mô hình gốc khác mà hash không đổi | Cân nhắc thêm trường tùy chọn `base_model_hash`; hiện B1 bỏ qua trường lạ khi băm |
| 6 | `participant_id` dạng `label-01` trùng giữa hai kịch bản label (đã ghi ở W07) | Không lỗi trong cùng `task_id`; giữ `scenario_client_id` ở sidecar |
| 7 | `weights_hash` mới được kiểm qua log; tính lại từ trọng số thật cần torch | Chạy test cuối trên Colab/Docker; chờ B2 xác nhận tuần tự hóa chuẩn |

## 7. Hash khớp ≠ phát hiện model poisoning
`VALID` chỉ nói: metadata và hash đúng với bản đã ghi nhận, và trọng số nhận được trùng `weights_hash` đã khai (toàn vẹn + chống trùng lặp + truy vết). Nó **không** nói trọng số có độc hay không. Test `test_poisoned_but_consistent_update_passes_hash_check`: client độc hại lật dấu và khuếch đại trọng số rồi tự băm đúng thì vẫn nhận `VALID`; chỉ khi trọng số bị đổi *sau khi băm* thì mới ra `INVALID`. Phát hiện đầu độc cần cơ chế khác (kiểm tra chuẩn/độ lệch của cập nhật, so sánh giữa client, gom nhóm hoặc Byzantine-robust aggregation).

## 8. Checklist Definition of Done
- [x] Có source (`src/w08_b1/`), tài liệu này, nguồn tham khảo (mục 2) và artifact (`results/w08_b1/`)
- [x] Test chạy lại được, có log (`logs/w08_b1_test_results.txt`, `consistency_log.txt`)
- [x] Phân biệt hash khớp với phát hiện poisoning (mục 7)
- [ ] **B+C thống nhất định dạng hash (23/12)**: mục 6 chờ quyết định
- [ ] **C ghi/đọc hash thử thành công (26/12)**: chưa tích hợp; hiện chỉ có sổ cái mô phỏng `MockLedger`
- [ ] Test trọng số thật bằng torch (Colab/Docker)
- [ ] Reviewer B2 xác nhận (chưa duyệt, không tick hộ)
- Chờ mentor: chọn Fabric/mô phỏng, ngưỡng benchmark (ngoài phạm vi B1)
