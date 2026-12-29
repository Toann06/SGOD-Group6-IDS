# BÁO CÁO KIỂM THỬ & CHẤT LƯỢNG (`SGOD-P3-W09-A3` — TEST REPORT)

- **Nhiệm vụ:** `SGOD-P3-W09-A3` (`Before-After Metrics`, `REQ-09`)
- **Nhánh:** `feature/P3-W09-A3-before-after-metrics` (đối chiếu trên `origin/main` `ad56598`, phiên bản `v1.2.1`)
- **Môi trường kiểm định:** Windows · `Python 3.13.5` (`pytest 9.2.0`, `ruff 0.17.6`) kèm kiểm tra tương thích cú pháp AST `Python 3.10` và chuẩn `ruff --isolated --target-version py310`

---

## 1. Phạm vi & Phân tách Dữ liệu Kiểm thử

1. **Unit / Boundary / Error-Handling Tests (`tests/w09_a3/test_w09_a3_before_after_metrics.py`):**
   - Toàn bộ dữ liệu đầu vào tổng hợp trong bộ test (`_make_fixture_w09_a2_bundle`) được gắn nhãn tường minh **`FIXTURE_ONLY`** và cô lập trong `tmp_path` của `pytest`, tuyệt đối không ghi vào `results/w09_a3/`.
2. **Real-Artifact Pipeline & Integrity Test:**
   - Dữ liệu thật trong `results/w09_a3/` được sinh trực tiếp từ hiện vật `SGOD-P3-W09-A2` (`feature/P3-W09-A2-tampered-fl-run`, commit `70120c5`, `28` lượt trên checkpoint đóng băng thật, `92` sự kiện audit).
   - Ca `test_repo_w09_a3_generated_artifacts_match_sha256sums` xác minh lại 100% mã băm trong `results/w09_a3/SHA256SUMS.txt`.

---

## 2. Chi tiết Các Hạng mục Kiểm thử Trong `tests/w09_a3/`

| Tên Test Case | Mục tiêu kiểm chứng | Nhãn đầu vào |
|---|---|---|
| `test_valid_fixture_pipeline_and_reproducibility` | Đầu vào hợp lệ, tính 2 trục, không lọt đường dẫn cá nhân, tái lập CSV giống hệt từng byte, LF | `FIXTURE_ONLY` |
| `test_division_by_zero_and_boundary_values` | Chia cho `0` (`N/A_ZERO_BASELINE`), giá trị thiếu (`None`), tập sự kiện rỗng (`NOT_APPLICABLE_*`) | `Unit / Boundary` |
| `test_missing_upstream_artifacts_fails_closed_with_exit_2` | Thiếu tệp `W09-A2` ném `MissingUpstreamDependencyError` và CLI thoát mã `2` (`PENDING`) | `Fail-Closed` |
| `test_invalid_inputs_non_finite_empty_and_duplicate_rows` | Từ chối `NaN`/`Inf`, CSV rỗng, bản ghi trùng `(model, scenario)`, lệch số `CSV ↔ JSON` (exit `3`) | `Negative / Corrupt` |
| `test_comparability_gate_blocks_incompatible_before_after_pairs` | Chặn gộp cặp so sánh khi khác `before.global_model_hash` (`ComparabilityError`) | `Fairness Gate` |
| `test_missing_columns_and_cli_refresh_checksums` | Thiếu cột CSV bắt buộc và kiểm tra cờ CLI `--refresh-checksums-only` | `Schema / CLI` |
| `test_repo_w09_a3_generated_artifacts_match_sha256sums` | Đối chiếu khớp toàn bộ chữ ký SHA-256 trong `results/w09_a3/SHA256SUMS.txt` | `Observed Artifacts` |
| `test_csv_internal_delta_and_metadata_cross_validation_fail_closed` | Từ chối sai lệch nội bộ `delta_*`, `delta_fnr_*` và bất khớp metadata `CSV ↔ JSON` | `Fault Injection` |
| `test_audit_jsonl_rejects_extra_runs_unknown_roles_and_quarantine_mismatch` | Chặn sự kiện ngoài CSV, `submission_role` lạ và lệch `quarantined_submissions` trong JSONL | `Fault Injection` |
| `test_dynamic_markdown_handles_none_rates_and_mutated_metrics_without_hardcoding` | Đảm bảo Markdown không crash khi `value=None` và cập nhật động khi đổi số liệu đầu vào | `Regression / Dynamic` |
| `test_plot_counterfactual_handles_partial_pending_pairs_without_shape_crash` | Đảm bảo biểu đồ `fig2` không crash lệch shape khi thiếu cặp `PENDING_SCENARIO_PAIR` | `Boundary / Chart` |
| `test_p1_01_json_deltas_normal_fnr_zero_support_and_strict_json` | Đóng `P1-01/P2-01/P2-02`: chặn sai/thiếu JSON delta, `normal` FNR, `NaN` xuất JSON, cột thừa CSV, lệch `global_hash_changed` | `Fault Injection` |
| `test_p1_02_comparability_gate_blocks_null_hash_seed_ledger_and_mode_drift` | Đóng `P1-02`: chặn `hash=None`, `dataset_scope` trắng, `seed=None/bool`, lệch ledger summary/run và sai `defense_mode` thực tế | `Fault Injection` |
| `test_p1_03_jsonl_semantics_round_id_roles_duplicates_and_reject_codes` | Đóng `P1-03`: chặn lệch `round_id`, trùng sự kiện, sai `(accepted, status, layer)`, role sai kịch bản, khoảng trắng role và lệch `reject_codes` | `Fault Injection` |
| `test_p1_04_dynamic_conclusions_for_degradation_partial_block_zero_events_and_probe` | Đóng `P1-04/P2-03`: kết luận đổi động khi suy giảm/chặn một phần/0 sự kiện, cập nhật kích thước probe và baseline FNR | `Regression / Dynamic` |
| `test_p1_05_charts_handle_missing_none_all_pending_and_custom_models` | Đóng `P1-05`: biểu đồ hiển thị `N/A`/thông báo khi thiếu/`None`/all-pending, giữ đủ mô hình tùy chỉnh và tiêu đề động | `Boundary / Chart` |
| `test_p2_04_refresh_checksums_only_fails_closed_on_empty_dir` | Đóng `P2-04`: `--refresh-checksums-only` trả mã thoát `2` trên thư mục trống | `CLI Fail-Closed` |
| `test_p2_02_null_fnr_when_class_support_is_zero_roundtrip` | Đóng `P2-02`: hỗ trợ đồng nhất `None` FNR giữa CSV/JSON khi lớp không có mẫu | `Contract Alignment` |
| `test_p1_02_models_audited_hash_mismatch_fails_closed` | Đóng `P1-02`: chặn bất khớp `before.global_model_hash` so với `models_audited` | `Fault Injection` |
| `test_p1_r01_reject_role_and_layer_drift` | Cơ cấu vai trò và lớp từ chối (4 ca) | `P1-R01` |
| `test_p1_r02_audited_model_membership` | Mô hình trùng hoặc thiếu trong danh mục (2 ca) | `P1-R02` |
| `test_p1_r02_forbid_cross_round_pair` | Từ chối cặp khác vòng FL (1 ca) | `P1-R02` |
| `test_p1_r03_independent_evidence` | Thiếu riêng từng nhóm bằng chứng (2 ca) | `P1-R03` |
| `test_p1_r03_probe_source_and_distinct_rounds` | Hai vòng FL và 333 mẫu từ train_fallback (1 ca) | `P1-R03` |
| `test_p2_r01_refresh_requires_every_output` | Thiếu lần lượt từng đầu ra, giữ nguyên manifest (7 ca) | `P2-R01` |
| `test_p2_r01_manifest_rejects_renamed_figure` | Thay tên ảnh nhưng vẫn đủ 23 mục (1 ca) | `P2-R01` |
| `test_p2_r02_chart_pending_model_and_none` | Mô hình chờ, Macro-F1 thiếu và giá trị 0 thật (1 ca) | `P2-R02` |
| `test_p2_r03_normal_fnr_matches_benign_fpr` | Normal FNR khác Benign FPR ở từng phía (2 ca) | `P2-R03` |

---

## 3. Kết quả Chạy Kiểm tra Thực tế

Có 28 hàm kiểm thử, tương ứng 40 ca sau khi mở rộng các tham số. W09-A3 `40/40`, A3 W06–W09 `122/122`, kèm W09-A2 `145/145`, tích hợp thêm PR #76 và #84 `166/166`.

- Cả `pytest` và `python -m pytest` đều đạt 145 ca trên `main` (`ad56598`) ghép A2 (`70120c5`) và A3. Thêm 21 ca từ `tests/blockchain/test_simulator.py` (#76, `604f0d3`) và `tests/federated/test_w09_hash_roundtrip_and_malformed.py` (#84, `7604fc6`) đều đạt. Hai cảnh báo về pytest 10 đến từ plugin anyio và dash.
- Bộ kiểm toán CLI độc lập gồm 83 ca cũ và 29 ca mở rộng, tách khỏi tổng pytest. Cả 112 ca trả đúng mã thoát. Trong đó 101 ca bị từ chối do vi phạm dữ liệu, 3 ca thiếu đầu vào và 8 ca hợp lệ.
- Sau khi xóa đầu ra trong bản thử, CLI trực tiếp không đặt `PYTHONPATH` tái sinh đủ 8 tệp giống từng byte, kể cả manifest. Hai CSV và một JSON khớp các bản v1.0, v1.1, v1.2.

- **Pytest W09-A3:** `python -B -m pytest -p no:cacheprovider -q tests/w09_a3` → **`40/40 PASSED`**.
- **Pytest Hồi quy Liên tuần A3 (W06–W09) + W09-A2:** `python -m pytest -q tests/w09_a3 tests/w06_a3 tests/w07_a3 tests/w08_a3 tests/w09_a2` → **`145/145 PASSED`** (`122/122` liên tuần A3 + `23/23` W09-A2, `0` failed, `0` skipped).
- **Ruff (Python 3.10 target, cả mặc định, `--isolated` & đa luật `E402/RUF100/I001/RUF022`):** **`0 errors` (`All checks passed!`)**.
- **AST Python 3.10 Static Parse:** **`8/8` tệp `.py` (`src/w09_a3`, `scripts/w09_a3`, `tests/w09_a3`) đạt chuẩn cú pháp Python 3.10**.
- **Vệ sinh tệp & Checksum:** Toàn bộ tệp mã nguồn và tài liệu `W09-A3` dùng UTF-8 không BOM, line ending `LF`, `0` đường dẫn máy cá nhân, toàn bộ `23/23` mục trong `results/w09_a3/SHA256SUMS.txt` khớp `100%`.

---

## 4. Hạng mục Chưa Chạy Do Thiếu Đầu vào (`NOT RUN / PENDING`)

- Chưa chạy kiểm thử hiệu năng thời gian thực / băng thông `CFG-B vs CFG-A` (`SEC-M05`) do `C2/C3/C4` chưa bàn giao telemetry trực tuyến có trường `ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`, `bytes_tx/rx`.
