# SGOD-P3-W10-B2 — Paired FL Verification Evaluation (REQ-09, REQ-10)

**Task:** `SGOD-P3-W10-B2` (`REQ-09`, `REQ-10`)
**Owner:** B2 — Huỳnh Nhật Huy
**Phạm vi & Giả định:** Thực nghiệm đối chứng có giới hạn (`SIMULATED_BOUNDED_OFFLINE_PAIRED_EVAL`) sử dụng mô hình đóng băng `checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt` (`1D-CNN 23f`), dữ liệu chuỗi tổng hợp offline (`K=5`, `seed=42`, `rounds=3`), và `PermissionedHashLedger` mô phỏng trong bộ nhớ (`blockchain/simulator.py`) dưới giả định `docs/blockchain/hash_contract.md` (`Draft v0.2`) + `sgod-torch-bin-v1`. Báo cáo tách bạch 3 lớp độ trễ (`ids_inference_ms`, `fl_communication_ms`, `blockchain_verify_ms`) và 3 lớp băng thông (`model_payload_bytes`, `envelope_header_bytes`, `ledger_metadata_bytes` -> `bytes_tx`, `bytes_rx`) theo `SEC-TM-15`.
**Giới hạn:** Không sử dụng `global/test` / `--final-test` (vẫn khóa nghiêm ngặt); không khẳng định kết quả blockchain thật hay tích hợp `W09-C2`/`W09-C3` end-to-end.

## 4 Cấu hình đối chứng (cùng mô hình, dữ liệu, seed=42, hyperparameters)
1. `A_no_verify_clean` — FL không bật xác minh hash/ledger (clean).
2. `B_verify_on_clean` — FL bật xác minh `PermissionedHashLedger` + C3 transport (clean).
3. `C_verify_on_transit_tamper` — FL bật xác minh khi 1 client bị sửa trọng số trên đường truyền sau khi ghi hash (kiểm chứng từ chối `REJECTED`).
4. `D_verify_on_poison_valid_hash` — FL bật xác minh khi 1 client gửi trọng số đầu độc nhưng tự tính lại `weights_hash` + `metadata_hash` hợp lệ (kiểm chứng giới hạn `REQ-09`: hash hợp lệ vẫn được chấp nhận).

## Hướng dẫn tái lập (từ thư mục gốc repository)
```bash
python -m pytest tests/federated/test_w10_paired_verify_experiment.py -v
python -c "import json; from pathlib import Path; from src.federated.w10_paired_verify_experiment import run_w10_b2_paired_suite, write_paired_comparison_csv; rep = run_w10_b2_paired_suite('.', seed=42, rounds=3); out = Path('results/federated/week10/w10_b2_paired_verify_experiment.json'); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'); write_paired_comparison_csv(rep, 'results/federated/week10/w10_b2_paired_comparison.csv')"
```
