# SGOD-P2-W07-A2 — Demo Phase 2 Model Release Candidate, 3D Sequence Adapter & Calibration/Stress Audit

- **Task ID:** `SGOD-P2-W07-A2` *(GĐ2 — Tuần 7: Chốt mô hình Demo GĐ2, adapter `sequence_3d` cho B3/C2, kiểm định calibration & input perturbation)*
- **Owner:** **A2 — Trương Trọng Tấn** (`@trongtan0079`)
- **Release Status:** `DEMO_RELEASE_CANDIDATE_PENDING_MENTOR` *(đề xuất `CANConv1DNet 23f` làm ứng viên chính, `22f` làm đối chứng, `MLP 23f` làm fallback — không tự phê duyệt thay Mentor `D-02`/`DEC-007`)*
- **Branch:** `feature/P2-W07-A2-demo-model-release`
- **Handover Targets:** **B3** (FL Client), **C2** (`FLServer` sequence loader), **C3** (Serialization), **A3** (`W07-A3`), **A4** (`W07-A4`), **A1** (`W07-A1`).

## 1. Cấu trúc Artifact (`W07-A2`)
```text
src/w07_a2/
  __init__.py
  demo_release_adapter.py          # Canonical IDs (G1), 3D CAN Guard (W05-A4-W05), Demo/FL adapter & Val calibration sweep
scripts/w07_a2/
  __init__.py
  run_w07_a2_demo_freeze.py        # CLI tái lập kiểm định trên tập HCRL thật (Val 12.011 & Test 15.002)
tests/w07_a2/
  __init__.py
  test_w07_a2_demo_release.py      # 5 unit, guard, adapter, calibration & SHA256SUMS tests
results/w07_a2/
  w07_a2_demo_release_manifest.json
  w07_a2_calibration_sweep.csv
  w07_a2_input_perturbation_stress.csv
  SHA256SUMS.txt
docs/w07_a2/README.md
reports/a2/week07/Bao_cao_SGOD_P2_W07_A2.md
```

## 2. Quickstart & Kiểm thử
```bash
# Chạy toàn bộ kiểm thử W07-A2
pytest tests/w07_a2/test_w07_a2_demo_release.py -v

# Tái lập đầy đủ kiểm định calibration, input stress test & latency trên tập HCRL thật
python scripts/w07_a2/run_w07_a2_demo_freeze.py <PATH_TO_HCRL_C1_EXPORT_DIR> \
  --w05-ckpt-dir checkpoints/w05_a2 \
  --w06-ckpt-dir checkpoints/w06_a2 \
  --out-dir results/w07_a2

# Kiểm tra tĩnh chuẩn Python 3.10
ruff check --target-version py310 src/w07_a2 scripts/w07_a2 tests/w07_a2
```

## 3. Hướng dẫn tích hợp cho `B3` & `C2 FLServer`
```python
from pathlib import Path
from src.w07_a2.demo_release_adapter import DemoSequenceModelAdapter

adapter = DemoSequenceModelAdapter(
    Path("checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.pt"),
    Path("checkpoints/w06_a2/cnn1d_b2_baseline_a_23_best.meta.json"),
)
# Suy luận có bật Guard 3D (N, 16, 23) + chuẩn hóa tự động từ scaler_stats trong meta:
probs = adapter.predict_proba(x_raw_seq_3d, already_scaled=False, validate_raw_guard=True)
# Xuất / nạp trọng số thuần float32 tương thích C3 serialization & C2 FedAvg:
fl_sd = adapter.export_fl_weights()
adapter.load_fl_weights(fl_sd, expected_sha256=adapter.state_dict_sha256)
```
