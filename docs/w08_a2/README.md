# SGOD-P3-W08-A2 — Model Weight & Output Impact Verification Probes

- **Owner:** A2 — Trương Trọng Tấn (`@trongtan0079`)
- **Task:** `SGOD-P3-W08-A2` (`z8tj1hzwg4`) — Chọn phép kiểm chứng đầu ra model/weights đánh giá tác động cho Giai đoạn 3 (Blockchain & Bảo mật).
- **Handover Targets:** **A1** (`W08-A1` Threat Model), **A3** (`W08-A3` Security Metrics & Test Matrix), **A4** (`W08-A4` Attack Scenarios), **C2/C3/Blockchain** (`W09–W10`).

## Cấu trúc gói bàn giao (Chuẩn C4)

```text
src/w08_a2/
  __init__.py
  weight_impact_probe.py            # Bộ phép đo 3 lớp (L1 SHA-256, L2 Weight-Space, L3 Output-Space) & 9 kịch bản tấn công
scripts/w08_a2/
  __init__.py
  run_w08_a2_impact_audit.py        # Script chạy 18 thực nghiệm trên checkpoint thật W05 MLP & W06 1D-CNN
tests/w08_a2/
  __init__.py
  test_w08_a2_weight_impact_probe.py # 8 unit, determinism, fail-closed & artifact tests
results/w08_a2/
  w08_a2_impact_matrix.csv          # Bảng 18 kịch bản (2 model x 9 tấn công trên 15,002 mẫu HCRL Test)
  w08_a2_impact_summary.json        # Toàn bộ chỉ số chi tiết & ngưỡng phát hiện 3 lớp đề xuất
  SHA256SUMS.txt                    # Manifest toàn vẹn SHA-256
docs/w08_a2/
  README.md
reports/a2/week08/
  A2_W08_Weight_Impact_Verification.md
```

## Chạy nhanh kiểm thử & tái lập

```bash
# Chạy toàn bộ unit & artifact tests
pytest tests/w08_a2/test_w08_a2_weight_impact_probe.py -v

# Tái lập kiểm định 18 kịch bản trên tập HCRL Test (15,002 mẫu)
python scripts/w08_a2/run_w08_a2_impact_audit.py <PATH_TO_HCRL_C1_EXPORT_DIR> --out-root .
```
