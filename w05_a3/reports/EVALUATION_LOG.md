# SGOD-P2-W5-A3 — NHẬT KÝ THỰC THI ĐÁNH GIÁ (`EVALUATION_LOG.md`)

- **Thời điểm ghi log:** `2026-12-11` (`UTC 06:55`)
- **Môi trường thực thi:** Windows (`AMD64`), Anaconda `Python 3.13.9`, `numpy 2.3.5`, `pandas 2.3.3`, `scikit-learn 1.7.2`, `matplotlib 3.10.6`, `pytest 8.4.2` *(lưu ý: môi trường không cài `torch`; toàn bộ pipeline đánh giá của `w05_a3` hoạt động thuần NumPy/stdlib và kiểm tra `checkpoint_sha256` + `model_signature` trực tiếp)*.
- **Cổng bảo vệ:** `Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)`

---

## 1. Lệnh Thực thi Đã Chạy

1. **Chạy pipeline đánh giá & xuất kết quả (`EXIT=0`):**
   ```powershell
   python w05_a3/scripts/run_w05_a3_evaluation.py
   ```
2. **Chạy toàn bộ unit & integration test (`15/15 PASSED` trong `5.90s`, `EXIT=0`):**
   ```powershell
   python -m pytest w05_a3/tests -v
   ```
   - Log chuẩn đã lọc đường dẫn cá nhân lưu tại: `w05_a3/results/test_results.txt`.

---

## 2. Nhật ký từng File / Slot Đánh giá

| Slot ID | Profile | Seed | Origin | Tập tin kiểm tra (`.npz` + `.meta.json` + `.pt`) | SHA-256 (`.npz` / `.pt`) | Kết quả |
|---|---|---|---|---|---|---|
| `A2_W04_18F_S42_REAL_100K` | `hcrl_frame_18` | `42` | `REAL` (`observed`) | `results/w04_a2/real_hcrl_100k_test_predictions.npz` + `checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.{meta.json,pt}` | `.npz`: `6cad7714c6e6f3b2efaab941731b95162b68d665fc349be97d28db6db6422570`<br>`.pt`: `a50fcc0650ae7fe103035caad423f8ff2870bd62f4ba576f450eb0c9f94d0f35` | **EVALUATED_OBSERVED** (`15,002` mẫu, `Acc=0.994067`, `Macro-F1=0.972996`, `Benign FPR=0.006560`, `checkpoint_frozen=True`, `model_signature` khớp 100%) |
| `A2_23F_S42` | `b2_baseline_a_23` | `42` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_a_23_s42_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** (chờ bàn giao `17/12/2026`) |
| `A2_23F_S43` | `b2_baseline_a_23` | `43` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_a_23_s43_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** |
| `A2_23F_S44` | `b2_baseline_a_23` | `44` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_a_23_s44_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** |
| `A2_22F_S42` | `b2_baseline_b_22` | `42` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_b_22_s42_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** |
| `A2_22F_S43` | `b2_baseline_b_22` | `43` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_b_22_s43_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** |
| `A2_22F_S44` | `b2_baseline_b_22` | `44` | `PENDING_A2_DELIVERY` | `results/w05_a2/mlp_b2_baseline_b_22_s44_test_predictions.npz` | — | **MISSING_A2_ARTIFACT** |

---

## 3. Tệp Đầu ra Đã Tạo & Checksum (`w05_a3/results/SHA256SUMS.txt`)

- `metrics_v1.csv` (`SHA-256: 8fecbd22cdb2f1753ebc79c2b270dd42304d51921ce5dc16d21007d5401bdd22`)
- `metrics_v1.json` (`SHA-256: 16f299e13f7891517bc970f3397230ea54ed2ec5255f21e5e79c6e0ca1b120ae`)
- `three_seed_summary.csv` (`SHA-256: 37e3013888301516e0a20156ba8cb59298ac4c08f95281131fd134dbed690b08`)
- `three_seed_summary.json` (`SHA-256: 6a6c43151cbba7011c024af49d8b5206d04085215b634f65d6964e3cd7b42b36`)
- `ablation_23f_vs_22f_summary.json` (`SHA-256: 2d2c38f39117f4174571f5e9c3c28cecc05007850f7d509b4c3bcd2772208e0f`)
- `confusion_matrix/a2_w04_18f_s42_real_100k_confusion_matrix.{csv,json}`
- `figures/a2_w04_18f_s42_real_100k_cm_{counts,normalized}.png`
- `test_results.txt` (`15 passed in 5.90s`)
