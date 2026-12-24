#!/usr/bin/env bash
# Xác nhận Docker W06 (chạy ở gốc repo trên máy có Docker). Dùng bộ dữ liệu THU NHỎ trong gói (W06_scaled_subsample_data.zip).
#   EXPORT_ROOT=/abs/path/scaled_data bash scripts/w06_docker_smoke.sh
# Đạt khi in "DOCKER SMOKE OK": round 0..3 đúng thứ tự, status completed, và macro-F1 khớp số tham chiếu đo ngoài Docker
# (Python 3.11.18, torch 2.6.0 CPU): r0=0.9538 r1=0.9682 r2=0.9710 r3=0.9738 (dung sai 0.003, khác máy có thể lệch chữ số cuối).
set -euo pipefail
: "${EXPORT_ROOT:?đặt EXPORT_ROOT tới thư mục dữ liệu thu nhỏ (chứa iid_K5_seed42/ và global/val)}"
docker build -f infrastructure/Dockerfile.w06 -t sgod-w06-fl:1.0.0 .
rm -rf outputs/w06/docker_smoke
EXPORT_ROOT="$EXPORT_ROOT" docker compose -f infrastructure/compose.w06.yaml run --rm w06-fl \
  --scenario iid_K5_seed42 --checkpoint checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt \
  --scaled-subsample --rounds 3 --out-dir /out/docker_smoke
python3 - <<'PY'
import csv
rows = list(csv.DictReader(open("outputs/w06/docker_smoke/round_metrics.csv")))
ref = {0: .9538, 1: .9682, 2: .9710, 3: .9738}
assert [int(r["round"]) for r in rows] == [0, 1, 2, 3], "số round sai"
assert all(r["status"] in ("initial", "completed") for r in rows), "round lỗi"
for r in rows:
    d = abs(float(r["val_macro_f1"]) - ref[int(r["round"])]); assert d < .003, f"round {r['round']} lệch {d:.4f}"
print("DOCKER SMOKE OK")
PY
