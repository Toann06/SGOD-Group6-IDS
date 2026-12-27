"""W08-B1: dựng metadata model/client/round cho hash từ artifact FL, kiểm tra nhất quán, xuất JSON + log.
    python scripts/w08_b1_build_metadata.py --runs outputs/w06/docker_smoke outputs/w06/iid_K5_seed42_s42 ... [--out results/w08_b1]
Thoát 0 nếu mọi kiểm tra đạt."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.w08_b1.run_metadata import build_run_metadata, check_run_consistency, find_cross_run_collisions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--checkpoint-meta", default="checkpoints/w05_a2/mlp_b2_baseline_a_23_best.meta.json")
ap.add_argument("--manifest", default="results/w07_b1/partition_manifest.json")
ap.add_argument("--out", default="results/w08_b1")
ap.add_argument("--timestamp", default=None, help="ISO-8601 UTC cố định; mặc định là placeholder MOCK")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
ck = json.loads(Path(a.checkpoint_meta).read_text(encoding="utf-8"))
mf = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
kw = {"timestamp": a.timestamp} if a.timestamp else {}
docs, allok, lines = [], True, []
for r in a.runs:
    d = build_run_metadata(r, checkpoint_meta=ck, manifest=mf, **kw)
    docs.append(d)
    name = Path(r).name
    (out / f"metadata_{name}.json").write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines.append(f"== {r}  (task_id={d['_info']['task_id']}, {len(d['updates'])} update, {len(d['rounds'])} round)")
    for n, ok, det in check_run_consistency(d):
        allok &= ok
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {n}" + (f"  ({det})" if det else ""))
hits = find_cross_run_collisions(docs)
lines.append(f"== va chạm update_id/nonce giữa các run cùng task_id: {len(hits)}")
for h in hits[:3]:
    lines.append(f"   ví dụ: {h['update_id']} (nonce {h['nonce']}) xuất hiện ở {h['run_a']} và {h['run_b']} với trọng số khác nhau")
lines.append("(va chạm là PHÁT HIỆN cần xử lý ở B/C, không tính vào PASS/FAIL của nhất quán từng run)")
lines.append("KẾT QUẢ: " + ("TẤT CẢ ĐẠT" if allok else "CÓ LỖI"))
(out / "consistency_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sys.exit(0 if allok else 1)
