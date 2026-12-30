"""W07-B1: kiểm tra tái lập partition_manifest.json. Thoát 0 nếu mọi kiểm tra đạt, 1 nếu có lỗi.
    python scripts/w07_b1_verify.py [--manifest results/w07_b1/partition_manifest.json]
                                    [--partitions-dir data/partitions/v1]   # kiểm hash client_*.npy nếu có
                                    [--raw-dir /path/SGOD-B1-raw-data]       # kiểm SHA256SUMS raw nếu có
"""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd

CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", type=Path, default=Path("results/w07_b1/partition_manifest.json"))
ap.add_argument("--partitions-dir", type=Path, default=None); ap.add_argument("--raw-dir", type=Path, default=None)
a = ap.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
res = []
def chk(name, ok, detail=""):
    res.append(bool(ok)); print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

m = json.load(open(a.manifest, encoding="utf-8"))
chk("manifest có status chưa FROZEN hoặc FROZEN rõ ràng", "status" in m, m["status"][:60])
chk("config sha256 khớp file", sha(m["config"]["path"]) == m["config"]["sha256"])
chk("frames.csv sha256 khớp manifests W06", Path("results/w06_b1/manifests/c1_frames_csv.sha256").read_text().split()[0] == m["c1_frames_csv_sha256"])
ge = json.load(open("results/w06_b1/manifests/global_eval.json"))
chk("global val/test khớp manifests W06", all(ge[k]["sha256_X"] == m["global_eval"][k]["sha256_X"] and ge[k]["sha256_y"] == m["global_eval"][k]["sha256_y"] and ge[k]["rows"] == m["global_eval"][k]["rows"] for k in ("val", "test")),
    f"val={m['global_eval']['val']['rows']:,} test={m['global_eval']['test']['rows']:,}")
summ = pd.read_csv("results/client_stats/v1/client_summary.csv"); b2 = pd.read_csv("results/w06_b2/class_distribution_per_node.csv")
exp = json.load(open("results/client_stats/v1/expected_num_samples.json"))
totals = {}
for s, sc in m["scenarios"].items():
    nodes = sc["nodes"]; tot = sum(n["n_k"] for n in nodes)
    chk(f"{s}: K=5 node, đánh số 1..5", [n["node"] for n in nodes] == [1, 2, 3, 4, 5])
    chk(f"{s}: tổng n_k = total_train_rows = 9,777,415", tot == sc["total_train_rows"] == 9777415, f"{tot:,}")
    chk(f"{s}: trọng số FedAvg cộng ≈ 1", abs(sum(n["fedavg_weight"] for n in nodes) - 1) < 1e-5)
    chk(f"{s}: tổng 5 lớp mỗi node = n_k", all(sum(n["class_counts"].values()) == n["n_k"] for n in nodes))
    d = summ[summ.scenario == s].reset_index(drop=True)
    chk(f"{s}: khớp client_summary.csv (W05-B1)", all(int(d.loc[i, "n_k"]) == n["n_k"] and all(int(d.loc[i, c]) == n["class_counts"][c] for c in CLS) for i, n in enumerate(nodes)))
    bb = b2[b2.scenario == s].sort_values("client").reset_index(drop=True)
    chk(f"{s}: khớp class_distribution_per_node.csv (W06-B2, client 0-based)", all(int(bb.loc[i, "n_k"]) == n["n_k"] and all(int(bb.loc[i, c]) == n["class_counts"][c] for c in CLS) for i, n in enumerate(nodes)))
    chk(f"{s}: cờ verification W05-B1 đều đạt", sc["all_verification_passed"])
    pm = Path("results/partition/v1") / s
    chk(f"{s}: partition_map.json sha256 khớp", sha(pm / "partition_map.json") == sc["partition_map_sha256"])
    cs = dict(l.split()[::-1] for l in (pm / "checksums.sha256").read_text().splitlines())
    chk(f"{s}: checksums.sha256 (5 file client) khớp manifest", cs == sc["client_index_sha256"])
    if a.partitions_dir:
        base = a.partitions_dir / s
        chk(f"{s}: hash client_*.npy tính lại khớp manifest", all(sha(base / f) == h for f, h in sc["client_index_sha256"].items()), "đã tính lại từ file")
    totals.setdefault("cls", {})[s] = {c: sum(n["class_counts"][c] for n in nodes) for c in CLS}
    chk(f"{s}: khớp expected_num_samples.json (hợp đồng B3/C1)", s in exp and all(exp[s].get(n["client_id"]) == n["n_k"] for n in nodes))
cl = list(totals["cls"].values())
chk("tổng mẫu mỗi lớp giống nhau giữa các kịch bản", all(c == cl[0] for c in cl), str(cl[0]))
ids = [n["scenario_client_id"] for sc in m["scenarios"].values() for n in sc["nodes"]]
chk("scenario_client_id duy nhất", len(ids) == len(set(ids)), f"{len(ids)} id")
if a.raw_dir:
    lines = [l for l in (a.raw_dir / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if l and not l.startswith("#")]
    ok = all(sha(a.raw_dir / l.split()[-1]) == l.split()[0] for l in lines)
    chk("raw: SHA256SUMS khớp", ok, f"{len(lines)} file")
print(f"\n{sum(res)}/{len(res)} kiểm tra đạt"); sys.exit(0 if all(res) else 1)
