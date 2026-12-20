"""W06: sinh log FL GIẢ (mock=1) đúng schema để B2/B3 thử bộ tổng hợp/biểu đồ trước khi có số thật.
Dữ liệu TỔNG HỢP, không phải kết quả thí nghiệm. python scripts/w06_make_mock_logs.py OUT_ROOT"""
import json, sys
from pathlib import Path
import numpy as np
from src.w06.fl_log import RunLogger
CLS = ["normal", "dos", "fuzzy", "gear", "rpm"]
out = Path(sys.argv[1]); rng = np.random.default_rng(0)
exp = json.loads(Path("results/client_stats/v1/expected_num_samples.json").read_text())
for scen, pref, gap in (("iid_K5_seed42", "iid", 0.0), ("label_K5_a0.5_nsiid_seed42", "label", 0.04), ("label_K5_a0.1_nsiid_seed42", "label", 0.09)):
    lg = RunLogger(out / scen, scen, mock=True); lg.write_json("run_config.json", {"args": {"init": "checkpoint"}, "smoke": False, "mock": True})
    n = exp[scen]; tot = sum(n.values())
    for r in range(0, 11):
        f1 = 0.80 + (0.12 - gap) * (1 - np.exp(-r / 3)) + rng.normal(0, .004) if r else 0.80
        row = dict(round=r, status="initial" if r == 0 else "completed", accepted_clients="" if r == 0 else 5, required_clients=2, total_samples="" if r == 0 else tot,
                   global_model_hash=f"mock{r:03d}", val_loss=round(0.5 - 0.03 * r, 4), val_accuracy=round(0.96 + 0.003 * r, 4), val_macro_f1=round(f1, 4),
                   val_macro_recall=round(f1 - .01, 4), val_attack_recall=round(f1 + .02, 4), val_false_positive_rate=round(0.02 - .001 * r, 4),
                   **{f"val_f1_{c}": round(min(.999, f1 + (0.1 if c == "normal" else rng.normal(0, .03))), 4) for c in CLS}, round_seconds=0)
        lg.round(**row); lg.confusion(r, np.eye(5, dtype=int) * 10, CLS)
        if r:
            for i, (cid, nk) in enumerate(n.items()):
                lg.client(round=r, client_id=cid, client_index=i, partition_size=nk, num_samples=nk, weight_fraction=round(nk / tot, 6), train_loss=round(0.4 * np.exp(-r / 4) + rng.normal(0, .01) + i * gap / 5, 4),
                          accepted=1, c3_payload_bytes=0, weights_sha256="mock", fit_seconds=0, seed=42 + 1000 * (r - 1) + i)
print("mock logs ->", out)
