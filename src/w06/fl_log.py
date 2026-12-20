"""W06: schema log FL dùng chung cho B2 và B3 (để bảng/biểu đồ của hai task ghép được với nhau).

<out_dir>/run_config.json            tham số chạy + môi trường + hash dữ liệu/checkpoint
<out_dir>/round_metrics.csv          1 dòng / round (round 0 = checkpoint khởi tạo, chưa train FL)
<out_dir>/client_round_metrics.csv   1 dòng / (round, client)
<out_dir>/confusion/round_XXX.json   ma trận nhầm lẫn global val
<out_dir>/final_test.json            (tuỳ chọn) test toàn cục, chỉ ghi 1 lần ở cuối
"""
from __future__ import annotations
import csv, json
from pathlib import Path

ROUND_COLUMNS = ["scenario", "round", "status", "accepted_clients", "required_clients", "total_samples",
                 "global_model_hash", "val_loss", "val_accuracy", "val_macro_f1", "val_macro_recall",
                 "val_attack_recall", "val_false_positive_rate",
                 "val_f1_normal", "val_f1_dos", "val_f1_fuzzy", "val_f1_gear", "val_f1_rpm",
                 "round_seconds", "mock"]
CLIENT_COLUMNS = ["scenario", "round", "client_id", "client_index", "partition_size", "num_samples",
                  "weight_fraction", "train_loss", "accepted", "c3_payload_bytes", "weights_sha256",
                  "fit_seconds", "seed", "local_val_macro_f1", "local_val_attack_recall", "mock"]


class RunLogger:
    def __init__(self, out_dir, scenario: str, mock: bool = False):
        self.dir = Path(out_dir); (self.dir / "confusion").mkdir(parents=True, exist_ok=True)
        self.scenario, self.mock = scenario, bool(mock)
        self._init("round_metrics.csv", ROUND_COLUMNS); self._init("client_round_metrics.csv", CLIENT_COLUMNS)

    def _init(self, name, cols):
        p = self.dir / name
        if not p.exists():
            with p.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerow(cols)

    def _append(self, name, cols, row):
        row = {"scenario": self.scenario, "mock": int(self.mock), **row}
        extra = set(row) - set(cols)
        if extra:
            raise KeyError(f"cột lạ trong log: {sorted(extra)}")
        with (self.dir / name).open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=cols, restval="", lineterminator="\n").writerow(row)

    def round(self, **row): self._append("round_metrics.csv", ROUND_COLUMNS, row)
    def client(self, **row): self._append("client_round_metrics.csv", CLIENT_COLUMNS, row)

    def confusion(self, rnd: int, cm, classes):
        (self.dir / "confusion" / f"round_{rnd:03d}.json").write_text(
            json.dumps({"round": rnd, "classes": list(classes), "matrix": [[int(v) for v in r] for r in cm]}) + "\n")

    def write_json(self, name, obj): (self.dir / name).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
