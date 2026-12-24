from __future__ import annotations

import json
from pathlib import Path

from scripts.w05_c3.run_roundtrip_audit import ROOT, run


def test_w05_checkpoint_weights_roundtrip_across_multiple_fl_rounds(tmp_path: Path) -> None:
    checkpoint = ROOT / "checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt"
    output = tmp_path / "round_audit.json"

    report = run(checkpoint, output, rounds=3)

    assert report["rounds"] == 3
    assert report["checkpoint_training_origin"] == "REAL"
    assert report["checksums_consistent_within_each_round"] is True
    assert report["all_client_update_checksums_verified"] is True
    assert len(report["round_log"]) == 3
    assert all(row["roundtrip_exact"] for row in report["round_log"])
    assert all(row["round_status"] == "completed" for row in report["round_log"])
    assert all(len(row["client_update_transport"]) == 2 for row in report["round_log"])
    assert json.loads(output.read_text(encoding="utf-8")) == report
