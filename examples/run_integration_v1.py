"""Integration runner verifying A2 Schema 1.0.0 against B1 fixture outputs and B2 contracts.

IMPORTANT HONESTY BOUNDARY:
- Raw HCRL Car-Hacking files (17.55M rows) are NOT stored in this workspace.
- Part 1 reads B1's real 12-row normalized fixture CSVs (`outputs/preprocess_fixture/*.normalized.csv`)
  to verify schema compatibility, hex decoding, provenance auditing, and streaming chunks.
- Part 2 verifies the end-to-end Schema 1.0.0 pipeline (`run_integrated_v1_pipeline`) and
  leakage auditor on synthetic B1/B2-contract CAN streams.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.a2_input_spec.adapter import adapt_normalized_to_features, stream_normalized_csv
from src.a2_input_spec.feature_config import NORMALIZED_COLUMNS_18
from src.a2_input_spec.preprocessing import run_integrated_v1_pipeline
from src.a2_input_spec.schema import validate_normalized_input_dataframe


def check_b1_fixture_normalized_outputs() -> dict:
    b1_fix_dir = (
        ROOT.parent
        / "SGOD-P1-W02-B1"
        / "SGOD-P1-W02-B1"
        / "outputs"
        / "preprocess_fixture"
    )
    if not b1_fix_dir.is_dir():
        return {"status": "SKIPPED_NO_B1_FIXTURE_DIR", "path": str(b1_fix_dir)}

    csv_paths = sorted(b1_fix_dir.glob("*.normalized.csv"))
    dfs = [pd.read_csv(p, dtype=str, keep_default_na=True) for p in csv_paths]
    merged = pd.concat(dfs, ignore_index=True)
    report = validate_normalized_input_dataframe(merged, require_label=True)
    adapted, _ = adapt_normalized_to_features(
        merged, include_can_id=True, include_temporal=True, payload_encoding="hex"
    )

    # Verify streaming on one B1 fixture file matches chunked behavior
    streamed = list(
        stream_normalized_csv(
            csv_paths[0],
            chunksize=2,
            include_can_id=True,
            include_temporal=True,
            payload_encoding="hex",
        )
    )
    return {
        "status": "VERIFIED_ON_B1_FIXTURE_ONLY_12_ROWS",
        "files": [p.name for p in csv_paths],
        "rows_validated": report.row_count,
        "provenance_counts": adapted.report.provenance_counts,
        "payload_encoding_config": adapted.report.payload_encoding_config,
        "payload_encoding_detected": adapted.report.payload_encoding_detected,
        "streaming_chunks_on_first_file": len(streamed),
    }


def main() -> None:
    print("=== SGOD A2 Schema 1.0.0 Integration Check ===")
    b1_res = check_b1_fixture_normalized_outputs()
    print("[Part 1 - B1 Fixture Normalized CSV Check]:")
    print(json.dumps(b1_res, indent=2))

    # Synthetic multi-source stream strictly matching B1 18-col format (for full split+scaler+audit run)
    rows = []
    for fname, atk_type in (("DoS_dataset.csv", "dos"), ("Fuzzy_dataset.csv", "fuzzy")):
        for i in range(40):
            is_atk = 10 <= i < 20
            dlc = 8 if is_atk else 5
            row = {
                "timestamp": f"{1478198000.0 + i * 0.005:.6f}",
                "can_id": "0000" if (is_atk and atk_type == "dos") else "0130",
                "dlc": dlc,
                "flag_raw": "T" if is_atk else "R",
                "label": 1 if is_atk else 0,
                "attack_type": atk_type if is_atk else "normal",
                "source_file": fname,
                "source_line": i + 1,
                "label_provenance": "observed_flag",
                "segment_id": 0,
            }
            for b in range(8):
                row[f"data_{b}"] = "fe" if (b < dlc and is_atk) else ("10" if b < dlc else "")
            rows.append(row)
    df_synth = pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS_18))

    res = run_integrated_v1_pipeline(
        df_synth,
        feature_profile="b2_baseline_b_22",
        task_mode="binary",
        split_policy="purged_temporal",
        shared_tail_policy="exclude",
        payload_encoding="hex",
    )
    print("\n[Part 2 - Synthetic Schema 1.0.0 End-to-End Pipeline Check]:")
    print(json.dumps(res.to_summary_dict(), indent=2))


if __name__ == "__main__":
    main()
