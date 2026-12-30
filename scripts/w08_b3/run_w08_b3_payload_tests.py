"""CLI script to generate intact/tampered client payloads and run W08-B3 hash audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.w08_b3.payload_samples import (  # noqa: E402
    build_base_client_envelope,
    create_payload_scenarios,
    verify_client_payload_sample,
)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run SGOD-P3-W08-B3 client payload & hash verification audit.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "w05_a2" / "mlp_b2_baseline_a_23_best.pt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "outputs" / "w08_b3" / "payload_audit_report.json",
    )
    args = p.parse_args(argv)

    base_env, reg_keys = build_base_client_envelope(args.checkpoint)
    scenarios = create_payload_scenarios(base_env, reg_keys)

    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint.name),
        "task_id": base_env["task_id"],
        "client_id": base_env["client_id"],
        "round_id": base_env["round_id"],
        "scenarios": {},
    }

    for name, item in scenarios.items():
        res = verify_client_payload_sample(
            item["envelope"],
            reg_keys,
            expected_metadata_hash=item["expected_metadata_hash"],
            expected_payload_sha256=item["expected_payload_sha256"],
        )
        res["poisoned_payload"] = item["poisoned_payload"]
        report["scenarios"][name] = res
        print(f"[{name:20s}] valid={str(res['valid']):5s} reason={res['reason']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved W08-B3 audit report -> {args.out}")


if __name__ == "__main__":
    main()
