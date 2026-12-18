"""SGOD-P2-W04-A4 CLI: Audit A2 MLPBaseline checkpoint, direct probes, and prediction reliability."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from src.w04_a4.audit import ORDER, predict_checked, reliability


def run_a4_audit(a2_root: Path, output_dir: Path) -> dict[str, object]:
    """Verify A2 real checkpoint, probe direct model guards, and compute reliability metrics."""
    a2 = a2_root.resolve()
    if str(a2) not in sys.path:
        sys.path.insert(0, str(a2))

    from models.w04_a2.mlp_baseline import verify_checkpoint

    ckpt_path = a2 / "checkpoints" / "w04_a2" / "mlp_hcrl_frame_18_real_100k.pt"
    model, meta = verify_checkpoint(ckpt_path, require_frozen=True, verify_sha256=True)

    x_valid = torch.zeros(3, 18, dtype=torch.float32)
    y_valid = torch.tensor([0, 1, 4], dtype=torch.int64)
    probs_1 = predict_checked(model, x_valid, y_valid, ORDER, "raw_11bit")
    probs_2 = predict_checked(model, x_valid, y_valid, ORDER, "raw_11bit")
    repeat_exact = bool(torch.equal(probs_1, probs_2))

    probes: dict[str, str] = {}
    probe_inputs: list[tuple[str, torch.Tensor]] = [
        ("nan", x_valid.clone()),
        ("inf", x_valid.clone()),
        ("range_dlc_9", x_valid.clone()),
        ("dlc_mask_mismatch", x_valid.clone()),
        ("float64", x_valid.double()),
        ("empty_batch", x_valid[:0]),
        ("wrong_feature_dim", x_valid[:, :17]),
    ]
    probe_inputs[0][1][0, 0] = float("nan")
    probe_inputs[1][1][0, 0] = float("inf")
    probe_inputs[2][1][0, 1] = 9.0
    probe_inputs[3][1][0, 1] = 4.0  # dlc=4 while payload_mask_0..3 remain 0

    for name, xx in probe_inputs:
        try:
            model(xx)
            probes[name] = "ACCEPTED"
        except (ValueError, TypeError, RuntimeError):
            probes[name] = "REJECTED"

    npz_path = a2 / "results" / "w04_a2" / "real_hcrl_100k_test_predictions.npz"
    with np.load(npz_path, allow_pickle=False) as data:
        rel = reliability(data["y_true"], data["y_pred"], data["y_prob"])

    result: dict[str, object] = {
        "task": "SGOD-P2-W04-A4",
        "version": "1.0.0",
        "owner": "A4 (Nguyen Quoc Viet)",
        "checkpoint_verified": True,
        "checkpoint_sha256": meta["checkpoint_sha256"],
        "model_signature": meta["model_signature"],
        "synthetic_repeat_exact": repeat_exact,
        "direct_model_probes": probes,
        "scaler_policy": meta["scaler_policy"],
        "prediction_origin": "A2 supplied REAL 100k predictions; not independently inferred",
        "reliability": rel,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(result, indent=2) + "\n"
    (output_dir / "audit.json").write_text(json_text, encoding="utf-8", newline="\n")
    log_lines = [
        "SGOD-P2-W04-A4 Audit Log (v1.0.0)",
        f"checkpoint_verified: True | sha256={meta['checkpoint_sha256']}",
        f"synthetic_repeat_exact: {repeat_exact}",
        f"direct_model_probes: {json.dumps(probes)}",
        (
            f"reliability: n={rel['n']} acc={rel['accuracy']:.6f} errors={rel['errors']} "
            f"ece_10={rel['ece_10']:.6f} brier={rel['brier']:.6f} hi_conf_errors={rel['high_confidence_errors']}"
        ),
    ]
    (output_dir / "audit_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8", newline="\n")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W04-A4 edge & reliability audit.")
    parser.add_argument(
        "a2_root",
        type=Path,
        nargs="?",
        default=_PKG_ROOT,
        help="Path to SGOD_P2_W04_A2 (or repo root containing models/w04_a2 and checkpoints/w04_a2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_PKG_ROOT / "results" / "w04_a4",
        help="Output directory for audit.json and audit_log.txt.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    res = run_a4_audit(args.a2_root, args.output_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
