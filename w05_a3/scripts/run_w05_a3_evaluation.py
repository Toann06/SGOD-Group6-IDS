"""Reproducible CLI runner for SGOD-P2-W5-A3 Metrics v1, 3-Seed, & CAN-ID Ablation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

_W05_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _W05_ROOT.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from w05_a3.src.can_id_ablation import run_can_id_ablation
from w05_a3.src.phase2_evaluator import Phase2Evaluator, sha256_file


def run_all(
    *,
    repo_root: Path = _REPO_ROOT,
    results_dir: Path | None = None,
    generate_figures: bool = True,
) -> dict[str, Any]:
    """Execute W05-A3 evaluation pipeline and write all result artifacts."""
    out_dir = results_dir or (repo_root / "w05_a3" / "results")
    cm_dir = out_dir / "confusion_matrix"
    fig_dir = (out_dir / "figures") if generate_figures else None

    evaluator = Phase2Evaluator(checkpoint_frozen=True, require_comparable=True)
    report = evaluator.evaluate_deliverable_manifest(
        eval_config_path=repo_root / "w05_a3" / "config" / "evaluation_config.json",
        repo_root=repo_root,
        cm_dir=cm_dir,
        figures_dir=fig_dir,
    )
    bundle = evaluator.export_metrics_v1_bundle(report, results_dir=out_dir)

    runs_by_profile_seed = {(r["model_profile"], r["seed"]): r for r in report.get("runs", [])}
    ablation_per_seed: list[dict[str, Any]] = []
    for seed in (42, 43, 44):
        ra = runs_by_profile_seed.get(("b2_baseline_a_23", seed))
        rb = runs_by_profile_seed.get(("b2_baseline_b_22", seed))
        ab_res = asdict(run_can_id_ablation(evaluator=evaluator, baseline_a_run=ra, baseline_b_run=rb, repo_root=repo_root))
        ab_res["seed"] = seed
        ablation_per_seed.append(ab_res)

    ablation_summary = {
        "task_id": "P2-W5-A3",
        "overall_status": (
            "COMPARED"
            if all(item["status"] == "COMPARED" for item in ablation_per_seed)
            else "PARTIAL_WAITING_FOR_A2_CHECKPOINTS"
        ),
        "per_seed_ablation": ablation_per_seed,
        "compatibility_issues": ablation_per_seed[0]["compatibility_issues"] if ablation_per_seed else [],
    }
    ab_path = out_dir / "ablation_23f_vs_22f_summary.json"
    ab_path.write_text(json.dumps(ablation_summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Package handover index & SHA256SUMS for A4 (Yen Nhi) & Team Lead / Mentor.
    handover_dir = out_dir / "a4_handover"
    handover_dir.mkdir(parents=True, exist_ok=True)
    tracked_files = sorted(
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS.txt", "a4_handover_index.json")
    )
    sha_lines: list[str] = []
    manifest_entries: list[dict[str, Any]] = []
    for fp in tracked_files:
        rel = fp.relative_to(out_dir).as_posix()
        digest = sha256_file(fp)
        sha_lines.append(f"{digest}  {rel}")
        manifest_entries.append({"path": rel, "bytes": fp.stat().st_size, "sha256": digest})

    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8", newline="\n")
    handover_index = {
        "task_id": "P2-W5-A3",
        "sender_role": "A3",
        "receiver_role": "A4 (Yen Nhi) & Reviewer A2 / Team Lead",
        "overall_status": report["overall_status"],
        "evaluated_runs": [r["run_id"] for r in report.get("runs", [])],
        "missing_expected_a2_deliverables": [m["slot_id"] for m in report.get("missing_deliverables", [])],
        "artifacts": manifest_entries,
    }
    (handover_dir / "a4_handover_index.json").write_text(
        json.dumps(handover_index, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return {
        "overall_status": report["overall_status"],
        "evaluated_runs": len(report["runs"]),
        "missing_expected": len(report["missing_deliverables"]),
        "bundle": bundle,
        "ablation_path": str(ab_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SGOD-P2-W5-A3 Metrics v1 and CAN-ID Ablation pipeline.")
    parser.add_argument("--repo-root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    res = run_all(
        repo_root=args.repo_root,
        results_dir=args.results_dir,
        generate_figures=not args.no_figures,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
