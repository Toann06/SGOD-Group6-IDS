#!/usr/bin/env python
"""W10-B1 CLI. Run from repo root; see docs/w10_b1/README_W10_B1.md."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.w10_b1.snapshot import (
    VERSION, build_plan, capture, verify, freeze, make_pair,
    check_pair, read_json, write_json,
)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--config", default="configs/w10/snapshot_config.json", help="repo-relative path")
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, help_text, scenario=False, data=False, snapshot=False, out=False):
        q = sub.add_parser(name, help=help_text)
        if scenario:
            q.add_argument("--scenario", required=True)
        if data:
            q.add_argument("--partition-root", type=Path, default=ROOT / "data/partitions/v1")
            q.add_argument("--export-root", type=Path, required=True)
        if snapshot:
            q.add_argument("--snapshot", type=Path, required=True)
        if out:
            q.add_argument("--out", type=Path, required=True)
        q.add_argument("--report", type=Path, help="optional LOCAL timing/status report, new file")
        return q

    command("plan", "reference plan only; not proof of dataset presence", scenario=True, out=True)
    command("capture", "validate actual files and create immutable manifest", scenario=True, data=True, out=True)
    command("verify", "recompute and match saved snapshot", data=True, snapshot=True)
    q = command("freeze", "copy verified data into a new offline directory", data=True, snapshot=True)
    q.add_argument("--dest", type=Path, required=True)
    q = command("pair", "generate paired run descriptors (does not run FL)", data=True, snapshot=True, out=True)
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--security-case", required=True, help="same scenario/attack schedule ID for both arms")
    q = command("check-pair", "check that two run descriptors differ only by verify mode")
    q.add_argument("--pair", type=Path, required=True)
    return p.parse_args(argv)


def git_revision(repo):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    a = parse(argv)
    start = time.perf_counter()
    report = {"version": VERSION, "command": a.command, "python": platform.python_version(),
              "numpy": np.__version__, "platform": platform.system(), "git_commit": git_revision(a.repo_root),
              "started_at_utc": datetime.now(timezone.utc).isoformat()}
    code = 0
    try:
        if a.command == "plan":
            obj = build_plan(a.repo_root, a.config, a.scenario)
            write_json(a.out, obj)
            report.update(status="REFERENCE_ONLY", reference_id=obj["reference_id"], scenario=a.scenario,
                          train_rows=obj["plan"]["train_rows"], data_verified=False)
        elif a.command == "check-pair":
            obj = read_json(a.pair)
            check_pair(obj)
            report.update(status="PAIR_INPUTS_MATCH", pair_id=obj["pair_id"], fl_executed=False)
        else:
            roots = (a.partition_root, a.export_root)
            if a.command == "capture":
                obj = capture(a.repo_root, a.config, a.scenario, *roots)
                write_json(a.out, obj)
                report["status"] = "CAPTURED"
            else:
                obj = read_json(a.snapshot)
                if a.command == "freeze":
                    freeze(obj, a.repo_root, a.config, *roots, a.dest)
                    report["status"] = "FROZEN_AND_VERIFIED"
                else:
                    verify(obj, a.repo_root, a.config, *roots)
                    if a.command == "pair":
                        pair = make_pair(obj, a.seed, a.security_case)
                        check_pair(pair)
                        write_json(a.out, pair)
                        report.update(status="PAIR_PLANNED", pair_id=pair["pair_id"], seed=a.seed,
                                      security_case=a.security_case, fl_executed=False)
                    else:
                        report["status"] = "VERIFIED"
            report.update(snapshot_id=obj["snapshot_id"], data_verified=True,
                          scenario=obj["body"]["reference"]["plan"]["scenario"],
                          data_bytes=obj["body"]["data_bytes"])
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        report.update(status="FAILED", error=str(exc))
        code = 3
    report["elapsed_seconds"] = round(time.perf_counter() - start, 6)
    print(f"{report['status']} | {a.command} | {report['elapsed_seconds']:.3f}s")
    for key in ("reference_id", "snapshot_id", "pair_id", "scenario", "train_rows", "data_bytes", "error"):
        if key in report:
            print(f"{key}: {report[key]}")
    if a.report:
        try:
            write_json(a.report, report)
        except OSError as exc:
            print(f"FAILED to save local report: {exc}", file=sys.stderr)
            return 3
    return code


if __name__ == "__main__":
    raise SystemExit(main())
