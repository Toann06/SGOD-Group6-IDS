
#!/usr/bin/env python3

import argparse
import hashlib
import json
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT = (
    ROOT / "results" / "c3" / "week03"
)


def calculate_hash(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--hash",
        action="append",
        default=[],
        dest="extra_hashes",
    )

    args = parser.parse_args()

    output_dir = args.output_dir

    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/unit/data_validation",
        "-v",
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    test_log = (
        f"Started UTC: {started_at}\n"
        f"Command: {' '.join(command)}\n"
        f"Exit code: {result.returncode}\n\n"
        f"--- STDOUT ---\n"
        f"{result.stdout}\n"
        f"--- STDERR ---\n"
        f"{result.stderr}\n"
    )

    (
        output_dir / "test_results.txt"
    ).write_text(
        test_log,
        encoding="utf-8",
    )

    artifact_paths = [
        ROOT / "src/preprocessing/pipeline.py",
        ROOT / "src/preprocessing/feature_extraction.py",
        ROOT / "src/preprocessing/segment_utils.py",
        ROOT / "docs/preprocessing/schema_v1.md",
        ROOT / "docs/preprocessing/preprocessing_spec_v1.md",
    ]

    for item in args.extra_hashes:
        path = Path(item)

        if not path.is_absolute():
            path = ROOT / path

        artifact_paths.append(path)

    artifacts = []

    for path in artifact_paths:
        if not path.is_file():
            continue

        artifacts.append({
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": calculate_hash(path),
        })

    hash_manifest = {
        "algorithm": "SHA-256",
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "note": (
            "SHA-256 verifies byte-level identity only. "
            "It does not prove correctness or provenance."
        ),
        "artifacts": artifacts,
    }

    (
        output_dir / "artifact_hashes.json"
    ).write_text(
        json.dumps(
            hash_manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "task": "SGOD-P1-W03-C3",
        "suite": "tests/unit/data_validation",
        "started_at_utc": started_at,
        "pytest_exit_code": result.returncode,
        "status": (
            "PASS"
            if result.returncode == 0
            else "FAIL"
        ),
        "test_log": "test_results.txt",
        "hash_manifest": "artifact_hashes.json",
        "limitations": [
            "Tests use synthetic data.",
            "Full HCRL preprocessing is not performed.",
            "Failures require B2/A4 review.",
            "Only existing files are hashed.",
        ],
    }

    (
        output_dir / "acceptance_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
