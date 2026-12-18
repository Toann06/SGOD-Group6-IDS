
#!/usr/bin/env python3

import argparse
import hashlib
import json
import re
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUTPUT = ROOT / "results" / "c3" / "week03"

DEFAULT_ARTIFACTS = [
    "src/preprocessing/pipeline.py",
    "src/preprocessing/feature_extraction.py",
    "src/preprocessing/segment_utils.py",
    "docs/preprocessing/schema_v1.md",
    "docs/preprocessing/preprocessing_spec_v1.md",
    "results/preprocessing/audits/validation_summary.json",
]


def calculate_hash(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_utf8_lf(path: Path, content: str) -> None:
    """Write UTF-8 text without BOM and normalize line endings to LF."""

    normalized_content = (
        content.replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(normalized_content.encode("utf-8"))


def resolve_project_path(value: str) -> Path:
    """Resolve a path and ensure it stays inside the project root."""

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    path = path.resolve()

    try:
        path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError(
            f"Artifact must be inside project root: {value}"
        ) from exc

    return path


def redact_machine_paths(output: str) -> str:
    """Remove known machine-specific paths from pytest output."""

    output = output.replace(
        str(ROOT),
        ".",
    )

    executable = Path(sys.executable).resolve()

    output = output.replace(
        str(executable.parent),
        "<PYTHON_ENV>",
    )

    output = output.replace(
        str(executable),
        "python",
    )

    # Redact remaining absolute Windows paths.
    output = re.sub(
        r"(?i)[A-Z]:\\[^\s\"']+",
        "<LOCAL_PATH>",
        output,
    )

    return output


def find_remaining_absolute_paths(output: str) -> list[str]:
    """Find common absolute Windows and Unix paths in output."""

    patterns = [
        r"(?i)[A-Z]:\\[^\s\"']+",
        r"(?<![\w.])/(?:home|Users|mnt|workspace|tmp)/[^\s\"']+",
    ]

    matches = []

    for pattern in patterns:
        matches.extend(re.findall(pattern, output))

    return matches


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
        help="Additional project-relative artifact to hash.",
    )

    args = parser.parse_args()

    output_dir = args.output_dir

    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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
        encoding="utf-8",
        errors="replace",
    )

    safe_command = (
        "python -m pytest tests/unit/data_validation -v"
    )

    test_output = (
        result.stdout + "\n" + result.stderr
    )

    test_output = redact_machine_paths(test_output)

    remaining_paths = find_remaining_absolute_paths(
        test_output
    )

    if remaining_paths:
        raise RuntimeError(
            "Machine-specific paths remain in pytest output. "
            "Review the output before publishing the test log."
        )

    test_log = (
        f"Started UTC: {started_at}\n"
        f"Command: {safe_command}\n"
        f"Exit code: {result.returncode}\n\n"
        f"--- PYTEST OUTPUT ---\n"
        f"{test_output.rstrip()}\n"
    )

    write_utf8_lf(
        output_dir / "test_results.txt",
        test_log,
    )

    artifact_paths = [
        resolve_project_path(item)
        for item in DEFAULT_ARTIFACTS
    ]

    for item in args.extra_hashes:
        artifact_paths.append(
            resolve_project_path(item)
        )

    # Remove duplicate paths while preserving order.
    artifact_paths = list(dict.fromkeys(artifact_paths))

    missing_artifacts = [
        path.relative_to(ROOT).as_posix()
        for path in artifact_paths
        if not path.is_file()
    ]

    artifacts = []

    for path in artifact_paths:
        if not path.is_file():
            continue

        artifacts.append({
            "path": path.relative_to(ROOT).as_posix(),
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

    write_utf8_lf(
        output_dir / "artifact_hashes.json",
        json.dumps(
            hash_manifest,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
    )

    limitations = [
        "Tests use synthetic data.",
        "Full HCRL dataset preprocessing (~17.55 million rows) is not performed.",
        "Failures require B2/A4 review.",
        "Only existing files are hashed.",
    ]

    if missing_artifacts:
        limitations.append(
            "Some expected artifacts are missing."
        )

    summary = {
        "task": "SGOD-P1-W03-C3",
        "suite": "tests/unit/data_validation",
        "started_at_utc": started_at,
        "pytest_exit_code": result.returncode,
        "status": (
            "PASS"
            if result.returncode == 0 and not missing_artifacts
            else "FAIL"
        ),
        "test_log": "test_results.txt",
        "hash_manifest": "artifact_hashes.json",
        "artifact_count": len(artifacts),
        "missing_artifacts": missing_artifacts,
        "limitations": limitations,
    }

    write_utf8_lf(
        output_dir / "acceptance_summary.json",
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    return (
        result.returncode
        if result.returncode != 0
        else 1 if missing_artifacts
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
