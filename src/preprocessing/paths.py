
"""Centralized paths for the B2 preprocessing module."""

import os
from pathlib import Path

# Repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw dataset directory
DATA_DIR = Path(
    os.environ.get(
        "SGOD_DATA_DIR",
        str(PROJECT_ROOT / "data" / "raw"),
    )
).expanduser().resolve()

# B2 sample dataset
SAMPLE_DIR = PROJECT_ROOT / "data" / "samples" / "b2"
SAMPLE_FILE = SAMPLE_DIR / "sample_10.csv"

# Audit and validation results
RESULTS_DIR = PROJECT_ROOT / "results" / "preprocessing"
AUDIT_DIR = RESULTS_DIR / "audits"
VALIDATION_DIR = RESULTS_DIR / "validation"

# Documentation and reports
DOCS_DIR = PROJECT_ROOT / "docs" / "preprocessing"
REPORTS_DIR = PROJECT_ROOT / "reports" / "b2"
