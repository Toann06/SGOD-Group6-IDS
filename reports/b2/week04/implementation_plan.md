# Implementation Plan — SGOD-P2-W04-B2

## 1. Module Architecture (`src/federated/`)

To align with existing `src/preprocessing/` and `src/data_validation/` conventions without creating parallel architectures:

1. `src/federated/contracts.py`:
   - `ValidationStatus` enum/constants: `PASS`, `FAIL`, `WARNING`, `NOT_VERIFIABLE`, `NOT_APPLICABLE`.
   - `PartitionContract`: configurable rules (`expected_dataset_version`, `expected_schema_version`, `allow_cross_client_overlap`, `require_full_train_coverage`, `min_clients`, `allowed_labels`, `allowed_attack_types`).
   - `MembershipEvidence`: explicit sets of canonical observation identities `(source_file, source_line)` for `train`, `val`, `test`, `purged`, `excluded_shared_tail`, plus `is_complete` flag and provenance metadata.
   - `DataAdapter`: loads partitions and membership evidence from dicts, DataFrames, JSON, or CSV without loading raw HCRL datasets into RAM.
2. `src/federated/partition_validator.py`:
   - Implements all 18 required structural, identity, leakage, metadata, and accounting checks.
   - Never uses payload hash alone as leakage evidence; never uses local row index as global observation identity.
   - Returns `NOT_VERIFIABLE` when membership evidence is missing or incomplete (never `PASS` by default).
3. `src/federated/partition_leakage_audit.py`:
   - Orchestrates partition validation + leakage audit report generation (`partition_audit.json`, `leakage_audit.json`, `partition_validation_report.md`) with provenance, verification scope, and exit codes.
4. `src/federated/client_distribution.py`:
   - Computes per-client and aggregate statistics: total samples, normal/attack counts & ratios, attack-type distribution, unknown/missing labels, missing classes, client contribution ratio, class imbalance metrics (e.g., majority/minority ratio, Gini/entropy — informational only, no hardcoded official threshold or IID/Non-IID verdict).
   - Exports `client_distribution.json`, `client_distribution.csv`, Markdown summary, and zero-dependency SVG charts (`class_distribution.svg`, `sample_count_per_client.svg`) explicitly labeled `MOCK` or `REAL`.
5. `src/federated/mock_fixtures.py`:
   - Deterministic, seeded (`seed=42`) synthetic mock data generator using canonical `(source_file, source_line)` observation identities, producing clean and adversarial edge-case fixtures.
6. `src/federated/cli.py`:
   - CLI entry point (`python -m src.federated.cli`) with `--help`, documented exit codes (`0`=PASS/WARNING, `1`=FAIL, `2`=NOT_VERIFIABLE, `3`=INPUT/CONFIG_ERROR), `--mode mock|real`, and output directory options.

## 2. Testing Plan (`tests/federated/`)

- `test_partition_validator.py`: all 18 validation checks + 28+ edge cases (including same-payload-different-identity, same-identity-different-label, allowed overlap, missing evidence with no overlap -> `NOT_VERIFIABLE`, malformed inputs).
- `test_client_distribution.py`: stats accuracy, unknown/missing labels, single-class client, JSON/CSV/SVG outputs, `MOCK`/`REAL` labeling.
- `test_mock_reproducibility.py`: deterministic mock fixture generation across runs.
- `test_cli_and_integration.py`: end-to-end CLI execution, `--help`, exit codes, JSON/CSV schema consistency.
