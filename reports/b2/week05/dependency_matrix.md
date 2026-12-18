# Dependency Matrix — SGOD-P2-W05-B2 (Phase 1B)

**Last Updated:** 2026-12-10

| Dependency / Artifact | Source / Owner | Status | Location / Reference | Notes |
|---|---|---|---|---|
| Dedicated W05 venv (`.venv-w05`) | B2 | `AVAILABLE_VERIFIED` | `D:\SGOD\SGOD-B2\.venv-w05` | Python `3.10.11`, `torch==2.6.0+cpu`, `pip check` PASS |
| Existing W04 venv (`.venv`) | B2 | `PRESERVED` | `D:\SGOD\SGOD-B2\.venv` | Untouched |
| Raw HCRL 5 files | Dataset | `AVAILABLE_LOCALLY` | `D:\SGOD\SGOD-B2\` | SHA-256 verified against `dataset_manifest.json` |
| B1 `index.npz` + core-3 partitions | B1 (W04) | `AVAILABLE_LOCALLY` | `D:\SGOD\SGOD-B2\inputs\week04\b1\` | `17,558,346` index rows; `9,777,415` train rows (`K=5`, `seed=42`) |
| W04-B2 packed validation engine | B2 (W04) | `MERGED_IN_MAIN` | `src/federated/` | `47/47` federated, `244/244` regression PASS |
| A1 contracts (`fl_contract`, `model_interface`) | A1 (W04) | `MERGED_IN_MAIN` | `docs/fl_contract.md`, `docs/model_interface.md` | Draft `v1.0.2`; open decisions `PENDING_MENTOR` |
| A2 `MLPBaseline` & 100k checkpoint | A2 (W04) | `MERGED_IN_MAIN` (Python 3.11+ `UTC` issue on 3.10) | `models/w04_a2/`, `checkpoints/w04_a2/` | Provisional baseline; official **17/12** A→B milestone pending |
| A3 `experiment_config.json` (`v1.0-locked`) | A3 (W04) | `MERGED_IN_MAIN` (Python 3.11+ `UTC` issue in `eval_cfg0_vs_cfga.py`) | `configs/w04_a3/`, `training/w04_a3/` | Config compatible; eval script uses `datetime.UTC` |
| A4 edge guardrails | A4 (W04) | `MERGED_IN_MAIN` | `src/w04_a4/` | `30/30` tests PASS on `.venv-w05` |
| C1 W3/W4 pipeline & dataloader | C1 | `MERGED_IN_MAIN` | `src/c1_cleaner.py`, `src/w3_c1.py`, `src/dataloader.py` | `111/111` fixture tests PASS; full 17.56M export missing locally; `1-based` `source_line` |
| C2 W3 loader & W4 FL server | C2 | `MERGED_IN_MAIN` | `src/w3_loader.py`, `src/fl/` | `53/53` fixture tests PASS; `test_fl_server.py` blocked by A2 `datetime.UTC` |
| B3 Flower client prototype | B3 (W04) | `MERGED_IN_MAIN` | `src/w04_b3/` | NumPy linear demo (`d=18, C=2`); Flower optional |
| B1 W05 client train stats | B1 (W05) | `AVAILABLE_ON_REMOTE_BRANCH` | `origin/feature/P2-W05-B1-client-stats` (`d2fe75f`) | Not merged in `main`; not cherry-picked |
| Remaining 5 B1 Dirichlet scenarios | B1 | `MISSING` | — | Not in `B1_for_B2_clients_core3.zip` |
| `flwr` package | C4 / B3 / C2 | `MISSING` (Deferred) | — | Deferred to `19/12` B+C integration milestone |
| `DEC-002..009`, `D-02`, `D-05` | Mentor / Team | `PENDING_CONFIRMATION` | — | Parameterize W05-B2 code without unilateral resolution |
