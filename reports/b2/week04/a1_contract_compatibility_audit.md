# A1 Contract Compatibility Audit — SGOD-P2-W04-B2

**Audit Date:** 2026-12-10<br>
**Inspected Remote Branch (Read-Only):** `origin/feature/P2-W04-A1-model-interface-and-fl-contract` (`91b85d20076b25865b7c94a607294e45b1d4bc5b`, unmerged)<br>
**Documents Audited:**
- `docs/fl_contract.md` (`v1.0.2-draft-aligned`)
- `docs/model_interface.md` (`v1.0-draft-aligned`)
- `reports/a1/week04/A1_CROSS_TEAM_ALIGNMENT.md` (`v1.0.2`)
- `reports/a1/week04/A1_FINAL_AUDIT.md`

> [!NOTE]
> `origin/feature/P2-W04-A1-model-interface-and-fl-contract` (`91b85d2`) is an **unmerged** branch with `READY_FOR_REVIEW_WITH_OPEN_DECISIONS`. Nothing in this audit treats draft A1 specifications as formally approved team/mentor decisions.

---

## 1. Compatibility Matrix (W04-B2 vs. A1 Contract `v1.0.2`)

| Area | A1 Contract (`91b85d2`) | W04-B2 Implementation & Artifacts | Classification | Notes |
|---|---|---|---|---|
| **Client Definition & Client ID** | `client_id` string; `K = 3..5` (`PENDING_MENTOR` `DEC-004`); notes B1 W04 `K=5`, `seed=42` | `PV01`/`PV02` validate non-empty unique `client_id` strings; verified B1 `K=5` core-3 | **COMPATIBLE** (`DEC-004` **PENDING_CONFIRMATION**) | Neither side hardcodes `K=5` as final mentor decision. |
| **Partition Membership & Boundaries** | Raw Data Boundary (`TB-1..TB-3`): raw CAN & local tensors stay at `B3 Flower Client`; no test/val leakage; `checkpoint_frozen=True` on test | `PV04`–`PV08`, `PV11`, `PV12`, `PV19` enforce train-only membership and zero val/test/purged/excluded leakage | **COMPATIBLE** | Verified `0/0/0/0` leakage on 3 core B1 scenarios. |
| **Binary & Multiclass Labels** | Supports `binary` (`C=2`) and `multiclass` (`C=5`, `["normal","dos","fuzzy","gear","rpm"]`); Non-IID clients keep `C=5` output head | `client_distribution.py` & `packed_validator.py` report both binary `0/1` and 5-class `attack_type` + `missing_classes` | **COMPATIBLE** (`DEC-003` **PENDING_CONFIRMATION**) | `DEC-003` remains `PENDING_MENTOR`. |
| **Feature Schema (`Baseline A / B / 18f`)** | Parameterized `F in {18, 22, 23}` (`hcrl_frame_18`, `b2_baseline_a_23`, `b2_baseline_b_22`) | Partition validation operates on `(source_file, source_line)` identity & labels, decoupled from feature tensors | **NOT_APPLICABLE** | W04-B2 does not consume feature tensors. |
| **Dataset Provenance, Metadata & Versioning** | Checkpoint `.meta.json` uses `schema_version: "1.0.0"`, `seed`, `split_manifest_sha256` | Partition `PV14`/`PV15`/`PV21` verify `dataset_version: "v1"`, `schema_version: "v1"`, `dataset_identity_hash`, `input_index_fingerprint_sha256`, `train_membership_hash_sha256` | **COMPATIBLE** | Different artifact layers (`checkpoint .meta.json` vs `dataset/partition`); both preserve provenance. |
| **Data Leakage Prevention & `n_k`** | `fl_contract.md` requires `type(n_k) is int and n_k > 0`, forbids SMOTE/oversampling before split, preserves raw `n_k` | `PV09`–`PV12`, `PV16` enforce non-empty clients, exact `total_samples`, zero duplicates, zero overlap | **COMPATIBLE** | Exact sample counts exported in `client_distribution.{json,csv}`. |
| **Canonical `source_line` Indexing** | `A1_CROSS_TEAM_ALIGNMENT.md` flags `0-based` (`B1 W04`/`B2`) vs `1-based` (`C1`/`C2`) | W04-B2 supports `source_line >= 0` (`0-based` matching B1 W04 & `can_parser.py`) | **COMPATIBLE** (`C1/C2/B3` offset **PENDING_CONFIRMATION**) | Cross-team offset alignment remains open for `C1`/`C2`/`B3`. |
| **`DEC-002`, `DEC-003`, `DEC-004`, `DEC-008`, `K=5`, `seed=42`** | Explicitly marked `PENDING_MENTOR` / `PENDING_C2_B3` in A1 | Preserved as `PENDING_MENTOR` / provisional in `decision_log.md` and `BLOCKERS.md` | **PENDING_CONFIRMATION** | No unilateral override by B2. |

---

## 2. Conclusion
W04-B2 is **fully compatible** with A1's `v1.0.2-draft-aligned` interface specification (`91b85d2`), with zero code incompatibilities. All open policy items (`DEC-002`, `DEC-003`, `DEC-004`, `DEC-008`, `K=5`, `source_line` alignment between `B1/B2` and `C1/C2`) remain `PENDING_CONFIRMATION` by mentor/team.
