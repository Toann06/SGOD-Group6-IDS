# Phase 4 Full-Scale Materialization & Verification Resource Plan — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Status:** `PLAN_ONLY` (Requires explicit user authorization before Phase 4 execution)

---

## 1. Resource Estimates (Measured vs. Estimated)

*(Based on exact `hcrl_frame_18` byte sizes `88 B/row` [`72 B X.npy` + `8 B y.npy` + `8 B keys.npy`] and Phase 2/3 measurements)*:

| Metric | Value | Basis |
|---|---|---|
| **Disk per client (~`1.955M` rows avg; up to `2.325M` in `label-01`)** | `~172.1 MB` avg (`~204.6 MB` max) | Exact byte calculation |
| **Disk per full scenario (`9,777,415` rows, 5 clients)** | **`~860.4 MB` (`0.84 GiB`)** | Exact byte calculation (no `X.npy` duplication for binary) |
| **Total disk for 3 core scenarios** | **`~2.58 GB`** | Exact byte calculation |
| **Available disk on `D:\`** | **`59.60 GB`** | Measured after `.venv-w05` setup |
| **Temporary storage overhead** | `~0` extra (in-place atomic `.tmp_*` rename) | Verified in `client_materializer.py` |
| **Peak RAM (materialization)** | **`~746 MB`** | Measured in Phase 2E (`index.npz` 17.56M rows + streaming) |
| **Peak RAM (DataLoader iteration)** | **`~198 MB`** | Measured in Phase 3E (`mmap_mode="r"`) |
| **Estimated runtime (materialization)** | **`~45–90s` / scenario** (`~2.5–4.5 min` total for 3 scenarios) | Extrapolated from `~6.3–7.8s` raw scan + `9.78M` row parsing |

---

## 2. Execution & Recovery Strategy (Sequential Recommended)

1. **Sequential Scenario Order (outside Git at `D:\SGOD\SGOD-B2\outputs\week05\full\`):**
   - Run `iid_K5_seed42` -> verify `LA01`–`LA06` -> run `label_K5_a0.5_nsiid_seed42` -> verify -> run `time_K5_seed42` -> verify.
   - Sequential execution keeps peak RSS at `~746 MB` and isolates any failure cleanly.
2. **Artifact Reuse & Zero Duplication:**
   - Materialize `X.npy` + `y.npy` (`multiclass`) once per scenario; `LocalClientDataset(..., task_mode="binary")` reuses the same `X.npy` and `y.npy` without extra disk usage.
3. **Interruption Recovery & Integrity:**
   - Atomic `.tmp_*` directories prevent partial/corrupt client folders on interruption; existing completed client folders allow resuming remaining scenarios.
   - Post-materialization, run `verify_client_label_alignment()` on all `15` full clients (`9,777,415` rows/scenario) and `create_client_dataloader()` smoke iteration (1 pass / first+last batches + full `n_k` accounting).
