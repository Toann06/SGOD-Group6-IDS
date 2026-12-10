# Phase 2 Controlled Real-Data Smoke Report — SGOD-P2-W05-B2

**Date:** 2026-12-10
**Scope:** Controlled sampled smoke verification (`sample_per_client = 1,000` across all `15` clients in the 3 delivered B1 core scenarios = `15,000` real HCRL rows total). **Not** a full-scale `9,777,415`-row materialization.
**Output Location (Outside Git):** `D:\SGOD\SGOD-B2\outputs\week05\smoke\`

---

## 1. Smoke Verification Summary

| Scenario | Clients Verified | Sampled Rows | Materializer | Label Alignment (`LA01`–`LA06`) | Elapsed (s) | Peak RSS (MB) |
|---|---:|---:|---|---|---:|---:|
| `iid_K5_seed42` | 5 (`iid-01`..`05`) | 5,000 | **PASS** | **5/5 PASS** | 7.786 | 745.57 |
| `label_K5_a0.5_nsiid_seed42` | 5 (`label-01`..`05`) | 5,000 | **PASS** | **5/5 PASS** (`label-04` `rpm=0`, `fuzzy=0`; `label-02` `gear=0`) | 6.621 | 746.25 |
| `time_K5_seed42` | 5 (`time-01`..`05`) | 5,000 | **PASS** | **5/5 PASS** | 6.323 | 746.36 |

- `num_classes=5` and global class IDs `0..4` preserved on every client, including Non-IID clients with missing classes (`label-02`, `label-04`).

---

## 2. Full-Scale Materialization Resource Estimate (`9,777,415` Train Rows / Scenario)

*(Grounded estimate from exact array byte sizes and observed single-pass streaming + `index.npz` RSS)*:
- **Disk per scenario (5 clients combined, `hcrl_frame_18`):**
  - `X.npy` (`9,777,415 × 18 × 4 B` `float32`) ≈ `703.97 MB` (`671.36 MiB`)
  - `y.npy` (`9,777,415 × 8 B` `int64`) ≈ `78.22 MB` (`74.60 MiB`)
  - `keys.npy` (`9,777,415 × 8 B` `int64`) ≈ `78.22 MB` (`74.60 MiB`)
  - Total per scenario ≈ **`860.4 MB` (`~0.84 GiB`)**; all 3 core scenarios ≈ **`~2.58 GB`** (fits easily in `59.60 GB` free on `D:\`).
- **Temporary storage:** Atomic `.tmp_*` dirs are renamed per client in-place on `D:\`, so peak temporary overhead is `~0` extra beyond the scenario being written.
- **Peak RAM:** Observed **`~746 MB`** (dominated by sorting `17,558,346`-row `index.npz` packed arrays; `open_memmap` writes `X.npy`/`y.npy` in `O(1)` RAM). *(Proposed target `< 1 GB`, not a mandatory contract threshold).*
- **Estimated runtime per full scenario:** Streaming `17.56M` raw lines took `~6.3–7.8s` in smoke; parsing & writing `9.78M` selected rows is estimated at **`~45–90s` per scenario** (`~2.5–4.5 min` for all 3 core scenarios) on CPU.
