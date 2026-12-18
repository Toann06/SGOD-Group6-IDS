# Phase 3 Real-Data DataLoader Smoke Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Source Artifacts (Sampled Smoke Only):** `D:\SGOD\SGOD-B2\outputs\week05\smoke\` (`1,000` rows/client × `15` clients = `15,000` real HCRL rows; `is_sampled_smoke=true`, **NOT** full-partition `n_k`).

---

## 1. Execution Summary

- **Total Elapsed Time (all 15 clients, multiclass + binary + determinism check):** `0.971s`
- **Measured Peak RSS:** `197.6 MB`
- **Batch Config Tested:** `batch_size=256`, `shuffle=True`, `seed=42`, `drop_last=False`, `num_workers=0`
- **Verified Shapes & Dtypes:** `X`: `torch.float32` `[(256, 18), (256, 18), (256, 18), (232, 18)]`; `y`: `torch.int64` `[(256,), (256,), (256,), (232,)]`.

| Scenario | Clients Passed | Smoke `len(ds)` / Client | Full Partition `n_k` Range (Reference Only) | `multiclass` (`C=5`) | `binary` (`C=2`) | Deterministic Shuffle (`seed=42`) |
|---|---:|---:|---|---|---|---|
| `iid_K5_seed42` | 5/5 | 1,000 | `1,955,481`–`1,955,484` | PASS (`5` classes) | PASS (`2` classes) | PASS |
| `label_K5_a0.5_nsiid_seed42` | 5/5 | 1,000 | `1,782,338`–`2,325,412` | PASS (`5` classes preserved on `label-02`/`label-04`) | PASS (`2` classes) | PASS |
| `time_K5_seed42` | 5/5 | 1,000 | `1,955,482`–`1,955,484` | PASS (`5` classes) | PASS (`2` classes) | PASS |
