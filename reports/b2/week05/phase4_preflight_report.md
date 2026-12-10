# Phase 4 Preflight Report — SGOD-P2-W05-B2

**Date:** 2026-12-11
**Branch:** `feature/P2-W5-B2-local-dataloader` (`e798359e63363270f9698e6fd7ecae1595a3d143`)
**External Output Directory:** `D:\SGOD\SGOD-B2\outputs\week05\full` (`outside_repo=True`)

---

## 1. Phase 3 Gate Verification

- `phase_2_verdict`: **`PHASE_2_PASS`** (`10/10` tests, `254/254` regression, `15/15` smoke PASS)
- `phase_3_verdict`: **`PHASE_3_PASS`** (`6/6` tests, `260/260` regression, `15/15` DataLoader smoke PASS)

## 2. Resource & Integrity Preflight (Measured)

| Resource / Check | Measured Value | Required / Expected | Status |
|---|---|---|---|
| **Drive `D:\` Free Space** | **`59.59 GB`** | `2.40 GiB` (`~2.58 GB` for 3 scenarios) + `~0.20 GiB` max client tmp | **PASS** |
| **System RAM** | `15.21 GB` total / **`2.48 GB` available** (`83%` load) | Sequential peak RSS `~0.73 GB` (`~746 MB`) | **PASS (Sequential Required)** |
| **Raw HCRL 5 Files (`D:\SGOD\SGOD-B2\`)** | All 5 files present | SHA-256 verified in `dataset_manifest.json` | **PASS** |
| **B1 `index.npz` & W04 Core-3** | Present (`17,558,346` index rows; W04 `3/3 PASS`) | `9,777,415` train rows/scenario | **PASS** |
| **Output Path Isolation** | `D:\SGOD\SGOD-B2\outputs\week05\full` | Outside Git repo `D:\SGOD\SGOD-Group6-IDS` | **PASS** |
