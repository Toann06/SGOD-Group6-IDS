# Partition Validation Report [REAL]

- **Task ID:** `SGOD-P2-W04-B2`
- **Overall Status:** `PASS`
- **Leakage Audit Status:** `PASS`
- **Partition Strategy:** `label_K5_a0.5_nsiid_seed42`
- **Dataset / Schema:** `v1` / `v1`
- **Clients:** 5 | **Total Rows:** 9777415 | **Unique Observations:** 9777415
- **Evidence Source:** `D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz`

## Validation Checks

| ID | Check | Status | Detail |
|---|---|---|---|
| `PV01` | `valid_client_id` | `PASS` | All client IDs are valid non-empty strings. |
| `PV02` | `unique_client_ids` | `PASS` | All client IDs are unique. |
| `PV03` | `valid_partition_structure` | `PASS` | Partition structure valid for 5 clients. |
| `PV18` | `malformed_partition_data` | `PASS` | No malformed partition records detected. |
| `PV16` | `non_empty_partitions` | `PASS` | No empty client partitions. |
| `PV14` | `dataset_version_match` | `PASS` | Dataset version 'v1' and identity hash verified. |
| `PV15` | `schema_version_match` | `PASS` | Schema version 'v1' matches expected 'v1'. |
| `PV09` | `no_intra_client_duplicates` | `PASS` | No duplicate observation identities within any client. |
| `PV10` | `cross_client_overlap` | `PASS` | Zero cross-client observation overlap. |
| `PV13` | `label_integrity_and_consistency` | `PASS` | All labels and attack types are valid and consistent with index. |
| `PV17` | `membership_evidence_completeness` | `PASS` | Complete membership evidence provided (D:\SGOD\SGOD-B2\inputs\week04\b1\index\index.npz). |
| `PV19` | `membership_evidence_consistency` | `PASS` | Membership evidence index is well-formed and free of duplicate keys. |
| `PV04` | `observations_in_train` | `PASS` | All 9777415 unique partitioned observations belong to train. |
| `PV05` | `no_validation_leakage` | `PASS` | Zero validation observations in client partitions. |
| `PV06` | `no_test_leakage` | `PASS` | Zero test observations in client partitions. |
| `PV07` | `no_purged_or_excluded_leakage` | `PASS` | Zero purged or excluded observations in client partitions. |
| `PV08` | `no_unknown_observation_identity` | `PASS` | All observation identities are known in membership evidence. |
| `PV11` | `train_coverage` | `PASS` | 100% of train observations are covered by client partitions. |
| `PV12` | `data_accounting` | `PASS` | Data accounting reconciled: total_rows=9777415, unique_ids=9777415. |
| `PV20` | `file_checksum_integrity` | `PASS` | All 5/5 files matched SHA-256. |
| `PV21` | `b1_hash_and_stats_consistency` | `PASS` | Recomputed index fingerprint, train membership hash, per-client hashes, and stats match B1 metadata. |
