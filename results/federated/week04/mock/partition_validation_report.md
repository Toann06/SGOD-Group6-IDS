# Partition Validation Report [MOCK]

- **Task ID:** `SGOD-P2-W04-B2`
- **Overall Status:** `PASS`
- **Leakage Audit Status:** `PASS`
- **Partition Strategy:** `mock_seeded_stratified`
- **Dataset / Schema:** `v1` / `v1`
- **Clients:** 4 | **Total Rows:** 120 | **Unique Observations:** 120
- **Evidence Source:** `synthetic_mock_fixture`

## Validation Checks

| ID | Check | Status | Detail |
|---|---|---|---|
| `PV01` | `valid_client_id` | `PASS` | All client IDs are valid non-empty strings. |
| `PV02` | `unique_client_ids` | `PASS` | All client IDs are unique. |
| `PV03` | `valid_partition_structure` | `PASS` | Partition structure valid for 4 clients. |
| `PV18` | `malformed_partition_data` | `PASS` | No malformed partition records detected. |
| `PV16` | `non_empty_partitions` | `PASS` | No empty client partitions. |
| `PV14` | `dataset_version_match` | `PASS` | Dataset version 'v1' matches expected 'v1'. |
| `PV15` | `schema_version_match` | `PASS` | Schema version 'v1' matches expected 'v1'. |
| `PV09` | `no_intra_client_duplicates` | `PASS` | No duplicate observation identities within any client. |
| `PV10` | `cross_client_overlap` | `PASS` | Zero cross-client observation overlap. |
| `PV13` | `label_integrity_and_consistency` | `PASS` | All labels and attack types are valid and consistent. |
| `PV17` | `membership_evidence_completeness` | `PASS` | Complete membership evidence provided (synthetic_mock_fixture). |
| `PV19` | `membership_evidence_consistency` | `PASS` | Membership evidence splits are mutually disjoint and well-formed. |
| `PV04` | `observations_in_train` | `PASS` | All 120 unique partitioned observations belong to train. |
| `PV05` | `no_validation_leakage` | `PASS` | Zero validation observations in client partitions. |
| `PV06` | `no_test_leakage` | `PASS` | Zero test observations in client partitions. |
| `PV07` | `no_purged_or_excluded_leakage` | `PASS` | Zero purged or excluded observations in client partitions. |
| `PV08` | `no_unknown_observation_identity` | `PASS` | All observation identities are known in membership evidence. |
| `PV11` | `train_coverage` | `PASS` | 100% of train observations are covered by client partitions. |
| `PV12` | `data_accounting` | `PASS` | Data accounting reconciled: total_rows=120, unique_ids=120. |
