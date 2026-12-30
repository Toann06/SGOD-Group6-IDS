# SGOD-P3-W08-C3 — Security test plan for hash-ledger simulator

## Scope and threat boundary

This plan validates the local mock contract's input checks, caller/participant allowlists, replay handling, hash metadata, and read-back integrity. It does not test Fabric, consensus, key management, network transport, persistent storage, or production access control.

Hash verification checks whether data matches a previously recorded digest. It does not determine whether model weights are safe or whether an update is poisoned.

## Test cases

| ID | Scenario | Expected result |
|---|---|---|
| ST-01 | Authorized service writes valid contract-v2 metadata | Record accepted; metadata hash can be read back and verified |
| ST-02 | Hash has wrong length or non-hex characters | Reject with `INVALID_WEIGHTS_HASH`; no record written |
| ST-03 | Required field missing or unsupported contract/serialization version | Reject; no record written |
| ST-04 | Unauthorized service attempts a write | Reject with `WRITER_NOT_AUTHORIZED` |
| ST-05 | Participant is not enrolled for the task | Reject with `PARTICIPANT_NOT_AUTHORIZED` |
| ST-06 | Unauthorized reader attempts a lookup | Reject with `READER_NOT_AUTHORIZED` |
| ST-07 | Exact retry repeats task, update ID, nonce and canonical metadata | Return original receipt; record count remains unchanged |
| ST-08 | Existing update ID is reused with changed metadata/weights hash | Reject with `DUPLICATE_UPDATE_CONFLICT` |
| ST-09 | Nonce is reused for another update by the same participant in the task | Reject with `NONCE_REUSE` |
| ST-10 | Retrieved metadata is altered before verification | Verification returns false |
| ST-11 | G4 claims a weights digest different from its actual state dict | Adapter rejects with `WEIGHTS_HASH_MISMATCH` |
| ST-12 | Same participant submits a distinct update ID in the same task and round | Reject with `DUPLICATE_CLIENT_UPDATE` |
| ST-13 | Required-only B2 golden metadata vector | Recomputed `metadata_hash` equals the published vector digest |
| ST-14 | Non-ASCII metadata is canonicalized | UTF-8 JSON uses literal Unicode (`ensure_ascii=False`) and hashes reproducibly |
| ST-15 | Poisoned weights have a correctly recomputed digest | Ledger accepts the integrity commitment; it does not classify the update as benign |
| ST-16 | C2/W05/W08-A2 weights hash helpers see the same tensor values in different key insertion order | All produce the same sorted-key canonical digest |

## Reproducible command

From the repository root:

```powershell
py -3.12 -m unittest tests.blockchain.test_simulator -v
```

The B2 summary reports six golden vectors passing, but their raw input file is not in this checkout. ST-13 currently replays the required-only vector embedded in the B2 compatibility test; request the raw vector artifact to independently run all six. The B2 summary's hash-order conflict also disagrees with the currently checked-in helper implementations; ST-16 verifies source behavior while B2 reconciles its report. ST-15 is a boundary test informed by W08-A2: poisoning requires separate model/behavioral validation and is not solved by immutability or hash matching.
