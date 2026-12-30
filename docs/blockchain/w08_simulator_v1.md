# SGOD-P3-W08-C3 — Permissioned hash-ledger simulator v1

## Status and scope

This is a local, in-memory simulator for the proposed SGOD hash-recording contract. Fabric was not selected because the platform decision is waiting for mentor review. The module is deliberately labeled a mock: it has no blockchain network, consensus, cryptographic identities, durable storage, or transaction finality.

The simulator supports writing and reading an update hash, participant and service allowlists, deterministic metadata hashing, duplicate/replay handling, and verification of retrieved metadata. It is not a production blockchain integration.

## Hash and metadata contract used by this prototype

The simulator implements the current `hash_contract.md` contract-v2 proposal:

- `weights_hash` reuses the C2 `compute_state_dict_sha256()` digest. It does not substitute the serializer checksum or the hash of the transport payload.
- The checked-in W04/C2, W05, and W08-A2 helper implementations all iterate sorted state-dict keys; a focused cross-implementation test confirms equal digests for the same tensors even when insertion order is reversed. The B2 compatibility summary still labels this as a conflict, so that report needs reconciliation.
- `metadata_hash` is SHA-256 over UTF-8 bytes of compact, key-sorted JSON (`ensure_ascii=False`) for the required and present optional contract-v2 fields. `metadata_hash`, `signature`, server/transaction IDs, and receipt timestamps are excluded.
- `serialization_version` is `sgod-torch-bin-v1`, corresponding to binary header version `1`.
- The G4 adapter maps `client_id` to `participant_id` and `submitted_at_utc` to `timestamp`.
- `model_signature` is not included in the metadata hash because the current v2 field list does not include it. This remains a contract decision for A1/A4/mentor review.
- Timestamps must include a UTC offset. `num_samples` must be positive; `round_id` must be a non-negative integer.

These are prototype assumptions based on the draft and W08-A1/A4 threat requirements, not mentor-approved production choices. The B2 compatibility summary reports six golden vectors as passing; the raw vector input file is not present in this checkout, so that full suite cannot yet be independently replayed here. Update the versioned contract and this simulator together if the team changes them.

## Permission and duplicate behavior

- Each simulator instance is configured with authorized service writers, readers, and participants per task.
- A byte-for-byte-equivalent canonical retry for an existing `(task_id, update_id)` returns its original simulated receipt.
- A second, distinct update from the same participant in the same `(task_id, round_id)` is rejected.
- Reusing an `update_id` with different metadata or reusing a nonce for another update in the same `(task_id, participant_id)` scope is rejected.
- A receipt identifier such as `simtx-00000001` is a local sequence label only; it is not a blockchain transaction ID.
- The in-memory ledger is lost when the process exits.

## Running

From the repository root:

```powershell
py -3.12 -m unittest tests.blockchain.test_simulator -v
```

The C2 update validator must accept the G4 update before the application records it. `metadata_from_client_update()` independently recomputes the canonical weights digest and refuses a mismatch, but it does not replace model, round, shape, dtype, or participant validation by C2.

## Definition boundaries

The simulator proves that the module can validate the proposed metadata shape, accept a permitted hash record, retrieve it, and detect changed metadata against the local record. A matching hash proves equality to the recorded digest only. It does not establish that the submitted update is benign, detect model poisoning, or provide consensus/finality.

W08-A2's measured attack scenarios show why hash integrity and model robustness are separate checks. The C3 ledger intentionally accepts a correctly hashed update without classifying it as benign; L2/L3 probes and quarantine decisions remain outside C3.

Before calling this integrated, the team must review the `weights_hash` mapping, metadata field list (including `model_signature`), format/version mapping, participant enrollment source, chain platform, and persistence/identity model.

## Source and references

- Implementation: `blockchain/simulator.py`
- Automated tests: `tests/blockchain/test_simulator.py`
- Contract proposal: `docs/blockchain/hash_contract.md`
- C2 hash implementation and validation: `models/w04_a2/mlp_baseline.py`, `src/fl/validation.py`
- G4 package contract: `src/fl/contracts.py`
- Weight serialization format: `src/federated/serialization.py`
