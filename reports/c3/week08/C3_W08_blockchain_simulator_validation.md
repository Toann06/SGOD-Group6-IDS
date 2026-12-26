# SGOD-P3-W08-C3 — Simulator validation and handoff

- **Owner slot:** C3
- **Suggested reviewer:** A4
- **Related requirement:** REQ-07
- **Validation date:** 26/12/2026
- **Status:** Local mock write/read path and contract checks pass; real blockchain integration and reviewer acceptance are pending.

## Implemented

- Added `blockchain/simulator.py`, an in-memory permissioned hash-ledger mock.
- Added G4-to-v2 metadata mapping; it maps `client_id` to `participant_id`, `submitted_at_utc` to UTC `timestamp`, and recomputes the C2 canonical state-dict digest before producing metadata.
- Enforced required metadata, supported contract/hash/serialization versions, SHA-256 field format, UTC timestamp, positive sample count, service/participant/reader allowlists, and task-scoped update/nonce replay rules.
- Exact retry returns its original simulated receipt; changed content with a reused identity/nonce or a second update from the same participant in one round is rejected.
- Aligned metadata JSON with the B2 canonicalizer (`ensure_ascii=False`), replayed its required-only golden vector, and added a Unicode metadata check.
- Added a boundary test demonstrating that correctly rehashed poisoned weights can be recorded; C3 does not label them benign.
- Compared the checked-in W04/C2, W05, and W08-A2 hash helpers with reversed key insertion order; they produce the same sorted-key digest. This conflicts with the classification in the B2 summary and is recorded for reconciliation.
- Updated the hash contract example to use `sgod-torch-bin-v1`; documented the provisional v2 mock assumptions and the security test plan.

## Validation evidence

Focused simulator tests:

```text
py -3.12 -m unittest tests.blockchain.test_simulator -v
Ran 17 tests in 0.010s
OK
```

Combined simulator, W08-B2 serialization, W08-A2 behavior, and FL regression:

```text
py -3.12 -m pytest tests\blockchain\test_simulator.py tests\federated\test_w08_canonical_serialization.py tests\w08_a2\test_w08_a2_weight_impact_probe.py tests\unit\federated\test_serialization.py tests\unit\federated\test_fl_transport.py tests\test_fl_server.py -q -p no:cacheprovider -k "not test_real_w08_a2_artifacts_when_present"
136 passed, 1 deselected, 1 warning in 8.15s
```

The unfiltered combined run completed with **136 passed, 1 failed**. The only failure is the existing W08-A2 artifact-integrity test: all 10 entries in `results/w08_a2/SHA256SUMS.txt` differ from the current files (the first mismatch is `docs/w08_a2/README.md`). This is an A2 release-manifest blocker; C3 did not regenerate or modify those checksums. With only that manifest check deselected, the combined suite passes.

The warning is an existing pytest dependency deprecation (`CallSpec2` alias). Python syntax compilation and whitespace checks passed.

Tests cover valid local write/read/verification, a B2 required-only metadata vector, Unicode JSON canonicalization, W04/C2/W05/W08-A2 weights-hash equivalence across key order, malformed/missing metadata, unsupported serialization version, unauthorized writer/reader/participant, exact retry, conflicting update ID, nonce reuse, duplicate client-round, altered metadata, and a G4 state-dict digest mismatch. The update tests use synthetic tensors; no W07 production checkpoint or live FL update was written to a ledger.

## Boundaries and pending decisions

- This is a mock, not Fabric or a deployed permissioned blockchain. It has no consensus, cryptographic caller identity, persistence, network transport, transaction finality, or production key management. `simtx-*` is a local receipt label only.
- Hash agreement verifies matching content against a recorded digest; it does not detect model poisoning. Poisoning analysis is outside the simulator's capability.
- The simulator uses contract metadata `v2`, `weights_hash = compute_state_dict_sha256()`, and `serialization_version = "sgod-torch-bin-v1"` provisionally. A1/A4/mentor must approve this mapping and decide whether `model_signature` belongs in the hashed metadata.
- Mentor must select Fabric or a simulation acceptance target and any benchmark threshold. A4 review/sign-off remains pending.

## Reproduction

Run the two commands above from the repository root. Full test plan: `docs/blockchain/security_test_plan.md`. Module and design: `blockchain/simulator.py` and `docs/blockchain/w08_simulator_v1.md`.

## New W08 evidence considered

- A1 threat model requires integrity, freshness/replay, and poisoning defense to remain distinct; hash matching alone is not a poisoning detector.
- A2 reports 18 controlled scenarios over MLP and 1D-CNN checkpoints; the findings inform ST-15 but do not make A2's L2/L3 checks part of the C3 ledger.
- A4 specifies tampering, replay, model/version/signature and sample-count scenarios. The local mock covers contract-level checks only and does not replace C2's active-round/model validator or A4's full attack matrix.
- B2's compatibility JSON reports six golden vectors PASS. Its raw `golden_vectors.json` input is absent from this checkout; C3 independently replays the required-only vector present in the B2 test and records the remaining artifact request as a blocker.
- B2's summary classifies hash key ordering as conflicting, but checked-in W04/C2, W05 and W08-A2 source functions all sort keys; the added test confirms equal hashes. B2 should reconcile its compatibility report with the current source.
