# C2 Week 4 - FL Server Handover

## 1. Overview

**Module:** C2 - Federated Learning Server  
**Week:** 04  
**Branch:** feature/P1-W4-C2-fl-server  
**Scope:** FL Server core, G3/G4 package contracts, client update validation and FedAvg aggregation.

This implementation provides a transport-independent FL Server prototype.
It does not currently claim a completed Flower network integration with B3.

## 2. Implemented Components

| Component | File | Responsibility |
|---|---|---|
| FL contracts | `src/fl/contracts.py` | G3 GlobalWeightsPackage and G4 ClientUpdatePackage |
| Update validation | `src/fl/validation.py` | Validate incoming client updates |
| FedAvg | `src/fl/aggregation.py` | Sample-weighted model aggregation |
| FL Server | `src/fl/server.py` | Manage global model and training rounds |
| FL tests | `tests/test_fl_server.py` | Test server, validation and aggregation |
| A2 model | `models/w04_a2/` | MLP model implementation |
| A2 checkpoint | `checkpoints/w04_a2/` | Pretrained model and metadata |

## 3. G3/G4 Package Interfaces

### G3 - Server to Client

`GlobalWeightsPackage` contains:
- task_id
- round_id
- model_id
- model_version
- model_signature
- global_state_dict
- global_model_hash
- local_epochs
- batch_size
- learning_rate
- sent_at_utc

### G4 - Client to Server

`ClientUpdatePackage` contains:
- task_id
- round_id
- client_id
- update_id
- model_id
- model_version
- model_signature
- updated_state_dict
- num_samples
- weights_sha256
- nonce
- local_metrics
- submitted_at_utc

These Python dataclasses are transport-independent structures.
Wire serialization and transport compatibility must be coordinated with A1 and C3.

## 4. Update Validation

The current validator checks:
- Package type
- Task and round identity
- Model ID, version and signature
- Client ID, update ID and nonce presence
- Positive integer num_samples
- State dictionary key order
- Tensor type, shape, dtype and device
- Tensor contiguity and finite values
- State dictionary SHA-256
- Duplicate client updates within a round

The validator uses the A2 state-dictionary hash implementation.

## 5. Aggregation

The aggregation module implements sample-weighted Federated Averaging:

`global_weights = sum(num_samples_i * client_weights_i) / sum(num_samples_i)`

The implementation:
- Uses float64 accumulation.
- Returns CPU float32 contiguous tensors.
- Rejects invalid sample counts and incompatible tensors.
- Rejects empty update collections.

## 6. Server Round Lifecycle

The server prototype supports:
- Loading and verifying the A2 checkpoint.
- Creating G3 global-weight packages.
- Receiving and validating G4 client updates.
- Aggregating accepted updates with FedAvg.
- Preserving previous global weights when the minimum client count is not met.
- Finalizing a round and starting the next round.

Failure-threshold behavior is pending implementation and testing.

## 7. Model and Checkpoint

Model source:
- `models/w04_a2/mlp_baseline.py`

Checkpoint:
- `checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.pt`

Metadata:
- `checkpoints/w04_a2/mlp_hcrl_frame_18_real_100k.meta.json`

Model profile:
- Feature profile: `hcrl_frame_18`
- Input features: 18
- Number of classes: 5
- Serialization format declared by A2: `sgod-torch-bin-v1`

Checkpoint verification is performed through the A2 implementation.

## 8. Test Status

Previously recorded results:
- FL-specific tests: 20 passed.
- Full project test suite: 298 passed, 3 skipped.

These results must be rerun after the remaining implementation changes.

## 9. Integration Boundaries and Pending Coordination

### A1
- Confirm the exact approved G3/G4 contract version.
- Confirm required fields, types and compatibility rules.

### B3
- B3 prototype currently uses a NumPy linear-softmax model.
- It is not directly compatible with the A2 PyTorch MLP state_dict.
- Client model alignment is required before actual end-to-end integration.

### C3
- Confirm the canonical weights serialization and hashing procedure.
- A2 currently provides `sgod-torch-bin-v1` and the state-dictionary hash function.
- Do not assume this alone defines the complete G3/G4 wire format.

### Flower / Transport
- The current C2 implementation is transport-independent.
- Flower Server/Client network integration is not claimed as completed.
- Transport adapter work depends on the agreed A1/B3/C3 interface.

## 10. Remaining Work

- [ ] Implement and test failed-round threshold behavior.
- [ ] Confirm serialization and hash compatibility with C3.
- [ ] Confirm G3/G4 contract compatibility with A1.
- [ ] Document the B3 model compatibility gap and integration plan.
- [ ] Rerun FL-specific tests.
- [ ] Rerun the complete project test suite.
- [ ] Review final Git diff and commit.
- [ ] Create pull request for review.

## 11. Scope Statement

The current deliverable is a transport-independent FL Server core prototype
with package contracts, update validation, sample-weighted FedAvg aggregation,
checkpoint loading and round lifecycle management.

It must not be described as a fully integrated Flower FL system until the
client model, transport and serialization interfaces have been aligned and
end-to-end tested.
