# Week 5 - C2 Federated Learning Orchestration Handover

## 1. Scope

C2 implements the Federated Learning server orchestration and connects
the server with the Week 5 end-to-end integration bridge.

Main responsibilities:
- Initialize the global model from the frozen A2 checkpoint.
- Publish global weights through the G3 package.
- Receive and validate client updates through the G4 package.
- Reject invalid updates and preserve rejection information.
- Aggregate valid updates using sample-weighted FedAvg.
- Track round status and handle insufficient-client failures.
- Preserve global weights when a round fails.
- Maintain round audit history across rounds.

## 2. Implementation

### FL Server
- src/fl/server.py
- src/fl/contracts.py
- src/fl/validation.py
- src/fl/aggregation.py

The server validates task, round, model signature, tensor metadata,
weight hashes, and update sample counts.

The server records:
- Round ID and status.
- Accepted client IDs.
- Rejected update details.
- Accepted sample count.
- Global model hash before and after aggregation.
- Failure counters and server status.

Round history is retained when start_next_round() clears the
current round's update buffers.

### Week 5 Integration
- src/integration/fl_e2e_bridge.py
- src/w05_b3/b1_stream.py
- src/w05_b3/flower_adapter.py
- scripts/w05_b3/run_local_round.py

The integration bridge connects A2 model training, C3 serialization,
and C2 validation and aggregation.

Supported feature profiles:
- b2_baseline_a_23
- b2_baseline_b_22

The bridge restores model parameter ordering after transport decoding
and uses the actual number of unique trained samples for num_samples.

## 3. Tests

Latest targeted test command:

python -m pytest .\tests\test_fl_server.py .\tests\integration\test_fl_e2e_w05.py -q

Result:
36 passed in 3.11s

Coverage includes:
- Server initialization and frozen checkpoint validation.
- G3/G4 package handling.
- Update validation and rejection.
- Sample-weighted FedAvg.
- Insufficient-client round failure.
- Global weight preservation after failure.
- Round lifecycle and failure threshold.
- Round history for successful and failed rounds.
- History retention across multiple rounds.
- Week 5 integration for both 23-feature and 22-feature profiles.
- C3 serialization and tensor hash validation.

## 4. Current Limitations

The current passing integration tests use synthetic input arrays.

The real B1 client training arrays have not been materialized in the
C2 working environment. Therefore, a real-data Week 5 client run has
not yet been verified.

The local bridge and adapter integration does not by itself prove
a completed multi-node Flower network deployment.

Do not report real-data end-to-end execution or multi-node Flower
execution as completed until those runs have been performed.

## 5. Handover Status

C2 server orchestration and the tested local integration bridge are
implemented.

Targeted C2 and Week 5 integration tests pass: 36/36.

Remaining external verification:
- Obtain/materialize B1 client training data.
- Execute the local runner with the actual client partitions.
- Verify the integration with the team's intended Flower runtime.

## 6. Relevant Branch

feature/P1-W5-C2-fl-orchestration
