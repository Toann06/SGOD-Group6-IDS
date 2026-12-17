# W05-A2 E2E run evidence

The previous 18-feature W04-checkpoint smoke report was removed because it does not satisfy the W05-A2 23f/22f checkpoint/scaler contract.

Run `scripts/w05_b3/run_local_round.py` only after A2 PR #42 is present in the checkout. The script then uses `src/integration/fl_e2e_bridge.py` to run G3 -> local fit -> C3 encode/decode -> C2 submit/finalize, and writes `local_round_report.json` here. A batch-capped run reports exact `num_samples`/`unique_samples_trained`, not the full partition size.
