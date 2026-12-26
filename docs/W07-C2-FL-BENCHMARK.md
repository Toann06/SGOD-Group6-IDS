# W07 C2 - FL Benchmark

- Owner: C2 | Reviewer: B3 | REQ-05
- Scope: G3/G4 transport, TCP loopback and FedAvg.
- Checkpoint: checkpoints/w05_a2/mlp_b2_baseline_a_23_best.pt (frozen).
- Environment: Python 3.13.18, PyTorch 2.15.0+cpu.
- Measurement: 3 warm-up, 20 iterations.

## Results

| Metric | Mean | P95 |
|---|---:|---:|
| G3 encode | 0.3790 ms | 0.5595 ms |
| G3 decode | 0.3249 ms | 0.4553 ms |
| G4 encode | 0.2248 ms | 0.2976 ms |
| G4 decode | 0.2744 ms | 0.3813 ms |
| TCP round-trip | 1.5512 ms | 2.2153 ms |
| FedAvg (2 clients) | 0.5175 ms | 0.6851 ms |
| FedAvg (5 clients) | 0.9887 ms | 1.1769 ms |
| FedAvg (10 clients) | 1.7785 ms | 1.8301 ms |

- Total G3/G4 wire size: 131,631 bytes.
- Effective loopback round-trip throughput: 678.858 Mbps (total G3 + G4 wire bytes / mean RTT; not physical network bandwidth).

## Reproduction

`python .\scripts\w07_c2_fl_benchmark.py --warmup 3 --iterations 20`

Outputs: `outputs/w07_c2_benchmark/benchmark_summary.json` and `benchmark_samples.csv`.

## Validation

- Python compile: passed.
- C2 regression: 45 passed.
- CSV: 80 samples.

## Limitations

TCP uses loopback, not LAN/Internet. FedAvg uses synthetic updates derived from the real checkpoint. Round-trip excludes client training and TCP connection setup. Results are preliminary.

