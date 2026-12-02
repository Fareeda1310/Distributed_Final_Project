# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [4, 6]
- chunk_sizes: [None]
- repeats: 3
- structure: random
- avg_degree: 5.0
- seed: 42
- damping: 0.85
- max_iterations: 100
- tolerance: 1e-06
- machine: platform=Windows-11-10.0.26300-SP0, python=3.13.0, logical_cpus=16, physical_cpus=8, ram_total_gb=7.82, kernel=numpy

## Correctness against Sequential

10 of 10 measured configurations PASS.

## Speedup and efficiency vs Sequential

Speedup = T_sequential / T_mode (warm = Warm execution basis, cold = Cold total basis); efficiency = speedup / workers. A value below 1 means slower than Sequential.

| Algorithm | Nodes | Mode | Workers | Chunk | Speedup (warm) | Speedup (cold) | Efficiency (warm) | Efficiency (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| Degree Centrality | 500,000 | Distributed (Dask) | 4 | 125000 | 0.039 | 0.021 | 0.010 | 0.005 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 6 | 83334 | 0.038 | 0.020 | 0.006 | 0.003 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 4 | 125000 | 0.173 | 0.076 | 0.043 | 0.019 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 6 | 83334 | 0.183 | 0.077 | 0.030 | 0.013 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 4 | 125000 | 0.777 | 0.565 | 0.194 | 0.141 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 6 | 83334 | 0.765 | 0.391 | 0.127 | 0.065 | PASS |
| PageRank | 500,000 | Multiprocessing | 4 | 125000 | 1.649 | 0.770 | 0.412 | 0.193 | PASS |
| PageRank | 500,000 | Multiprocessing | 6 | 83334 | 1.764 | 1.108 | 0.294 | 0.185 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.183 (Multiprocessing, P=6); best cold speedup 0.077 (Multiprocessing, P=6) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.764 (Multiprocessing, P=6); best cold speedup 1.108 (Multiprocessing, P=6) - faster than Sequential.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 2.1138 s at P=4 -> 2.1704 s at P=6 (speedup 0.038 vs 0.039).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 0.4771 s at P=4 -> 0.4504 s at P=6 (speedup 0.183 vs 0.173).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 3.0827 s at P=4 -> 3.1320 s at P=6 (speedup 0.765 vs 0.777).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.4519 s at P=4 -> 1.3578 s at P=6 (speedup 1.764 vs 1.649).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
