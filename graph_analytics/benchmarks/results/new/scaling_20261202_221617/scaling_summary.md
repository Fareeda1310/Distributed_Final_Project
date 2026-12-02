# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [50000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [2, 3]
- chunk_sizes: [None]
- repeats: 5
- structure: random
- avg_degree: 10.0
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
| Degree Centrality | 50,000 | Distributed (Dask) | 2 | 25000 | 0.074 | 0.011 | 0.037 | 0.005 | PASS |
| Degree Centrality | 50,000 | Distributed (Dask) | 3 | 16667 | 0.071 | 0.012 | 0.024 | 0.004 | PASS |
| Degree Centrality | 50,000 | Multiprocessing | 2 | 25000 | 0.275 | 0.023 | 0.137 | 0.011 | PASS |
| Degree Centrality | 50,000 | Multiprocessing | 3 | 16667 | 0.238 | 0.023 | 0.079 | 0.008 | PASS |
| PageRank | 50,000 | Distributed (Dask) | 2 | 25000 | 0.139 | 0.040 | 0.069 | 0.020 | PASS |
| PageRank | 50,000 | Distributed (Dask) | 3 | 16667 | 0.118 | 0.039 | 0.039 | 0.013 | PASS |
| PageRank | 50,000 | Multiprocessing | 2 | 25000 | 0.973 | 0.134 | 0.486 | 0.067 | PASS |
| PageRank | 50,000 | Multiprocessing | 3 | 16667 | 1.072 | 0.127 | 0.357 | 0.042 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 50,000 nodes: best warm speedup 0.275 (Multiprocessing, P=2); best cold speedup 0.023 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 50,000 nodes: best warm speedup 1.072 (Multiprocessing, P=3); best cold speedup 0.134 (Multiprocessing, P=2) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 50,000 nodes, Distributed (Dask): warm exec 0.3073 s at P=2 -> 0.3186 s at P=3 (speedup 0.071 vs 0.074).
- Degree Centrality, 50,000 nodes, Multiprocessing: warm exec 0.0829 s at P=2 -> 0.0957 s at P=3 (speedup 0.238 vs 0.275).
- PageRank, 50,000 nodes, Distributed (Dask): warm exec 0.6154 s at P=2 -> 0.7255 s at P=3 (speedup 0.118 vs 0.139).
- PageRank, 50,000 nodes, Multiprocessing: warm exec 0.0877 s at P=2 -> 0.0796 s at P=3 (speedup 1.072 vs 0.973).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
