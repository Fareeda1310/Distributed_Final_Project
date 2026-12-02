# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [2, 3, 4, 5, 6]
- chunk_sizes: [None]
- repeats: 5
- structure: community
- avg_degree: 10.0
- seed: 42
- damping: 0.85
- max_iterations: 100
- tolerance: 1e-06
- machine: platform=Windows-11-10.0.26300-SP0, python=3.13.0, logical_cpus=16, physical_cpus=8, ram_total_gb=7.82, kernel=numpy

## Correctness against Sequential

22 of 22 measured configurations PASS.

## Speedup and efficiency vs Sequential

Speedup = T_sequential / T_mode (warm = Warm execution basis, cold = Cold total basis); efficiency = speedup / workers. A value below 1 means slower than Sequential.

| Algorithm | Nodes | Mode | Workers | Chunk | Speedup (warm) | Speedup (cold) | Efficiency (warm) | Efficiency (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| Degree Centrality | 500,000 | Distributed (Dask) | 2 | 250000 | 0.027 | 0.018 | 0.013 | 0.009 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 3 | 166667 | 0.027 | 0.018 | 0.009 | 0.006 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 4 | 125000 | 0.027 | 0.017 | 0.007 | 0.004 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 5 | 100000 | 0.026 | 0.017 | 0.005 | 0.003 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 6 | 83334 | 0.026 | 0.016 | 0.004 | 0.003 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 2 | 250000 | 0.133 | 0.069 | 0.067 | 0.034 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 3 | 166667 | 0.143 | 0.071 | 0.048 | 0.024 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 4 | 125000 | 0.148 | 0.073 | 0.037 | 0.018 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 5 | 100000 | 0.149 | 0.073 | 0.030 | 0.015 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 6 | 83334 | 0.158 | 0.072 | 0.026 | 0.012 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 2 | 250000 | 0.813 | 0.438 | 0.406 | 0.219 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 3 | 166667 | 0.805 | 0.421 | 0.268 | 0.140 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 4 | 125000 | 0.773 | 0.408 | 0.193 | 0.102 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 5 | 100000 | 0.779 | 0.400 | 0.156 | 0.080 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 6 | 83334 | 0.751 | 0.386 | 0.125 | 0.064 | PASS |
| PageRank | 500,000 | Multiprocessing | 2 | 250000 | 1.364 | 0.912 | 0.682 | 0.456 | PASS |
| PageRank | 500,000 | Multiprocessing | 3 | 166667 | 1.521 | 0.962 | 0.507 | 0.321 | PASS |
| PageRank | 500,000 | Multiprocessing | 4 | 125000 | 1.609 | 0.970 | 0.402 | 0.243 | PASS |
| PageRank | 500,000 | Multiprocessing | 5 | 100000 | 1.627 | 0.966 | 0.325 | 0.193 | PASS |
| PageRank | 500,000 | Multiprocessing | 6 | 83334 | 1.697 | 0.960 | 0.283 | 0.160 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.158 (Multiprocessing, P=6); best cold speedup 0.073 (Multiprocessing, P=5) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.697 (Multiprocessing, P=6); best cold speedup 0.970 (Multiprocessing, P=4) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 3.0257 s at P=2 -> 3.1618 s at P=6 (speedup 0.026 vs 0.027).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 0.6107 s at P=2 -> 0.5151 s at P=6 (speedup 0.158 vs 0.133).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 1.7135 s at P=2 -> 1.8549 s at P=6 (speedup 0.751 vs 0.813).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.0214 s at P=2 -> 0.8207 s at P=6 (speedup 1.697 vs 1.364).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
