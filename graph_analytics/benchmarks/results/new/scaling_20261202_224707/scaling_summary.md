# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [2, 3]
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

10 of 10 measured configurations PASS.

## Speedup and efficiency vs Sequential

Speedup = T_sequential / T_mode (warm = Warm execution basis, cold = Cold total basis); efficiency = speedup / workers. A value below 1 means slower than Sequential.

| Algorithm | Nodes | Mode | Workers | Chunk | Speedup (warm) | Speedup (cold) | Efficiency (warm) | Efficiency (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| Degree Centrality | 500,000 | Distributed (Dask) | 2 | 250000 | 0.015 | 0.010 | 0.007 | 0.005 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 3 | 166667 | 0.027 | 0.016 | 0.009 | 0.005 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 2 | 250000 | 0.131 | 0.070 | 0.066 | 0.035 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 3 | 166667 | 0.139 | 0.068 | 0.046 | 0.023 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 2 | 250000 | 0.829 | 0.456 | 0.414 | 0.228 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 3 | 166667 | 0.842 | 0.427 | 0.281 | 0.142 | PASS |
| PageRank | 500,000 | Multiprocessing | 2 | 250000 | 1.414 | 0.927 | 0.707 | 0.463 | PASS |
| PageRank | 500,000 | Multiprocessing | 3 | 166667 | 1.561 | 0.936 | 0.520 | 0.312 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.139 (Multiprocessing, P=3); best cold speedup 0.070 (Multiprocessing, P=2) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.561 (Multiprocessing, P=3); best cold speedup 0.936 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 5.5264 s at P=2 -> 3.0742 s at P=3 (speedup 0.027 vs 0.015).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 0.6218 s at P=2 -> 0.5850 s at P=3 (speedup 0.139 vs 0.131).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 1.7313 s at P=2 -> 1.7034 s at P=3 (speedup 0.842 vs 0.829).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.0148 s at P=2 -> 0.9192 s at P=3 (speedup 1.561 vs 1.414).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
