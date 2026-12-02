# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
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
| Degree Centrality | 500,000 | Distributed (Dask) | 2 | 250000 | 0.025 | 0.017 | 0.013 | 0.008 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 3 | 166667 | 0.025 | 0.017 | 0.008 | 0.006 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 2 | 250000 | 0.104 | 0.062 | 0.052 | 0.031 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 3 | 166667 | 0.118 | 0.067 | 0.039 | 0.022 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 2 | 250000 | 0.716 | 0.416 | 0.358 | 0.208 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 3 | 166667 | 0.801 | 0.411 | 0.267 | 0.137 | PASS |
| PageRank | 500,000 | Multiprocessing | 2 | 250000 | 1.272 | 0.873 | 0.636 | 0.436 | PASS |
| PageRank | 500,000 | Multiprocessing | 3 | 166667 | 1.311 | 0.915 | 0.437 | 0.305 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.118 (Multiprocessing, P=3); best cold speedup 0.067 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.311 (Multiprocessing, P=3); best cold speedup 0.915 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 3.2767 s at P=2 -> 3.2694 s at P=3 (speedup 0.025 vs 0.025).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 0.7972 s at P=2 -> 0.6996 s at P=3 (speedup 0.118 vs 0.104).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 2.0004 s at P=2 -> 1.7867 s at P=3 (speedup 0.801 vs 0.716).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.1249 s at P=2 -> 1.0920 s at P=3 (speedup 1.311 vs 1.272).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
