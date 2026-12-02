# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [250000]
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
| Degree Centrality | 250,000 | Distributed (Dask) | 2 | 125000 | 0.026 | 0.013 | 0.013 | 0.007 | PASS |
| Degree Centrality | 250,000 | Distributed (Dask) | 3 | 83334 | 0.027 | 0.013 | 0.009 | 0.004 | PASS |
| Degree Centrality | 250,000 | Multiprocessing | 2 | 125000 | 0.142 | 0.049 | 0.071 | 0.025 | PASS |
| Degree Centrality | 250,000 | Multiprocessing | 3 | 83334 | 0.155 | 0.048 | 0.052 | 0.016 | PASS |
| PageRank | 250,000 | Distributed (Dask) | 2 | 125000 | 0.505 | 0.249 | 0.252 | 0.125 | PASS |
| PageRank | 250,000 | Distributed (Dask) | 3 | 83334 | 0.507 | 0.224 | 0.169 | 0.075 | PASS |
| PageRank | 250,000 | Multiprocessing | 2 | 125000 | 1.329 | 0.642 | 0.665 | 0.321 | PASS |
| PageRank | 250,000 | Multiprocessing | 3 | 83334 | 1.265 | 0.658 | 0.422 | 0.219 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 250,000 nodes: best warm speedup 0.155 (Multiprocessing, P=3); best cold speedup 0.049 (Multiprocessing, P=2) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 250,000 nodes: best warm speedup 1.329 (Multiprocessing, P=2); best cold speedup 0.658 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 250,000 nodes, Distributed (Dask): warm exec 1.5241 s at P=2 -> 1.4893 s at P=3 (speedup 0.027 vs 0.026).
- Degree Centrality, 250,000 nodes, Multiprocessing: warm exec 0.2832 s at P=2 -> 0.2581 s at P=3 (speedup 0.155 vs 0.142).
- PageRank, 250,000 nodes, Distributed (Dask): warm exec 1.2756 s at P=2 -> 1.2702 s at P=3 (speedup 0.507 vs 0.505).
- PageRank, 250,000 nodes, Multiprocessing: warm exec 0.4843 s at P=2 -> 0.5088 s at P=3 (speedup 1.265 vs 1.329).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
