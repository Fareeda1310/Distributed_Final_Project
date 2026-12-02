# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [2, 3]
- chunk_sizes: [None]
- repeats: 5
- structure: power_law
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
| Degree Centrality | 500,000 | Distributed (Dask) | 2 | 250000 | 0.026 | 0.017 | 0.013 | 0.009 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 3 | 166667 | 0.026 | 0.017 | 0.009 | 0.006 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 2 | 250000 | 0.113 | 0.064 | 0.056 | 0.032 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 3 | 166667 | 0.123 | 0.068 | 0.041 | 0.023 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 2 | 250000 | 0.863 | 0.487 | 0.431 | 0.243 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 3 | 166667 | 0.898 | 0.475 | 0.299 | 0.158 | PASS |
| PageRank | 500,000 | Multiprocessing | 2 | 250000 | 1.408 | 0.968 | 0.704 | 0.484 | PASS |
| PageRank | 500,000 | Multiprocessing | 3 | 166667 | 1.566 | 1.021 | 0.522 | 0.340 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.123 (Multiprocessing, P=3); best cold speedup 0.068 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.566 (Multiprocessing, P=3); best cold speedup 1.021 (Multiprocessing, P=3) - faster than Sequential.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 3.2362 s at P=2 -> 3.1944 s at P=3 (speedup 0.026 vs 0.026).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 0.7390 s at P=2 -> 0.6777 s at P=3 (speedup 0.123 vs 0.113).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 1.8963 s at P=2 -> 1.8216 s at P=3 (speedup 0.898 vs 0.863).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.1622 s at P=2 -> 1.0449 s at P=3 (speedup 1.566 vs 1.408).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
