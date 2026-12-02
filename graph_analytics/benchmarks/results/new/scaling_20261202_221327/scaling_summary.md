# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [20000]
- algorithms: ['pagerank']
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

5 of 5 measured configurations PASS.

## Speedup and efficiency vs Sequential

Speedup = T_sequential / T_mode (warm = Warm execution basis, cold = Cold total basis); efficiency = speedup / workers. A value below 1 means slower than Sequential.

| Algorithm | Nodes | Mode | Workers | Chunk | Speedup (warm) | Speedup (cold) | Efficiency (warm) | Efficiency (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| PageRank | 20,000 | Distributed (Dask) | 2 | 10000 | 0.060 | 0.019 | 0.030 | 0.009 | PASS |
| PageRank | 20,000 | Distributed (Dask) | 3 | 6667 | 0.052 | 0.017 | 0.017 | 0.006 | PASS |
| PageRank | 20,000 | Multiprocessing | 2 | 10000 | 0.946 | 0.074 | 0.473 | 0.037 | PASS |
| PageRank | 20,000 | Multiprocessing | 3 | 6667 | 1.294 | 0.064 | 0.431 | 0.021 | PASS |

## Best parallel configuration per graph

- PageRank, 20,000 nodes: best warm speedup 1.294 (Multiprocessing, P=3); best cold speedup 0.074 (Multiprocessing, P=2) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- PageRank, 20,000 nodes, Distributed (Dask): warm exec 0.7004 s at P=2 -> 0.8121 s at P=3 (speedup 0.052 vs 0.060).
- PageRank, 20,000 nodes, Multiprocessing: warm exec 0.0446 s at P=2 -> 0.0326 s at P=3 (speedup 1.294 vs 0.946).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
