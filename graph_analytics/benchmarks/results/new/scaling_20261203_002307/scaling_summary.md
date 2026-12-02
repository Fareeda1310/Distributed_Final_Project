# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [500000]
- algorithms: ['degree', 'pagerank']
- modes: ['multiprocessing', 'dask']
- workers: [4, 6]
- chunk_sizes: [None]
- repeats: 3
- structure: random
- avg_degree: 20.0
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
| Degree Centrality | 500,000 | Distributed (Dask) | 4 | 125000 | 0.014 | 0.010 | 0.003 | 0.002 | PASS |
| Degree Centrality | 500,000 | Distributed (Dask) | 6 | 83334 | 0.013 | 0.009 | 0.002 | 0.002 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 4 | 125000 | 0.073 | 0.046 | 0.018 | 0.012 | PASS |
| Degree Centrality | 500,000 | Multiprocessing | 6 | 83334 | 0.076 | 0.048 | 0.013 | 0.008 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 4 | 125000 | 0.794 | 0.513 | 0.199 | 0.128 | PASS |
| PageRank | 500,000 | Distributed (Dask) | 6 | 83334 | 0.792 | 0.374 | 0.132 | 0.062 | PASS |
| PageRank | 500,000 | Multiprocessing | 4 | 125000 | 1.467 | 1.090 | 0.367 | 0.273 | PASS |
| PageRank | 500,000 | Multiprocessing | 6 | 83334 | 1.639 | 1.141 | 0.273 | 0.190 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 500,000 nodes: best warm speedup 0.076 (Multiprocessing, P=6); best cold speedup 0.048 (Multiprocessing, P=6) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 500,000 nodes: best warm speedup 1.639 (Multiprocessing, P=6); best cold speedup 1.141 (Multiprocessing, P=6) - faster than Sequential.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 500,000 nodes, Distributed (Dask): warm exec 5.9097 s at P=4 -> 6.0737 s at P=6 (speedup 0.013 vs 0.014).
- Degree Centrality, 500,000 nodes, Multiprocessing: warm exec 1.1151 s at P=4 -> 1.0662 s at P=6 (speedup 0.076 vs 0.073).
- PageRank, 500,000 nodes, Distributed (Dask): warm exec 2.9133 s at P=4 -> 2.9232 s at P=6 (speedup 0.792 vs 0.794).
- PageRank, 500,000 nodes, Multiprocessing: warm exec 1.5776 s at P=4 -> 1.4121 s at P=6 (speedup 1.639 vs 1.467).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
