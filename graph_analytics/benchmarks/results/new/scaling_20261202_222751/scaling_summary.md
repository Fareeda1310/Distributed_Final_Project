# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [250000]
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
| Degree Centrality | 250,000 | Distributed (Dask) | 2 | 125000 | 0.026 | 0.013 | 0.013 | 0.006 | PASS |
| Degree Centrality | 250,000 | Distributed (Dask) | 3 | 83334 | 0.026 | 0.013 | 0.009 | 0.004 | PASS |
| Degree Centrality | 250,000 | Multiprocessing | 2 | 125000 | 0.118 | 0.044 | 0.059 | 0.022 | PASS |
| Degree Centrality | 250,000 | Multiprocessing | 3 | 83334 | 0.130 | 0.044 | 0.043 | 0.015 | PASS |
| PageRank | 250,000 | Distributed (Dask) | 2 | 125000 | 0.568 | 0.264 | 0.284 | 0.132 | PASS |
| PageRank | 250,000 | Distributed (Dask) | 3 | 83334 | 0.581 | 0.253 | 0.194 | 0.084 | PASS |
| PageRank | 250,000 | Multiprocessing | 2 | 125000 | 1.300 | 0.662 | 0.650 | 0.331 | PASS |
| PageRank | 250,000 | Multiprocessing | 3 | 83334 | 1.376 | 0.663 | 0.459 | 0.221 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 250,000 nodes: best warm speedup 0.130 (Multiprocessing, P=3); best cold speedup 0.044 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 250,000 nodes: best warm speedup 1.376 (Multiprocessing, P=3); best cold speedup 0.663 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 250,000 nodes, Distributed (Dask): warm exec 1.5694 s at P=2 -> 1.5612 s at P=3 (speedup 0.026 vs 0.026).
- Degree Centrality, 250,000 nodes, Multiprocessing: warm exec 0.3409 s at P=2 -> 0.3095 s at P=3 (speedup 0.130 vs 0.118).
- PageRank, 250,000 nodes, Distributed (Dask): warm exec 1.2189 s at P=2 -> 1.1909 s at P=3 (speedup 0.581 vs 0.568).
- PageRank, 250,000 nodes, Multiprocessing: warm exec 0.5321 s at P=2 -> 0.5029 s at P=3 (speedup 1.376 vs 1.300).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
