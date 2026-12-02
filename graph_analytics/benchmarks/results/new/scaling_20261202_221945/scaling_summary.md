# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [100000]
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
| Degree Centrality | 100,000 | Distributed (Dask) | 2 | 50000 | 0.029 | 0.009 | 0.014 | 0.004 | PASS |
| Degree Centrality | 100,000 | Distributed (Dask) | 3 | 33334 | 0.029 | 0.008 | 0.010 | 0.003 | PASS |
| Degree Centrality | 100,000 | Multiprocessing | 2 | 50000 | 0.154 | 0.027 | 0.077 | 0.013 | PASS |
| Degree Centrality | 100,000 | Multiprocessing | 3 | 33334 | 0.134 | 0.027 | 0.045 | 0.009 | PASS |
| PageRank | 100,000 | Distributed (Dask) | 2 | 50000 | 0.292 | 0.095 | 0.146 | 0.048 | PASS |
| PageRank | 100,000 | Distributed (Dask) | 3 | 33334 | 0.255 | 0.084 | 0.085 | 0.028 | PASS |
| PageRank | 100,000 | Multiprocessing | 2 | 50000 | 1.107 | 0.276 | 0.554 | 0.138 | PASS |
| PageRank | 100,000 | Multiprocessing | 3 | 33334 | 1.255 | 0.279 | 0.418 | 0.093 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 100,000 nodes: best warm speedup 0.154 (Multiprocessing, P=2); best cold speedup 0.027 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.
- PageRank, 100,000 nodes: best warm speedup 1.255 (Multiprocessing, P=3); best cold speedup 0.279 (Multiprocessing, P=3) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 100,000 nodes, Distributed (Dask): warm exec 0.6149 s at P=2 -> 0.6142 s at P=3 (speedup 0.029 vs 0.029).
- Degree Centrality, 100,000 nodes, Multiprocessing: warm exec 0.1151 s at P=2 -> 0.1317 s at P=3 (speedup 0.134 vs 0.154).
- PageRank, 100,000 nodes, Distributed (Dask): warm exec 0.6581 s at P=2 -> 0.7550 s at P=3 (speedup 0.255 vs 0.292).
- PageRank, 100,000 nodes, Multiprocessing: warm exec 0.1736 s at P=2 -> 0.1531 s at P=3 (speedup 1.255 vs 1.107).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
