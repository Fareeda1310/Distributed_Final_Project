# Scaling experiment: speedup and scaling summary

## Experiment settings

- sizes: [20000]
- algorithms: ['degree']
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
| Degree Centrality | 20,000 | Distributed (Dask) | 2 | 10000 | 0.020 | 0.002 | 0.010 | 7.74e-04 | PASS |
| Degree Centrality | 20,000 | Distributed (Dask) | 3 | 6667 | 0.019 | 0.001 | 0.006 | 4.37e-04 | PASS |
| Degree Centrality | 20,000 | Multiprocessing | 2 | 10000 | 0.138 | 0.004 | 0.069 | 0.002 | PASS |
| Degree Centrality | 20,000 | Multiprocessing | 3 | 6667 | 0.155 | 0.004 | 0.052 | 0.001 | PASS |

## Best parallel configuration per graph

- Degree Centrality, 20,000 nodes: best warm speedup 0.155 (Multiprocessing, P=3); best cold speedup 0.004 (Multiprocessing, P=2) - no parallel configuration beat Sequential in a Cold run.

## Scaling with graph size (median Warm execution time)

Only one graph size was measured, so no size-scaling analysis is possible.

## Scaling with worker count

- Degree Centrality, 20,000 nodes, Distributed (Dask): warm exec 0.1182 s at P=2 -> 0.1280 s at P=3 (speedup 0.019 vs 0.020).
- Degree Centrality, 20,000 nodes, Multiprocessing: warm exec 0.0174 s at P=2 -> 0.0155 s at P=3 (speedup 0.155 vs 0.138).

## Notes

- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters use the runner's `--dask-memory-limit`).
- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail (recorded as ERROR) or be skipped (SKIPPED).
- Every row's fingerprint (CSV) proves all modes ran on the same graph.
- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.
