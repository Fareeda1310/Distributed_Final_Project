# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0814 | n/a | 0.0814 | 1.000 | PASS |
| 2 | Multiprocessing | 6 | 83334 | 0.5631 | 1.0601 | 0.0537 | 1.6796 | 0.048 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.5317 | 1.1814 | 0.0435 | 1.7616 | 0.046 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 1.5260 | 6.1666 | 0.3780 | 8.1444 | 0.010 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 1.9879 | 6.2728 | 0.4047 | 8.6757 | 0.009 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0814 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 6 | 83334 | 0.5866 | 1.4213 | 0.0600 | 2.0323 | 1.141 | PASS |
| 2 | Multiprocessing | 4 | 125000 | 0.5746 | 1.4939 | 0.0486 | 2.1270 | 1.090 | PASS |
| 3 | Sequential | 1 | n/a | n/a | 2.3146 | n/a | 2.3190 | 1.000 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 1.5912 | 2.6477 | 0.2330 | 4.5164 | 0.513 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 2.7589 | 3.1689 | 0.2857 | 6.2003 | 0.374 | PASS |

Best by Cold total time: **Multiprocessing**, 6 worker(s) (2.0323 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0814 | 0.0814 | 1.000 | PASS |
| 2 | Multiprocessing | 6 | 83334 | 1.0662 | 1.0708 | 0.076 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 1.1151 | 1.1198 | 0.073 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 5.9097 | 5.9161 | 0.014 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 6.0737 | 6.0804 | 0.013 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0814 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 6 | 83334 | 1.4121 | 1.4162 | 1.639 | PASS |
| 2 | Multiprocessing | 4 | 125000 | 1.5776 | 1.5819 | 1.467 | PASS |
| 3 | Sequential | 1 | n/a | 2.3146 | 2.3190 | 1.000 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 2.9133 | 2.9239 | 0.794 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 2.9232 | 2.9351 | 0.792 | PASS |

Best by Warm execution time: **Multiprocessing**, 6 worker(s) (1.4121 s).
