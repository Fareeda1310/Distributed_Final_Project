# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### Degree Centrality - 100,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0177 | n/a | 0.0177 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 33334 | 0.5001 | 0.1113 | 0.0363 | 0.6467 | 0.027 | PASS |
| 3 | Multiprocessing | 2 | 50000 | 0.5010 | 0.1234 | 0.0285 | 0.6561 | 0.027 | PASS |
| 4 | Distributed (Dask) | 2 | 50000 | 1.2701 | 0.6157 | 0.1366 | 2.0180 | 0.009 | PASS |
| 5 | Distributed (Dask) | 3 | 33334 | 1.3395 | 0.6293 | 0.1729 | 2.1463 | 0.008 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0177 s).

### PageRank - 100,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.1922 | n/a | 0.1933 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 33334 | 0.4961 | 0.1599 | 0.0342 | 0.6937 | 0.279 | PASS |
| 3 | Multiprocessing | 2 | 50000 | 0.4837 | 0.1808 | 0.0268 | 0.7003 | 0.276 | PASS |
| 4 | Distributed (Dask) | 2 | 50000 | 1.2700 | 0.6214 | 0.1231 | 2.0277 | 0.095 | PASS |
| 5 | Distributed (Dask) | 3 | 33334 | 1.3738 | 0.7885 | 0.1466 | 2.3124 | 0.084 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.1933 s).

## Warm Run Comparison

### Degree Centrality - 100,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0177 | 0.0177 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 50000 | 0.1151 | 0.1161 | 0.154 | PASS |
| 3 | Multiprocessing | 3 | 33334 | 0.1317 | 0.1328 | 0.134 | PASS |
| 4 | Distributed (Dask) | 3 | 33334 | 0.6142 | 0.6166 | 0.029 | PASS |
| 5 | Distributed (Dask) | 2 | 50000 | 0.6149 | 0.6172 | 0.029 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0177 s).

### PageRank - 100,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 33334 | 0.1531 | 0.1540 | 1.255 | PASS |
| 2 | Multiprocessing | 2 | 50000 | 0.1736 | 0.1744 | 1.107 | PASS |
| 3 | Sequential | 1 | n/a | 0.1922 | 0.1933 | 1.000 | PASS |
| 4 | Distributed (Dask) | 2 | 50000 | 0.6581 | 0.6605 | 0.292 | PASS |
| 5 | Distributed (Dask) | 3 | 33334 | 0.7550 | 0.7583 | 0.255 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.1531 s).
