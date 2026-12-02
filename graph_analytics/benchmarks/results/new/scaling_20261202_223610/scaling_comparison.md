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
| 1 | Sequential * | 1 | n/a | n/a | 0.0825 | n/a | 0.0825 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.5010 | 0.7031 | 0.0329 | 1.2396 | 0.067 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.5288 | 0.7867 | 0.0268 | 1.3300 | 0.062 | PASS |
| 4 | Distributed (Dask) | 2 | 250000 | 1.3442 | 3.3368 | 0.2255 | 4.8782 | 0.017 | PASS |
| 5 | Distributed (Dask) | 3 | 166667 | 1.3844 | 3.3938 | 0.2378 | 4.9938 | 0.017 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0825 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 1.4313 | n/a | 1.4348 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.4979 | 1.0284 | 0.0350 | 1.5673 | 0.915 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.4786 | 1.1350 | 0.0292 | 1.6441 | 0.873 | PASS |
| 4 | Distributed (Dask) | 2 | 250000 | 1.3240 | 2.0030 | 0.1426 | 3.4490 | 0.416 | PASS |
| 5 | Distributed (Dask) | 3 | 166667 | 1.3571 | 1.9400 | 0.1551 | 3.4875 | 0.411 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (1.4348 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0825 | 0.0825 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.6996 | 0.7054 | 0.118 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.7972 | 0.8030 | 0.104 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 3.2694 | 3.2764 | 0.025 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 3.2767 | 3.2831 | 0.025 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0825 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 166667 | 1.0920 | 1.0953 | 1.311 | PASS |
| 2 | Multiprocessing | 2 | 250000 | 1.1249 | 1.1286 | 1.272 | PASS |
| 3 | Sequential | 1 | n/a | 1.4313 | 1.4348 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 1.7867 | 1.7929 | 0.801 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 2.0004 | 2.0066 | 0.716 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (1.0920 s).
