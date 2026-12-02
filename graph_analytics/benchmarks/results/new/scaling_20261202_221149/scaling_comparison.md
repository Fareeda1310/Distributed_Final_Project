# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### PageRank - 20,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0413 | n/a | 0.0417 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 10000 | 0.5123 | 0.0508 | 0.0295 | 0.5903 | 0.071 | PASS |
| 3 | Multiprocessing | 3 | 6667 | 0.5293 | 0.0461 | 0.0405 | 0.6196 | 0.067 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 1.3409 | 0.6474 | 0.1508 | 2.1734 | 0.019 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 1.3934 | 0.8018 | 0.1582 | 2.3319 | 0.018 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0417 s).

## Warm Run Comparison

### PageRank - 20,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 6667 | 0.0330 | 0.0334 | 1.253 | PASS |
| 2 | Multiprocessing | 2 | 10000 | 0.0375 | 0.0380 | 1.104 | PASS |
| 3 | Sequential | 1 | n/a | 0.0413 | 0.0417 | 1.000 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 0.6771 | 0.6781 | 0.061 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 0.8056 | 0.8070 | 0.051 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.0330 s).
