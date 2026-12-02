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
| 1 | Sequential * | 1 | n/a | n/a | 0.0542 | n/a | 0.0546 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 6667 | 0.5430 | 0.0489 | 0.0390 | 0.6311 | 0.086 | PASS |
| 3 | Multiprocessing | 2 | 10000 | 0.6563 | 0.1192 | 0.0768 | 0.8528 | 0.064 | PASS |
| 4 | Distributed (Dask) | 3 | 6667 | 1.3392 | 0.7708 | 0.1569 | 2.2685 | 0.024 | PASS |
| 5 | Distributed (Dask) | 2 | 10000 | 1.5382 | 0.6463 | 0.1455 | 2.3318 | 0.023 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0546 s).

## Warm Run Comparison

### PageRank - 20,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 2 | 10000 | 0.0512 | 0.0515 | 1.057 | PASS |
| 2 | Multiprocessing | 3 | 6667 | 0.0516 | 0.0518 | 1.050 | PASS |
| 3 | Sequential | 1 | n/a | 0.0542 | 0.0546 | 1.000 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 0.6155 | 0.6169 | 0.088 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 0.7868 | 0.7882 | 0.069 | PASS |

Best by Warm execution time: **Multiprocessing**, 2 worker(s) (0.0512 s).
