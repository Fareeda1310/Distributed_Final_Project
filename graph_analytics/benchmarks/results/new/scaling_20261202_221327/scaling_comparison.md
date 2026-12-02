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
| 1 | Sequential * | 1 | n/a | n/a | 0.0422 | n/a | 0.0425 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 10000 | 0.5004 | 0.0477 | 0.0311 | 0.5767 | 0.074 | PASS |
| 3 | Multiprocessing | 3 | 6667 | 0.5748 | 0.0454 | 0.0382 | 0.6661 | 0.064 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 1.4431 | 0.6971 | 0.1504 | 2.2845 | 0.019 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 1.5366 | 0.7603 | 0.1742 | 2.4729 | 0.017 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0425 s).

## Warm Run Comparison

### PageRank - 20,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 6667 | 0.0326 | 0.0328 | 1.294 | PASS |
| 2 | Sequential | 1 | n/a | 0.0422 | 0.0425 | 1.000 | PASS |
| 3 | Multiprocessing | 2 | 10000 | 0.0446 | 0.0448 | 0.946 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 0.7004 | 0.7020 | 0.060 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 0.8121 | 0.8133 | 0.052 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.0326 s).
