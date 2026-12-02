# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### Degree Centrality - 20,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0024 | n/a | 0.0024 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 10000 | 0.5145 | 0.0184 | 0.0311 | 0.5731 | 0.004 | PASS |
| 3 | Multiprocessing | 3 | 6667 | 0.5461 | 0.0175 | 0.0356 | 0.5997 | 0.004 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 1.2960 | 0.1280 | 0.1348 | 1.5603 | 0.002 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 1.5121 | 0.1281 | 0.1926 | 1.8423 | 0.001 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0024 s).

## Warm Run Comparison

### Degree Centrality - 20,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0024 | 0.0024 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 6667 | 0.0155 | 0.0157 | 0.155 | PASS |
| 3 | Multiprocessing | 2 | 10000 | 0.0174 | 0.0176 | 0.138 | PASS |
| 4 | Distributed (Dask) | 2 | 10000 | 0.1182 | 0.1191 | 0.020 | PASS |
| 5 | Distributed (Dask) | 3 | 6667 | 0.1280 | 0.1299 | 0.019 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0024 s).
