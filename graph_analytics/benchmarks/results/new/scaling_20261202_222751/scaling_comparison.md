# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### Degree Centrality - 250,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0401 | n/a | 0.0401 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.5248 | 0.3394 | 0.0391 | 0.9080 | 0.044 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.5042 | 0.3696 | 0.0262 | 0.9125 | 0.044 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.3360 | 1.5640 | 0.1861 | 3.0776 | 0.013 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.3132 | 1.6208 | 0.1752 | 3.0935 | 0.013 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0401 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.6918 | n/a | 0.6934 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.5027 | 0.5099 | 0.0372 | 1.0453 | 0.663 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.4860 | 0.5345 | 0.0272 | 1.0476 | 0.662 | PASS |
| 4 | Distributed (Dask) | 2 | 125000 | 1.2957 | 1.1932 | 0.1337 | 2.6277 | 0.264 | PASS |
| 5 | Distributed (Dask) | 3 | 83334 | 1.3682 | 1.2136 | 0.1609 | 2.7459 | 0.253 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.6934 s).

## Warm Run Comparison

### Degree Centrality - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0401 | 0.0401 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.3095 | 0.3120 | 0.130 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.3409 | 0.3431 | 0.118 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.5612 | 1.5649 | 0.026 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.5694 | 1.5728 | 0.026 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0401 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 83334 | 0.5029 | 0.5047 | 1.376 | PASS |
| 2 | Multiprocessing | 2 | 125000 | 0.5321 | 0.5339 | 1.300 | PASS |
| 3 | Sequential | 1 | n/a | 0.6918 | 0.6934 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.1909 | 1.1951 | 0.581 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.2189 | 1.2224 | 0.568 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.5029 s).
