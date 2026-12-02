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
| 1 | Sequential * | 1 | n/a | n/a | 0.0407 | n/a | 0.0408 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 125000 | 0.5413 | 0.3885 | 0.0309 | 0.9563 | 0.043 | PASS |
| 3 | Multiprocessing | 3 | 83334 | 0.5599 | 0.3731 | 0.0390 | 0.9651 | 0.042 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.4001 | 1.5656 | 0.1832 | 3.1534 | 0.013 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.4075 | 1.6306 | 0.1725 | 3.2659 | 0.012 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0408 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.6313 | n/a | 0.6330 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.5184 | 0.4648 | 0.0369 | 1.0198 | 0.621 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.5009 | 0.5018 | 0.0297 | 1.0312 | 0.614 | PASS |
| 4 | Distributed (Dask) | 2 | 125000 | 1.3337 | 1.1016 | 0.1350 | 2.5224 | 0.251 | PASS |
| 5 | Distributed (Dask) | 3 | 83334 | 1.3398 | 1.0913 | 0.1530 | 2.5874 | 0.245 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.6330 s).

## Warm Run Comparison

### Degree Centrality - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0407 | 0.0408 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 125000 | 0.3826 | 0.3854 | 0.106 | PASS |
| 3 | Multiprocessing | 3 | 83334 | 0.3853 | 0.3886 | 0.106 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.5244 | 1.5285 | 0.027 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.5699 | 1.5745 | 0.026 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0407 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 83334 | 0.4390 | 0.4408 | 1.438 | PASS |
| 2 | Multiprocessing | 2 | 125000 | 0.5631 | 0.5649 | 1.121 | PASS |
| 3 | Sequential | 1 | n/a | 0.6313 | 0.6330 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.0730 | 1.0769 | 0.588 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.1042 | 1.1076 | 0.572 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.4390 s).
