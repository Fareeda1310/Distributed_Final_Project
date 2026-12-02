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
| 2 | Multiprocessing | 2 | 125000 | 0.4953 | 0.2829 | 0.0255 | 0.8121 | 0.049 | PASS |
| 3 | Multiprocessing | 3 | 83334 | 0.5258 | 0.2639 | 0.0327 | 0.8290 | 0.048 | PASS |
| 4 | Distributed (Dask) | 2 | 125000 | 1.2845 | 1.5375 | 0.1653 | 3.0089 | 0.013 | PASS |
| 5 | Distributed (Dask) | 3 | 83334 | 1.3600 | 1.4919 | 0.1980 | 3.0640 | 0.013 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0401 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.6437 | n/a | 0.6454 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.5013 | 0.4420 | 0.0369 | 0.9810 | 0.658 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.4794 | 0.4955 | 0.0294 | 1.0058 | 0.642 | PASS |
| 4 | Distributed (Dask) | 2 | 125000 | 1.2312 | 1.2255 | 0.1341 | 2.5898 | 0.249 | PASS |
| 5 | Distributed (Dask) | 3 | 83334 | 1.4397 | 1.2865 | 0.1564 | 2.8759 | 0.224 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.6454 s).

## Warm Run Comparison

### Degree Centrality - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0401 | 0.0401 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.2581 | 0.2611 | 0.155 | PASS |
| 3 | Multiprocessing | 2 | 125000 | 0.2832 | 0.2860 | 0.142 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.4893 | 1.4943 | 0.027 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.5241 | 1.5282 | 0.026 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0401 s).

### PageRank - 250,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 2 | 125000 | 0.4843 | 0.4860 | 1.329 | PASS |
| 2 | Multiprocessing | 3 | 83334 | 0.5088 | 0.5105 | 1.265 | PASS |
| 3 | Sequential | 1 | n/a | 0.6437 | 0.6454 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 83334 | 1.2702 | 1.2738 | 0.507 | PASS |
| 5 | Distributed (Dask) | 2 | 125000 | 1.2756 | 1.2795 | 0.505 | PASS |

Best by Warm execution time: **Multiprocessing**, 2 worker(s) (0.4843 s).
