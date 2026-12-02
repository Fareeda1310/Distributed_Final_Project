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
| 1 | Sequential * | 1 | n/a | n/a | 0.0815 | n/a | 0.0815 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 250000 | 0.4891 | 0.6227 | 0.0295 | 1.1611 | 0.070 | PASS |
| 3 | Multiprocessing | 3 | 166667 | 0.5527 | 0.6262 | 0.0445 | 1.1976 | 0.068 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 1.5036 | 3.2275 | 0.2583 | 5.0063 | 0.016 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 2.2017 | 5.6547 | 0.3505 | 8.2837 | 0.010 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0815 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 1.4346 | n/a | 1.4378 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.5021 | 0.9761 | 0.0368 | 1.5354 | 0.936 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.4892 | 1.0356 | 0.0320 | 1.5512 | 0.927 | PASS |
| 4 | Distributed (Dask) | 2 | 250000 | 1.2840 | 1.7440 | 0.1171 | 3.1545 | 0.456 | PASS |
| 5 | Distributed (Dask) | 3 | 166667 | 1.3984 | 1.7850 | 0.1644 | 3.3667 | 0.427 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (1.4378 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0815 | 0.0815 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.5850 | 0.5918 | 0.139 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.6218 | 0.6275 | 0.131 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 3.0742 | 3.0895 | 0.027 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 5.5264 | 5.5344 | 0.015 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0815 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 166667 | 0.9192 | 0.9226 | 1.561 | PASS |
| 2 | Multiprocessing | 2 | 250000 | 1.0148 | 1.0184 | 1.414 | PASS |
| 3 | Sequential | 1 | n/a | 1.4346 | 1.4378 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 1.7034 | 1.7092 | 0.842 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 1.7313 | 1.7375 | 0.829 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.9192 s).
