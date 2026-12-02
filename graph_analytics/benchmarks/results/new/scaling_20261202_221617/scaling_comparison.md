# Scaling experiment: Cold and Warm comparison

All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and never against each other. `*` marks the best correct configuration of a table.

**Definitions (the protocol of `timed_runs.py`, which the runner calls)**

- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no resources (`n/a`, not 0).
- **Warm** = Execution only, on a resource that already existed and was verified ready before the measured window; the repeats of one configuration share that resource. Window = wall clock of the measured call (>= Execution).
- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.
- Sequential: one set of repeats serves both tables (identical operation, no resources).
- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's `--dask-memory-limit`.

## Cold Run Comparison

### Degree Centrality - 50,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0228 | n/a | 0.0228 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 16667 | 0.7953 | 0.1065 | 0.0565 | 0.9785 | 0.023 | PASS |
| 3 | Multiprocessing | 2 | 25000 | 0.8606 | 0.1154 | 0.0477 | 1.0039 | 0.023 | PASS |
| 4 | Distributed (Dask) | 3 | 16667 | 1.4198 | 0.3088 | 0.1683 | 1.9347 | 0.012 | PASS |
| 5 | Distributed (Dask) | 2 | 25000 | 1.6977 | 0.3524 | 0.1460 | 2.1541 | 0.011 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0228 s).

### PageRank - 50,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 0.0853 | n/a | 0.0859 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 25000 | 0.5089 | 0.0941 | 0.0296 | 0.6422 | 0.134 | PASS |
| 3 | Multiprocessing | 3 | 16667 | 0.5527 | 0.0852 | 0.0361 | 0.6743 | 0.127 | PASS |
| 4 | Distributed (Dask) | 2 | 25000 | 1.3494 | 0.6151 | 0.1333 | 2.1235 | 0.040 | PASS |
| 5 | Distributed (Dask) | 3 | 16667 | 1.3480 | 0.6789 | 0.1597 | 2.2150 | 0.039 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0859 s).

## Warm Run Comparison

### Degree Centrality - 50,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0228 | 0.0228 | 1.000 | PASS |
| 2 | Multiprocessing | 2 | 25000 | 0.0829 | 0.0835 | 0.275 | PASS |
| 3 | Multiprocessing | 3 | 16667 | 0.0957 | 0.0964 | 0.238 | PASS |
| 4 | Distributed (Dask) | 2 | 25000 | 0.3073 | 0.3091 | 0.074 | PASS |
| 5 | Distributed (Dask) | 3 | 16667 | 0.3186 | 0.3206 | 0.071 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0228 s).

### PageRank - 50,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 16667 | 0.0796 | 0.0801 | 1.072 | PASS |
| 2 | Sequential | 1 | n/a | 0.0853 | 0.0859 | 1.000 | PASS |
| 3 | Multiprocessing | 2 | 25000 | 0.0877 | 0.0881 | 0.973 | PASS |
| 4 | Distributed (Dask) | 2 | 25000 | 0.6154 | 0.6170 | 0.139 | PASS |
| 5 | Distributed (Dask) | 3 | 16667 | 0.7255 | 0.7275 | 0.118 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (0.0796 s).
