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
| 1 | Sequential * | 1 | n/a | n/a | 0.0824 | n/a | 0.0824 | 1.000 | PASS |
| 2 | Multiprocessing | 6 | 83334 | 0.5660 | 0.4479 | 0.0544 | 1.0675 | 0.077 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.5341 | 0.5008 | 0.0405 | 1.0807 | 0.076 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 1.4580 | 2.1594 | 0.2236 | 3.8359 | 0.021 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 1.6031 | 2.2674 | 0.2886 | 4.1686 | 0.020 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0824 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 6 | 83334 | 0.8198 | 1.2859 | 0.0756 | 2.1644 | 1.108 | PASS |
| 2 | Sequential | 1 | n/a | n/a | 2.3948 | n/a | 2.3991 | 1.000 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.9213 | 2.1259 | 0.0883 | 3.1145 | 0.770 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 1.6495 | 2.3335 | 0.1955 | 4.2466 | 0.565 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 2.7088 | 3.1627 | 0.2693 | 6.1399 | 0.391 | PASS |

Best by Cold total time: **Multiprocessing**, 6 worker(s) (2.1644 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0824 | 0.0824 | 1.000 | PASS |
| 2 | Multiprocessing | 6 | 83334 | 0.4504 | 0.4555 | 0.183 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.4771 | 0.4819 | 0.173 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 2.1138 | 2.1203 | 0.039 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 2.1704 | 2.1774 | 0.038 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0824 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 6 | 83334 | 1.3578 | 1.3616 | 1.764 | PASS |
| 2 | Multiprocessing | 4 | 125000 | 1.4519 | 1.4557 | 1.649 | PASS |
| 3 | Sequential | 1 | n/a | 2.3948 | 2.3991 | 1.000 | PASS |
| 4 | Distributed (Dask) | 4 | 125000 | 3.0827 | 3.0914 | 0.777 | PASS |
| 5 | Distributed (Dask) | 6 | 83334 | 3.1320 | 3.1399 | 0.765 | PASS |

Best by Warm execution time: **Multiprocessing**, 6 worker(s) (1.3578 s).
