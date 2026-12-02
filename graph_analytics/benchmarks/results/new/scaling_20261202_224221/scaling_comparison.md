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
| 1 | Sequential * | 1 | n/a | n/a | 0.0832 | n/a | 0.0832 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.4985 | 0.6868 | 0.0342 | 1.2303 | 0.068 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.5210 | 0.7526 | 0.0267 | 1.3048 | 0.064 | PASS |
| 4 | Distributed (Dask) | 2 | 250000 | 1.2958 | 3.2674 | 0.2175 | 4.7851 | 0.017 | PASS |
| 5 | Distributed (Dask) | 3 | 166667 | 1.3449 | 3.2963 | 0.2360 | 4.8776 | 0.017 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0832 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 166667 | 0.5029 | 1.0689 | 0.0382 | 1.6057 | 1.021 | PASS |
| 2 | Sequential | 1 | n/a | n/a | 1.6364 | n/a | 1.6398 | 1.000 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.4776 | 1.1852 | 0.0290 | 1.6943 | 0.968 | PASS |
| 4 | Distributed (Dask) | 2 | 250000 | 1.2838 | 1.8859 | 0.1468 | 3.3702 | 0.487 | PASS |
| 5 | Distributed (Dask) | 3 | 166667 | 1.3842 | 1.8755 | 0.1581 | 3.4557 | 0.475 | PASS |

Best by Cold total time: **Multiprocessing**, 3 worker(s) (1.6057 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0832 | 0.0832 | 1.000 | PASS |
| 2 | Multiprocessing | 3 | 166667 | 0.6777 | 0.6831 | 0.123 | PASS |
| 3 | Multiprocessing | 2 | 250000 | 0.7390 | 0.7433 | 0.113 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 3.1944 | 3.2012 | 0.026 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 3.2362 | 3.2424 | 0.026 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0832 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 3 | 166667 | 1.0449 | 1.0484 | 1.566 | PASS |
| 2 | Multiprocessing | 2 | 250000 | 1.1622 | 1.1664 | 1.408 | PASS |
| 3 | Sequential | 1 | n/a | 1.6364 | 1.6398 | 1.000 | PASS |
| 4 | Distributed (Dask) | 3 | 166667 | 1.8216 | 1.8276 | 0.898 | PASS |
| 5 | Distributed (Dask) | 2 | 250000 | 1.8963 | 1.9022 | 0.863 | PASS |

Best by Warm execution time: **Multiprocessing**, 3 worker(s) (1.0449 s).
