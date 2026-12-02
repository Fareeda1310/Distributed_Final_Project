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
| 1 | Sequential * | 1 | n/a | n/a | 0.0813 | n/a | 0.0813 | 1.000 | PASS |
| 2 | Multiprocessing | 5 | 100000 | 0.5327 | 0.5314 | 0.0459 | 1.1170 | 0.073 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.5130 | 0.5547 | 0.0393 | 1.1174 | 0.073 | PASS |
| 4 | Multiprocessing | 6 | 83334 | 0.5601 | 0.5134 | 0.0538 | 1.1333 | 0.072 | PASS |
| 5 | Multiprocessing | 3 | 166667 | 0.5156 | 0.5815 | 0.0327 | 1.1394 | 0.071 | PASS |
| 6 | Multiprocessing | 2 | 250000 | 0.4883 | 0.6602 | 0.0310 | 1.1840 | 0.069 | PASS |
| 7 | Distributed (Dask) | 3 | 166667 | 1.3403 | 3.0232 | 0.2411 | 4.6024 | 0.018 | PASS |
| 8 | Distributed (Dask) | 2 | 250000 | 1.3288 | 3.0919 | 0.2210 | 4.6284 | 0.018 | PASS |
| 9 | Distributed (Dask) | 4 | 125000 | 1.4272 | 3.0890 | 0.2496 | 4.7770 | 0.017 | PASS |
| 10 | Distributed (Dask) | 5 | 100000 | 1.5048 | 3.1393 | 0.2577 | 4.8909 | 0.017 | PASS |
| 11 | Distributed (Dask) | 6 | 83334 | 1.6521 | 3.1497 | 0.3026 | 5.1331 | 0.016 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (0.0813 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Startup (s) | Execution (s) | Shutdown (s) | Total (s) | Speedup (cold) | Correct |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | n/a | 1.3928 | n/a | 1.3962 | 1.000 | PASS |
| 2 | Multiprocessing | 4 | 125000 | 0.5153 | 0.8748 | 0.0451 | 1.4390 | 0.970 | PASS |
| 3 | Multiprocessing | 5 | 100000 | 0.5279 | 0.8619 | 0.0495 | 1.4456 | 0.966 | PASS |
| 4 | Multiprocessing | 3 | 166667 | 0.4944 | 0.9178 | 0.0361 | 1.4506 | 0.962 | PASS |
| 5 | Multiprocessing | 6 | 83334 | 0.5505 | 0.8471 | 0.0588 | 1.4538 | 0.960 | PASS |
| 6 | Multiprocessing | 2 | 250000 | 0.4742 | 1.0307 | 0.0308 | 1.5305 | 0.912 | PASS |
| 7 | Distributed (Dask) | 2 | 250000 | 1.2755 | 1.7693 | 0.1249 | 3.1905 | 0.438 | PASS |
| 8 | Distributed (Dask) | 3 | 166667 | 1.3510 | 1.7919 | 0.1554 | 3.3141 | 0.421 | PASS |
| 9 | Distributed (Dask) | 4 | 125000 | 1.4375 | 1.7582 | 0.1955 | 3.4238 | 0.408 | PASS |
| 10 | Distributed (Dask) | 5 | 100000 | 1.4558 | 1.8138 | 0.2120 | 3.4901 | 0.400 | PASS |
| 11 | Distributed (Dask) | 6 | 83334 | 1.5568 | 1.8212 | 0.2323 | 3.6171 | 0.386 | PASS |

Best by Cold total time: **Sequential**, 1 worker(s) (1.3962 s).

## Warm Run Comparison

### Degree Centrality - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Sequential * | 1 | n/a | 0.0813 | 0.0813 | 1.000 | PASS |
| 2 | Multiprocessing | 6 | 83334 | 0.5151 | 0.5209 | 0.158 | PASS |
| 3 | Multiprocessing | 5 | 100000 | 0.5462 | 0.5524 | 0.149 | PASS |
| 4 | Multiprocessing | 4 | 125000 | 0.5493 | 0.5553 | 0.148 | PASS |
| 5 | Multiprocessing | 3 | 166667 | 0.5671 | 0.5725 | 0.143 | PASS |
| 6 | Multiprocessing | 2 | 250000 | 0.6107 | 0.6159 | 0.133 | PASS |
| 7 | Distributed (Dask) | 2 | 250000 | 3.0257 | 3.0467 | 0.027 | PASS |
| 8 | Distributed (Dask) | 3 | 166667 | 3.0292 | 3.0362 | 0.027 | PASS |
| 9 | Distributed (Dask) | 4 | 125000 | 3.0328 | 3.0402 | 0.027 | PASS |
| 10 | Distributed (Dask) | 5 | 100000 | 3.1409 | 3.1483 | 0.026 | PASS |
| 11 | Distributed (Dask) | 6 | 83334 | 3.1618 | 3.1688 | 0.026 | PASS |

Best by Warm execution time: **Sequential**, 1 worker(s) (0.0813 s).

### PageRank - 500,000 nodes

| Rank | Mode | Workers | Chunk | Execution (s) | Window (s) | Speedup (warm) | Correct |
|---|---|---|---|---|---|---|---|
| 1 | Multiprocessing * | 6 | 83334 | 0.8207 | 0.8239 | 1.697 | PASS |
| 2 | Multiprocessing | 5 | 100000 | 0.8558 | 0.8593 | 1.627 | PASS |
| 3 | Multiprocessing | 4 | 125000 | 0.8654 | 0.8693 | 1.609 | PASS |
| 4 | Multiprocessing | 3 | 166667 | 0.9159 | 0.9193 | 1.521 | PASS |
| 5 | Multiprocessing | 2 | 250000 | 1.0214 | 1.0250 | 1.364 | PASS |
| 6 | Sequential | 1 | n/a | 1.3928 | 1.3962 | 1.000 | PASS |
| 7 | Distributed (Dask) | 2 | 250000 | 1.7135 | 1.7195 | 0.813 | PASS |
| 8 | Distributed (Dask) | 3 | 166667 | 1.7305 | 1.7363 | 0.805 | PASS |
| 9 | Distributed (Dask) | 5 | 100000 | 1.7870 | 1.8005 | 0.779 | PASS |
| 10 | Distributed (Dask) | 4 | 125000 | 1.8014 | 1.8159 | 0.773 | PASS |
| 11 | Distributed (Dask) | 6 | 83334 | 1.8549 | 1.8618 | 0.751 | PASS |

Best by Warm execution time: **Multiprocessing**, 6 worker(s) (0.8207 s).
