# Graph Analytics (Member 3): benchmark report

Generated from the retained runs in `graph_analytics/benchmarks/results/new/` (CSV + metadata JSON); the combined table is `graph_analytics/benchmarks/results/summary.csv`. Every number below was read from those files; nothing was re-measured, estimated or extrapolated for this report.

## 1. What was measured

* **Machine** (identical in all 13 runs): Windows-11-10.0.26300-SP0, Python 3.13.0, 8 physical / 16 logical cores, 7.82 GB RAM, numpy kernel (NumPy 2.4.0rc1, Dask 2026.11.0).
* **Settings** (identical in all runs): average degree 10, seed 42, damping 0.85, tolerance 1e-06, max iterations 100, Dask memory limit 1GB, default chunk size.
* **Graph sizes:** 20,000, 50,000, 100,000, 250,000, 500,000 nodes. **Structures:** random (all sizes), power_law and community (250,000 and 500,000 nodes).
* **Algorithms and modes:** Degree Centrality and PageRank, each Sequential, Multiprocessing and Dask.
* **Workers:** 2 and 3 in every run; 2 to 6 only in the 500,000-node community run (`225337`).
* **Repeats:** 5 in every run except the first 20,000-node PageRank run (`221003`, 1 repeat). Medians are reported.
* **Not measured:** 1,000,000 nodes (no result exists, so none is shown), any average degree other than 10, 8 workers, non-default chunk sizes.
* **Correctness:** 122 result rows, all PASS, max absolute difference from Sequential = 0.0. No run recorded a problem or a skipped size. Graph fingerprints are identical across runs of the same size and structure.

Timing definitions (from `scaling_benchmark.py`): **warm** = the algorithm only, on workers that already exist (`warm_exec_median_s`, `speedup_warm`). **cold** = workers created, used once and closed inside the measurement, i.e. the end-to-end cost (`cold_total_s`, `speedup_cold`). Speedup = Sequential time / mode time, so a value below 1 means slower than Sequential; efficiency = speedup / workers.

## 2. Run index

13 runs are retained. When several runs cover the same size, structure and algorithm, the latest run with the most repeats is the **primary** source for every table in this report; the others are marked **earlier** and appear only in section 7.

| run | nodes | structure | algorithms | workers | repeats | role |
|---|---|---|---|---|---|---|
| 20261202_221003 | 20,000 | random | pagerank | 2,3 | 1 | earlier |
| 20261202_221149 | 20,000 | random | pagerank | 2,3 | 5 | earlier |
| 20261202_221327 | 20,000 | random | pagerank | 2,3 | 5 | primary |
| 20261202_221502 | 20,000 | random | degree | 2,3 | 5 | primary |
| 20261202_221617 | 50,000 | random | degree, pagerank | 2,3 | 5 | primary |
| 20261202_221945 | 100,000 | random | degree, pagerank | 2,3 | 5 | primary |
| 20261202_222330 | 250,000 | random | degree, pagerank | 2,3 | 5 | primary |
| 20261202_222751 | 250,000 | power_law | degree, pagerank | 2,3 | 5 | primary |
| 20261202_223127 | 250,000 | community | degree, pagerank | 2,3 | 5 | primary |
| 20261202_223610 | 500,000 | random | degree, pagerank | 2,3 | 5 | primary |
| 20261202_224221 | 500,000 | power_law | degree, pagerank | 2,3 | 5 | primary |
| 20261202_224707 | 500,000 | community | degree, pagerank | 2,3 | 5 | earlier |
| 20261202_225337 | 500,000 | community | degree, pagerank | 2,3,4,5,6 | 5 | primary |

## 3. PageRank worker scaling: 500,000 nodes, community graph

Sequential: 1.393 s (21 iterations).

| mode | workers | startup_s | warm_exec_s | cold_total_s | speedup_warm | speedup_cold | efficiency_warm |
|---|---|---|---|---|---|---|---|
| dask | 2 | 1.275 | 1.713 | 3.191 | 0.813 | 0.438 | 0.406 |
| dask | 3 | 1.351 | 1.731 | 3.314 | 0.805 | 0.421 | 0.268 |
| dask | 4 | 1.437 | 1.801 | 3.424 | 0.773 | 0.408 | 0.193 |
| dask | 5 | 1.456 | 1.787 | 3.490 | 0.779 | 0.400 | 0.156 |
| dask | 6 | 1.557 | 1.855 | 3.617 | 0.751 | 0.386 | 0.125 |
| multiprocessing | 2 | 0.474 | 1.021 | 1.530 | 1.364 | 0.912 | 0.682 |
| multiprocessing | 3 | 0.494 | 0.916 | 1.451 | 1.521 | 0.962 | 0.507 |
| multiprocessing | 4 | 0.515 | 0.865 | 1.439 | 1.609 | 0.970 | 0.402 |
| multiprocessing | 5 | 0.528 | 0.856 | 1.446 | 1.627 | 0.966 | 0.325 |
| multiprocessing | 6 | 0.550 | 0.821 | 1.454 | 1.697 | 0.960 | 0.283 |

* **Algorithm time (warm):** multiprocessing is faster than Sequential at every worker count (speedup 1.36 to 1.70); Dask is slower (speedup 0.75 to 0.81).
* **End-to-end (cold), on this graph:** multiprocessing is just under break-even at every worker count (speedup 0.91 to 0.97) and Dask is far below it (0.39 to 0.44). This is the community graph only; the other structures differ slightly (section 6). Start-up costs about 0.47 to 0.55 s for multiprocessing and 1.28 to 1.56 s for Dask.
* **More workers help only slightly:** multiprocessing warm speedup rises from 1.36 (2 workers) to 1.70 (6 workers) while efficiency falls from 0.68 to 0.28. The measurements do not isolate why.

## 4. Degree Centrality worker scaling: 500,000 nodes, community graph

Sequential: 0.081 s.

| mode | workers | warm_exec_s | cold_total_s | speedup_warm | speedup_cold |
|---|---|---|---|---|---|
| dask | 2 | 3.026 | 4.628 | 0.027 | 0.018 |
| dask | 3 | 3.029 | 4.602 | 0.027 | 0.018 |
| dask | 4 | 3.033 | 4.777 | 0.027 | 0.017 |
| dask | 5 | 3.141 | 4.891 | 0.026 | 0.017 |
| dask | 6 | 3.162 | 5.133 | 0.026 | 0.016 |
| multiprocessing | 2 | 0.611 | 1.184 | 0.133 | 0.069 |
| multiprocessing | 3 | 0.567 | 1.139 | 0.143 | 0.071 |
| multiprocessing | 4 | 0.549 | 1.117 | 0.148 | 0.073 |
| multiprocessing | 5 | 0.546 | 1.117 | 0.149 | 0.073 |
| multiprocessing | 6 | 0.515 | 1.133 | 0.158 | 0.072 |

Degree Centrality is a single pass over the neighbour counts, so the Sequential run is already very short and parallel overhead dominates: over all primary runs, multiprocessing warm speedup is 0.10 to 0.27 and Dask 0.02 to 0.07; end-to-end speedup never exceeds 0.07 (multiprocessing) or 0.02 (Dask).

## 5. Effect of graph size (random graphs, 3 workers)

**PageRank**

| nodes | seq_s | mp3_warm_s | mp3_cold_s | dask3_warm_s | dask3_cold_s | mp_speedup_warm | mp_speedup_cold | dask_speedup_warm | dask_speedup_cold |
|---|---|---|---|---|---|---|---|---|---|
| 20,000 | 0.042 | 0.033 | 0.666 | 0.812 | 2.473 | 1.294 | 0.064 | 0.052 | 0.017 |
| 50,000 | 0.085 | 0.080 | 0.674 | 0.726 | 2.215 | 1.072 | 0.127 | 0.118 | 0.039 |
| 100,000 | 0.192 | 0.153 | 0.694 | 0.755 | 2.312 | 1.255 | 0.279 | 0.255 | 0.084 |
| 250,000 | 0.631 | 0.439 | 1.020 | 1.073 | 2.587 | 1.438 | 0.621 | 0.588 | 0.245 |
| 500,000 | 1.431 | 1.092 | 1.567 | 1.787 | 3.487 | 1.311 | 0.915 | 0.801 | 0.411 |

**Degree Centrality**

| nodes | seq_s | mp3_warm_s | mp3_cold_s | dask3_warm_s | dask3_cold_s | mp_speedup_warm | mp_speedup_cold | dask_speedup_warm | dask_speedup_cold |
|---|---|---|---|---|---|---|---|---|---|
| 20,000 | 0.002 | 0.015 | 0.600 | 0.128 | 1.842 | 0.155 | 0.004 | 0.019 | 0.001 |
| 50,000 | 0.023 | 0.096 | 0.978 | 0.319 | 1.935 | 0.238 | 0.023 | 0.071 | 0.012 |
| 100,000 | 0.018 | 0.132 | 0.647 | 0.614 | 2.146 | 0.134 | 0.027 | 0.029 | 0.008 |
| 250,000 | 0.041 | 0.385 | 0.965 | 1.524 | 3.153 | 0.106 | 0.042 | 0.027 | 0.013 |
| 500,000 | 0.083 | 0.700 | 1.240 | 3.269 | 4.994 | 0.118 | 0.067 | 0.025 | 0.017 |

* PageRank end-to-end speedup improves steadily with size (multiprocessing 0.06 at 20,000 nodes to 0.92 at 500,000; Dask 0.02 to 0.41) because the fixed start-up cost is spread over more work. On random graphs it is still below 1 at the largest measured size (0.92 at 500,000 nodes). Across all measured PageRank configurations, multiprocessing end-to-end speedup exceeds 1 in exactly one: the 500,000-node power_law graph with 3 workers (1.021; see section 6). Dask's end-to-end speedup never exceeds 0.49 in any configuration.
* The crossover on algorithm time (warm speedup above 1) is already present for multiprocessing from 20,000 nodes; Dask's warm speedup stays below 1 up to 500,000 nodes (0.80 at the largest size, still rising).
* Degree Centrality shows no crossover at any measured size.

## 6. Effect of graph structure (500,000 nodes, 3 workers)

**PageRank**

| structure | seq_s | mp3_speedup_warm | mp3_speedup_cold | dask3_speedup_warm | dask3_speedup_cold |
|---|---|---|---|---|---|
| random | 1.431 | 1.311 | 0.915 | 0.801 | 0.411 |
| power_law | 1.636 | 1.566 | 1.021 | 0.898 | 0.475 |
| community | 1.393 | 1.521 | 0.962 | 0.805 | 0.421 |

**Degree Centrality**

| structure | seq_s | mp3_speedup_warm | mp3_speedup_cold | dask3_speedup_warm | dask3_speedup_cold |
|---|---|---|---|---|---|
| random | 0.083 | 0.118 | 0.067 | 0.025 | 0.017 |
| power_law | 0.083 | 0.123 | 0.068 | 0.026 | 0.017 |
| community | 0.081 | 0.143 | 0.071 | 0.027 | 0.018 |

PageRank end-to-end (cold) speedup of multiprocessing at 500,000 nodes, 3 workers, by structure: **random 0.915, power_law 1.021, community 0.962**. So the structures do differ: only power_law is above 1.0, and random and community are below it. Two cautions apply. First, power_law's margin over 1.0 is about 2%, smaller than the up-to-7% spread between repeated runs in section 7 (single-repeat run excluded), so it is best read as roughly break-even, not as a clear end-to-end win; likewise random and community are slightly below break-even, not clearly losing. Second, the ratio depends on the Sequential baseline too, which is slowest on power_law (1.636 s versus 1.431 s random and 1.393 s community). With 2 workers all three structures are below 1 (0.873 random, 0.968 power_law, 0.912 community). Algorithm-time (warm) speedups are above 1 for all three structures. Dask is below 1 end-to-end on all of them (0.41 to 0.47).

## 7. Run-to-run consistency of overlapping runs

Same configuration measured more than once (3 workers shown). The primary run is the one used above.

| configuration | run | role | repeats | seq_s | mp3_warm_s | mp3_cold_s |
|---|---|---|---|---|---|---|
| 20,000 random pagerank | 20261202_221003 | earlier | 1 | 0.054 | 0.052 | 0.631 |
| 20,000 random pagerank | 20261202_221149 | earlier | 5 | 0.041 | 0.033 | 0.620 |
| 20,000 random pagerank | 20261202_221327 | primary | 5 | 0.042 | 0.033 | 0.666 |
| 500,000 community degree | 20261202_224707 | earlier | 5 | 0.082 | 0.585 | 1.198 |
| 500,000 community degree | 20261202_225337 | primary | 5 | 0.081 | 0.567 | 1.139 |
| 500,000 community pagerank | 20261202_224707 | earlier | 5 | 1.435 | 0.919 | 1.535 |
| 500,000 community pagerank | 20261202_225337 | primary | 5 | 1.393 | 0.916 | 1.451 |

## 8. Limits of these results

* One machine (8 physical cores, 7.82 GB RAM); results do not transfer to other hardware.
* One density (average degree 10) and one seed.
* No 1,000,000-node measurement exists in the retained runs.
* The multi-worker study (2 to 6 workers) covers one configuration only (500,000 nodes, community graph); other sizes and structures were measured at 2 and 3 workers.
* Medians over 5 repeats; the retained overlapping runs show the spread (section 7).
