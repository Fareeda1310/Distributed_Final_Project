# K-Means Benchmark Report (Problem 1: Large-Scale K-Means)

_Generated automatically from `kmeans_results.csv`. Do not edit by hand: the file is regenerated after every benchmark save._

## 1. Project and experiment overview

Problem 1 clusters a large synthetic investor dataset with K-Means, implemented three ways that share the same algorithm and the same initial centroids: **Sequential** (single process), **Multiprocessing** (a pool of worker processes) and **Dask** (a `LocalCluster`). The experiment measures how each mode behaves as the dataset grows and whether parallelism pays off once worker start-up is counted.

Column definitions (existing timing definitions, unchanged):

- **Execution Time**: the K-Means fit loop (data transfer + computation); excludes worker start-up.
- **Startup Time**: bringing up the workers (process pool or Dask cluster); 0 for Sequential.
- **Total Time**: Startup Time + Execution Time (end-to-end cost).
- **Speedup**: Sequential Total Time / the mode's Total Time (Sequential = 1.0). Values below 1.0 mean the mode was slower end-to-end than Sequential.
- **Inertia**: final sum of squared distances to the assigned centroids.

## 2. Tested dataset sizes

Dataset sizes with recorded results: **10,000** rows, **100,000** rows, **1,000,000** rows.

Results for the 1,000,000-row experiment are present in the CSV.

## 3. Benchmark results per dataset size

When a size was measured more than once, the most recent record is shown here; every record is listed in section 8.

### 10,000 rows

| Mode | Iterations | Converged | Execution (s) | Startup (s) | Total (s) | Inertia | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 9 | True | 0.040209 | 0.000000 | 0.040209 | 16802.940174 | 1.000000 |
| Multiprocessing | 9 | True | 0.020192 | 4.210616 | 4.230808 | 16802.940174 | 0.009504 |
| Dask | 9 | True | 0.316369 | 1.225622 | 1.541991 | 16802.940174 | 0.026076 |

### 100,000 rows

| Mode | Iterations | Converged | Execution (s) | Startup (s) | Total (s) | Inertia | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 52 | True | 1.405486 | 0.000000 | 1.405486 | 194899.864701 | 1.000000 |
| Multiprocessing | 52 | True | 0.428798 | 4.151684 | 4.580482 | 194899.864701 | 0.306842 |
| Dask | 52 | True | 2.002718 | 1.189701 | 3.192419 | 194899.864701 | 0.440257 |

### 1,000,000 rows

| Mode | Iterations | Converged | Execution (s) | Startup (s) | Total (s) | Inertia | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sequential | 11 | True | 3.201756 | 0.000000 | 3.201756 | 1684452.398899 | 1.000000 |
| Multiprocessing | 11 | True | 0.992376 | 3.998087 | 4.990463 | 1684452.398899 | 0.641575 |
| Dask | 11 | True | 1.495959 | 1.116719 | 2.612678 | 1684452.398899 | 1.225469 |

## 4. Performance comparison: Sequential vs Multiprocessing vs Dask

| Dataset size | Fastest by execution time | Fastest by total time | Multiprocessing total / Sequential total | Dask total / Sequential total |
|---|---:|---:|---:|---:|
| 10,000 | Multiprocessing | Sequential | 105.2x | 38.3x |
| 100,000 | Multiprocessing | Sequential | 3.3x | 2.3x |
| 1,000,000 | Multiprocessing | Dask | 1.6x | 0.8x |

- **10,000 rows:** execution-only speedup vs Sequential is 1.99x for Multiprocessing and 0.13x for Dask; end-to-end (Speedup column) it is 0.010x and 0.026x.
- **100,000 rows:** execution-only speedup vs Sequential is 3.28x for Multiprocessing and 0.70x for Dask; end-to-end (Speedup column) it is 0.307x and 0.440x.
- **1,000,000 rows:** execution-only speedup vs Sequential is 3.23x for Multiprocessing and 2.14x for Dask; end-to-end (Speedup column) it is 0.642x and 1.225x.

## 5. Execution time versus startup overhead

Share of Total Time spent on worker start-up (Startup / Total). Sequential has no start-up.

| Dataset size | Mode | Execution (s) | Startup (s) | Startup share of total | Startup / execution |
|---|---|---:|---:|---:|---:|
| 10,000 | Multiprocessing | 0.020192 | 4.210616 | 99.5% | 208.5x |
| 10,000 | Dask | 0.316369 | 1.225622 | 79.5% | 3.9x |
| 100,000 | Multiprocessing | 0.428798 | 4.151684 | 90.6% | 9.7x |
| 100,000 | Dask | 2.002718 | 1.189701 | 37.3% | 0.6x |
| 1,000,000 | Multiprocessing | 0.992376 | 3.998087 | 80.1% | 4.0x |
| 1,000,000 | Dask | 1.495959 | 1.116719 | 42.7% | 0.7x |

- 10,000 rows, Multiprocessing: the fit loop alone is faster than Sequential (0.020192s vs 0.040209s), but with 4.211s of start-up the end-to-end time is 4.230808s vs 0.040209s, so parallelism does not pay off at this size.
- 10,000 rows, Dask: the fit loop alone is slower than Sequential (0.316369s vs 0.040209s), but with 1.226s of start-up the end-to-end time is 1.541991s vs 0.040209s, so parallelism does not pay off at this size.
- 100,000 rows, Multiprocessing: the fit loop alone is faster than Sequential (0.428798s vs 1.405486s), but with 4.152s of start-up the end-to-end time is 4.580482s vs 1.405486s, so parallelism does not pay off at this size.
- 100,000 rows, Dask: the fit loop alone is slower than Sequential (2.002718s vs 1.405486s), but with 1.190s of start-up the end-to-end time is 3.192419s vs 1.405486s, so parallelism does not pay off at this size.
- 1,000,000 rows, Multiprocessing: the fit loop alone is faster than Sequential (0.992376s vs 3.201756s), but with 3.998s of start-up the end-to-end time is 4.990463s vs 3.201756s, so parallelism does not pay off at this size.
- 1,000,000 rows, Dask: the fit loop alone is faster than Sequential (1.495959s vs 3.201756s), but with 1.117s of start-up the end-to-end time is 2.612678s vs 3.201756s, so parallelism pays off at this size.

## 6. Convergence and inertia consistency checks

All modes start from the same centroids, so they should converge in the same number of iterations to the same inertia (relative tolerance 1e-09).

| Dataset size | Same iterations in all modes | All converged | Max relative inertia difference | Inertia consistent |
|---|---:|---:|---:|---:|
| 10,000 | PASS | PASS | 0.00e+00 | PASS |
| 100,000 | PASS | PASS | 0.00e+00 | PASS |
| 1,000,000 | PASS | PASS | 0.00e+00 | PASS |

## 7. Conclusions

- Sequential had the lowest end-to-end Total Time at 2 of 3 tested dataset sizes.
- Worker start-up was larger than the fit-loop Execution Time in 8 of 10 recorded parallel runs.
- Parallel results are numerically consistent with Sequential wherever section 6 reports PASS.
- Only the sizes listed in section 2 were tested.

## 8. All recorded runs (chronological, append-only)

| Date and time | Dataset size | Mode | Iterations | Converged | Execution (s) | Startup (s) | Total (s) | Inertia | Speedup | Experiment | Workers |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-30 16:26:21 | 10,000 | Sequential | 13 | True | 0.017482 | 0.000000 | 0.017482 | 17231.752702 | 1.000000 | N/A | N/A |
| 2026-11-30 16:26:21 | 10,000 | Multiprocessing | 13 | True | 0.018927 | 3.669301 | 3.688229 | 17231.752702 | 0.004740 | N/A | N/A |
| 2026-11-30 16:26:21 | 10,000 | Dask | 13 | True | 0.512076 | 1.383179 | 1.895255 | 17231.752702 | 0.009224 | N/A | N/A |
| 2026-11-30 16:26:21 | 100,000 | Sequential | 15 | True | 0.679215 | 0.000000 | 0.679215 | 172142.895215 | 1.000000 | N/A | N/A |
| 2026-11-30 16:26:21 | 100,000 | Multiprocessing | 15 | True | 0.343139 | 6.215811 | 6.558950 | 172142.895215 | 0.103555 | N/A | N/A |
| 2026-11-30 16:26:21 | 100,000 | Dask | 15 | True | 1.018589 | 2.221481 | 3.240070 | 172142.895215 | 0.209630 | N/A | N/A |
| 2026-12-01 01:43:03 | 100,000 | Sequential | 52 | True | 1.584119 | 0.000000 | 1.584119 | 194899.864701 | 1.000000 | demo | 1 |
| 2026-12-01 01:43:12 | 100,000 | Multiprocessing | 52 | True | 0.513943 | 4.741923 | 5.255866 | 194899.864701 | 0.301400 | demo | 4 |
| 2026-12-01 01:43:25 | 100,000 | Dask | 52 | True | 3.683543 | 1.347105 | 5.030648 | 194899.864701 | 0.314894 | demo | 4 |
| 2026-12-01 01:43:37 | 10,000 | Sequential | 13 | True | 0.021482 | 0.000000 | 0.021482 | 17231.752702 | 1.000000 | synthetic | 1 |
| 2026-12-01 01:43:41 | 10,000 | Multiprocessing | 13 | True | 0.028583 | 4.537084 | 4.565668 | 17231.752702 | 0.004705 | synthetic | 4 |
| 2026-12-01 01:43:42 | 10,000 | Dask | 13 | True | 0.542755 | 0.000000 | 0.542755 | 17231.752702 | 0.039580 | synthetic | 4 |
| 2026-12-01 01:43:58 | 100,000 | Sequential | 52 | True | 1.561767 | 0.000000 | 1.561767 | 194899.864701 | 1.000000 | cold_warm_sequential | 1 |
| 2026-12-01 01:44:14 | 100,000 | Multiprocessing | 52 | True | 0.557992 | 4.570725 | 5.128717 | 194899.864701 | 0.304514 | cold_warm_multiprocessing | 4 |
| 2026-12-01 01:44:18 | 100,000 | Dask | 52 | True | 2.730918 | 1.238157 | 3.969075 | 194899.864701 | 0.393484 | cold_warm_dask_cold | 4 |
| 2026-12-01 01:44:24 | 100,000 | Dask | 52 | True | 2.099961 | 0.000000 | 2.099961 | 194899.864701 | 0.743713 | cold_warm_dask_warm | 4 |
| 2026-12-01 01:44:32 | 10,000 | Sequential | 9 | True | 0.040209 | 0.000000 | 0.040209 | 16802.940174 | 1.000000 | dataset_size | 1 |
| 2026-12-01 01:44:45 | 10,000 | Multiprocessing | 9 | True | 0.020192 | 4.210616 | 4.230808 | 16802.940174 | 0.009504 | dataset_size | 4 |
| 2026-12-01 01:44:47 | 10,000 | Dask | 9 | True | 0.316369 | 1.225622 | 1.541991 | 16802.940174 | 0.026076 | dataset_size | 4 |
| 2026-12-01 01:44:51 | 100,000 | Sequential | 52 | True | 1.405486 | 0.000000 | 1.405486 | 194899.864701 | 1.000000 | dataset_size | 1 |
| 2026-12-01 01:45:06 | 100,000 | Multiprocessing | 52 | True | 0.428798 | 4.151684 | 4.580482 | 194899.864701 | 0.306842 | dataset_size | 4 |
| 2026-12-01 01:45:13 | 100,000 | Dask | 52 | True | 2.002718 | 1.189701 | 3.192419 | 194899.864701 | 0.440257 | dataset_size | 4 |
| 2026-12-01 01:45:23 | 1,000,000 | Sequential | 11 | True | 3.201756 | 0.000000 | 3.201756 | 1684452.398899 | 1.000000 | dataset_size | 1 |
| 2026-12-01 01:45:39 | 1,000,000 | Multiprocessing | 11 | True | 0.992376 | 3.998087 | 4.990463 | 1684452.398899 | 0.641575 | dataset_size | 4 |
| 2026-12-01 01:45:45 | 1,000,000 | Dask | 11 | True | 1.495959 | 1.116719 | 2.612678 | 1684452.398899 | 1.225469 | dataset_size | 4 |
| 2026-12-01 01:45:54 | 100,000 | Sequential | 13 | True | 0.251081 | 0.000000 | 0.251081 | 235483.402281 | 1.000000 | cluster_count | 1 |
| 2026-12-01 01:46:08 | 100,000 | Multiprocessing | 13 | True | 0.099292 | 4.337694 | 4.436986 | 235483.402281 | 0.056588 | cluster_count | 4 |
| 2026-12-01 01:46:11 | 100,000 | Dask | 13 | True | 0.534843 | 1.240859 | 1.775701 | 235483.402281 | 0.141398 | cluster_count | 4 |
| 2026-12-01 01:46:15 | 100,000 | Sequential | 52 | True | 1.318725 | 0.000000 | 1.318725 | 194899.864701 | 1.000000 | cluster_count | 1 |
| 2026-12-01 01:46:30 | 100,000 | Multiprocessing | 52 | True | 0.464635 | 4.418028 | 4.882663 | 194899.864701 | 0.270083 | cluster_count | 4 |
| 2026-12-01 01:46:38 | 100,000 | Dask | 52 | True | 2.090601 | 1.167679 | 3.258279 | 194899.864701 | 0.404731 | cluster_count | 4 |
| 2026-12-01 01:46:47 | 100,000 | Sequential | 69 | True | 2.854652 | 0.000000 | 2.854652 | 156601.405361 | 1.000000 | cluster_count | 1 |
| 2026-12-01 01:47:01 | 100,000 | Multiprocessing | 69 | True | 0.760868 | 3.850124 | 4.610992 | 156601.405361 | 0.619097 | cluster_count | 4 |
| 2026-12-01 01:47:11 | 100,000 | Dask | 69 | True | 3.024690 | 1.030487 | 4.055177 | 156601.405361 | 0.703953 | cluster_count | 4 |
| 2026-12-01 01:47:27 | 100,000 | Sequential | 52 | True | 1.384226 | 0.000000 | 1.384226 | 194899.864701 | 1.000000 | workers | 1 |
| 2026-12-01 01:47:35 | 100,000 | Multiprocessing | 52 | True | 1.492207 | 1.052351 | 2.544558 | 194899.864701 | 0.543995 | workers | 1 |
| 2026-12-01 01:47:43 | 100,000 | Dask | 52 | True | 2.084621 | 0.944769 | 3.029390 | 194899.864701 | 0.456932 | workers | 1 |
| 2026-12-01 01:47:47 | 100,000 | Sequential | 52 | True | 1.280718 | 0.000000 | 1.280718 | 194899.864701 | 1.000000 | workers | 1 |
| 2026-12-01 01:47:55 | 100,000 | Multiprocessing | 52 | True | 0.686080 | 1.998427 | 2.684506 | 194899.864701 | 0.477078 | workers | 2 |
| 2026-12-01 01:48:02 | 100,000 | Dask | 52 | True | 1.814488 | 1.042748 | 2.857236 | 194899.864701 | 0.448237 | workers | 2 |
| 2026-12-01 01:48:06 | 100,000 | Sequential | 52 | True | 1.304708 | 0.000000 | 1.304708 | 194899.864701 | 1.000000 | workers | 1 |
| 2026-12-01 01:48:21 | 100,000 | Multiprocessing | 52 | True | 0.581494 | 4.203613 | 4.785106 | 194899.864701 | 0.272660 | workers | 4 |
| 2026-12-01 01:48:30 | 100,000 | Dask | 52 | True | 2.644433 | 1.165872 | 3.810305 | 194899.864701 | 0.342416 | workers | 4 |
| 2026-12-01 01:48:44 | 100,000 | Sequential | 52 | True | 1.327192 | 0.000000 | 1.327192 | 194899.864701 | 1.000000 | chunk_size | 1 |
| 2026-12-01 01:48:58 | 100,000 | Multiprocessing | 52 | True | 0.357409 | 4.286447 | 4.643856 | 194899.864701 | 0.285795 | chunk_size | 4 |
| 2026-12-01 01:49:10 | 100,000 | Dask | 52 | True | 3.602825 | 1.164940 | 4.767766 | 194899.864701 | 0.278368 | chunk_size | 4 |
| 2026-12-01 01:49:15 | 100,000 | Sequential | 52 | True | 1.354870 | 0.000000 | 1.354870 | 194899.864701 | 1.000000 | chunk_size | 1 |
| 2026-12-01 01:49:29 | 100,000 | Multiprocessing | 52 | True | 0.391985 | 3.993813 | 4.385798 | 194899.864701 | 0.308922 | chunk_size | 4 |
| 2026-12-01 01:49:37 | 100,000 | Dask | 52 | True | 2.242308 | 1.499884 | 3.742192 | 194899.864701 | 0.362052 | chunk_size | 4 |
| 2026-12-01 01:49:41 | 100,000 | Sequential | 52 | True | 1.351074 | 0.000000 | 1.351074 | 194899.864701 | 1.000000 | chunk_size | 1 |
| 2026-12-01 01:49:55 | 100,000 | Multiprocessing | 52 | True | 0.462235 | 4.068529 | 4.530764 | 194899.864701 | 0.298200 | chunk_size | 4 |
| 2026-12-01 01:50:03 | 100,000 | Dask | 52 | True | 2.241330 | 1.194346 | 3.435675 | 194899.864701 | 0.393249 | chunk_size | 4 |
| 2026-12-01 01:50:07 | 100,000 | Sequential | 52 | True | 1.345186 | 0.000000 | 1.345186 | 194899.864701 | 1.000000 | chunk_size | 1 |
| 2026-12-01 01:50:22 | 100,000 | Multiprocessing | 52 | True | 0.746153 | 4.003236 | 4.749388 | 194899.864701 | 0.283233 | chunk_size | 4 |
| 2026-12-01 01:50:29 | 100,000 | Dask | 52 | True | 1.880214 | 1.243638 | 3.123852 | 194899.864701 | 0.430618 | chunk_size | 4 |
| 2026-12-01 01:50:33 | 100,000 | Sequential | 52 | True | 1.350687 | 0.000000 | 1.350687 | 194899.864701 | 1.000000 | chunk_size | 1 |
| 2026-12-01 01:50:51 | 100,000 | Multiprocessing | 52 | True | 1.432207 | 4.109443 | 5.541650 | 194899.864701 | 0.243734 | chunk_size | 4 |
| 2026-12-01 01:51:00 | 100,000 | Dask | 52 | True | 2.389141 | 1.086633 | 3.475773 | 194899.864701 | 0.388600 | chunk_size | 4 |
| 2026-12-01 01:51:10 | 100,000 | Sequential | 5 | True | 0.151565 | 0.000000 | 0.151565 | 198644.617301 | 1.000000 | max_iterations | 1 |
| 2026-12-01 01:51:23 | 100,000 | Multiprocessing | 5 | True | 0.051660 | 4.116662 | 4.168322 | 198644.617301 | 0.036361 | max_iterations | 4 |
| 2026-12-01 01:51:25 | 100,000 | Dask | 5 | True | 0.205769 | 1.284619 | 1.490388 | 198644.617301 | 0.101695 | max_iterations | 4 |
| 2026-12-01 01:51:26 | 100,000 | Sequential | 20 | True | 0.511408 | 0.000000 | 0.511408 | 194969.708838 | 1.000000 | max_iterations | 1 |
| 2026-12-01 01:51:39 | 100,000 | Multiprocessing | 20 | True | 0.177592 | 3.830098 | 4.007690 | 194969.708838 | 0.127607 | max_iterations | 4 |
| 2026-12-01 01:51:43 | 100,000 | Dask | 20 | True | 1.117740 | 1.132348 | 2.250088 | 194969.708838 | 0.227284 | max_iterations | 4 |
| 2026-12-01 01:51:48 | 100,000 | Sequential | 52 | True | 1.384899 | 0.000000 | 1.384899 | 194899.864701 | 1.000000 | max_iterations | 1 |
| 2026-12-01 01:52:03 | 100,000 | Multiprocessing | 52 | True | 0.709011 | 4.265435 | 4.974446 | 194899.864701 | 0.278403 | max_iterations | 4 |
| 2026-12-01 01:52:10 | 100,000 | Dask | 52 | True | 1.863513 | 1.115156 | 2.978669 | 194899.864701 | 0.464939 | max_iterations | 4 |
| 2026-12-01 01:52:21 | 100,000 | Sequential | 30 | True | 0.807067 | 0.000000 | 0.807067 | 194906.084907 | 1.000000 | tolerance | 1 |
| 2026-12-01 01:52:35 | 100,000 | Multiprocessing | 30 | True | 0.311837 | 4.209929 | 4.521765 | 194906.084907 | 0.178485 | tolerance | 4 |
| 2026-12-01 01:52:40 | 100,000 | Dask | 30 | True | 1.344113 | 1.232932 | 2.577045 | 194906.084907 | 0.313175 | tolerance | 4 |
| 2026-12-01 01:52:45 | 100,000 | Sequential | 52 | True | 1.353754 | 0.000000 | 1.353754 | 194899.864701 | 1.000000 | tolerance | 1 |
| 2026-12-01 01:52:59 | 100,000 | Multiprocessing | 52 | True | 0.493838 | 4.338483 | 4.832321 | 194899.864701 | 0.280146 | tolerance | 4 |
| 2026-12-01 01:53:07 | 100,000 | Dask | 52 | True | 2.154319 | 1.186488 | 3.340808 | 194899.864701 | 0.405218 | tolerance | 4 |
| 2026-12-01 01:53:11 | 100,000 | Sequential | 52 | True | 1.281231 | 0.000000 | 1.281231 | 194899.864701 | 1.000000 | tolerance | 1 |
| 2026-12-01 01:53:25 | 100,000 | Multiprocessing | 52 | True | 0.400004 | 3.839437 | 4.239441 | 194899.864701 | 0.302217 | tolerance | 4 |
| 2026-12-01 01:53:31 | 100,000 | Dask | 52 | True | 1.762439 | 1.137180 | 2.899619 | 194899.864701 | 0.441862 | tolerance | 4 |

Note: the 6 row(s) with Experiment N/A are measurements supplied to the project and registered as-is; their timestamp is the time of registration, not of measurement.

## 9. Recorded experiments and completeness

Runs are groups of modes recorded together; N/A means no result of that experiment is in the CSV.

| Experiment | Runs | Records | Status |
|---|---:|---:|---:|
| demo | 1 | 3 | COMPLETE |
| synthetic | 1 | 3 | COMPLETE |
| cold_warm_sequential | 1 | 1 | COMPLETE |
| cold_warm_multiprocessing | 1 | 1 | COMPLETE |
| cold_warm_dask_cold | 1 | 1 | COMPLETE |
| cold_warm_dask_warm | 1 | 1 | COMPLETE |
| dataset_size | 3 | 9 | COMPLETE |
| cluster_count | 3 | 9 | COMPLETE |
| workers | 3 | 9 | COMPLETE |
| chunk_size | 5 | 15 | COMPLETE |
| max_iterations | 3 | 9 | COMPLETE |
| tolerance | 3 | 9 | COMPLETE |
| legacy (no experiment name) | 1 | 3 | COMPLETE |
