# Performance Report

Performance and optimization results for the three engines of the project (Monte Carlo, K-Means, graph processing) in the three execution modes (sequential, multiprocessing, Dask distributed).

All numbers in this report come from the CSV files in this folder. Nothing was estimated by hand. If a number looks odd, the row can be found in the CSV listed next to each section.

Contents

1. Test machine
2. How we measured
3. Monte Carlo
4. K-Means
5. Graph processing (PageRank and BFS)
6. Static vs dynamic scheduling and load balancing
7. Chunk size
8. Memory and CPU
9. Communication overhead
10. Scalability
11. Limitations
12. Conclusions
13. How to reproduce
14. File index

---

## 1. Test machine

Everything was run on one laptop, in one session, on 5 December 2026. The same information is saved in `hardware.json`.

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26200) |
| CPU | AMD64 Family 23 Model 24 (AuthenticAMD) |
| Cores | 4 physical, 8 logical |
| RAM | 5.9 GB |
| Python | 3.12.10 |
| numpy / pandas | 2.5.5 / 3.1.1 |
| dask / distributed | 2026.11.0 / 2026.11.0 |
| psutil / matplotlib | 7.2.2 / 3.11.2 |

Two things about this machine matter when reading the results:

* It has 4 physical cores. We tested 1, 2 and 4 workers and did not go to 8, because the extra 4 logical cores are hyper-threads and would not give real extra speed. With 4 workers, the main process, the monitor thread and Windows itself compete with the workers for the same 4 cores, so an efficiency of 1.0 at 4 workers is not realistic.
* Dask ran as a `LocalCluster` on this one machine. There is no real network between the workers, so "communication" here means loopback TCP plus serialization, which is cheaper than a real cluster would be.

## 2. How we measured

### Timing

Every run reports these times (see the "Timing contract" section in `README.md`):

| Field | Meaning |
|---|---|
| `execution_time` | Compute phase only. |
| `startup_time` | Time to create the process pool or the Dask cluster. |
| `total_time` | Start-up plus execution. |
| `data_load_time` | Time to generate or prepare the input, when the engine reports it. |

Speedup and efficiency are calculated from `execution_time`, not from `total_time`. This matters a lot on this machine, because start-up is expensive on Windows (see section 3.2 and 4.2). Where it changes the conclusion, this report also shows the speedup when start-up is included.

### Formulas

| Metric | Formula |
|---|---|
| Speedup | `S = T_sequential / T_parallel` |
| Efficiency | `E = S / p` (p = number of workers) |
| Serial fraction (Karp-Flatt) | `e = (1/S - 1/p) / (1 - 1/p)` |
| Amdahl limit | `1 / e` |
| Load imbalance | busiest worker time / average worker time (1.0 is perfect) |
| Worker utilization | average busy time of a worker / wall time |
| Communication overhead | `wall - (sum of task times / workers)` |
| Peak memory | peak of the driver plus the sum of the peaks of the child processes, taken from OS-reported values |

Communication overhead is an estimate of all the time that is not spent computing. It includes dispatching tasks, serialization, moving results, waiting and imbalance, so it is an upper bound for "pure communication".

Peak memory is a sum of per-process peaks, so it is also an upper bound. Pages shared between processes can be counted more than once.

### Experiment setup

| Setting | Value |
|---|---|
| Repetitions | 3 per configuration, the median is reported (standard deviation, min and max are in the CSV) |
| Warm-up | one discarded run before measuring |
| Workers | 1, 2, 4 (Monte Carlo: 2 and 4, plus the sequential baseline) |
| Baseline | the sequential run on the same data size |
| Seeds | fixed (Monte Carlo seed 42) |

Sequential runs always use 1 worker. If a configuration was too short to measure reliably (a few milliseconds), it is marked as such in the text.

Run-to-run variation is not small. The sequential Monte Carlo run with 1,000,000 simulations took 1.858 s in the chunk-size study and 1.984 s in the main run, a difference of about 7%. Differences smaller than roughly 10% between two rows should not be treated as real.

---

## 3. Monte Carlo

Source: `montecarlo_comparison.csv`, `montecarlo_summary.md`.

Portfolio simulation with 100,000, 1,000,000 and 10,000,000 simulations. The chunk size is 100,000 simulations per task for the two larger sizes (10 and 100 tasks) and 10,000 for the smallest (10 tasks).

### 3.1 Results

Execution time in seconds (speedup / efficiency in brackets):

| Simulations | Sequential | Multiprocessing 2 | Multiprocessing 4 | Dask 2 | Dask 4 |
|---|---|---|---|---|---|
| 100,000 | 0.200 | 0.140 (1.43 / 0.71) | 0.108 (1.85 / 0.46) | 0.208 (0.96 / 0.48) | 0.315 (0.63 / 0.16) |
| 1,000,000 | 1.984 | 1.057 (1.88 / 0.94) | 0.716 (2.77 / 0.69) | 1.116 (1.78 / 0.89) | 0.929 (2.13 / 0.53) |
| 10,000,000 | 20.501 | 10.392 (1.97 / 0.99) | 5.519 (3.71 / 0.93) | 10.620 (1.93 / 0.97) | 6.018 (3.41 / 0.85) |

![Execution time, 10M](time_monte_carlo_10000000.png)
![Speedup, 10M](speedup_monte_carlo_10000000.png)
![Efficiency, 10M](efficiency_monte_carlo_10000000.png)

What the table shows:

* Monte Carlo is the best case for parallelism. The simulations are independent, each task returns only a few numbers, and nothing has to be synchronized between workers.
* The larger the job, the better the efficiency. At 10 million simulations the multiprocessing run with 4 workers reaches a speedup of 3.71 (efficiency 0.93). At 100,000 simulations the same configuration only reaches 1.85 (0.46), because the job is so short (0.2 s sequentially) that the fixed costs dominate.
* At 100,000 simulations Dask is slower than sequential (0.96 and 0.63). The job is too small for it to pay off.
* Multiprocessing is faster than Dask in every row. The gap is small at 10 million (5.52 s against 6.02 s with 4 workers, about 9%) and large at 100,000 (0.108 s against 0.315 s).
* Going from 2 to 4 workers always lowers the efficiency. At 10M, multiprocessing goes from 0.99 to 0.93 and Dask from 0.97 to 0.85. Part of this is the 4-core limit described in section 1.

### 3.2 Start-up cost

| Mode | Workers | Start-up (s) |
|---|---|---|
| Multiprocessing | 2 | 2.7 to 2.8 |
| Multiprocessing | 4 | 3.5 |
| Dask | 2 | 4.7 to 4.9 |
| Dask | 4 | 5.7 to 5.8 |

These are fixed costs, they do not grow with the number of simulations. That is why they are reported separately and not included in `execution_time`. They are still real. If start-up is included:

* 10M simulations, multiprocessing 4 workers: 5.52 + 3.51 = 9.03 s against 20.5 s sequential, a total speedup of about 2.3 instead of 3.7.
* 10M simulations, Dask 4 workers: 6.02 + 5.79 = 11.8 s, a total speedup of about 1.7.
* 1M simulations, multiprocessing 4 workers: 0.716 + 3.47 = 4.18 s, slower than the 1.98 s sequential run.

So for jobs shorter than a few seconds, the sequential version is the better choice on this machine, no matter how good the parallel speedup looks. In a long-running application where the pool is created once and reused, the start-up cost is paid only once and the `execution_time` numbers are the relevant ones.

### 3.3 Statistical results

This report only covers time, memory and scaling. The statistical output of the simulations (mean return, loss probability, VaR, worst case) and how accuracy changes with the number of simulations belong to the Monte Carlo engine and are not analyzed here.

---

## 4. K-Means

Source: `kmeans/comparison.csv`, `kmeans/summary.md`, charts in `kmeans/charts/`. The full PDF report is `kmeans/report.pdf`.

Datasets of 10,000, 100,000 and 1,000,000 points, K-Means implemented manually. The chunk size equals the number of points divided by the number of workers (one chunk per worker).

### 4.1 Results

Execution time in seconds (speedup in brackets, efficiency below it where useful):

| Points | Sequential | MP 1 | MP 2 | MP 4 | Dask 1 | Dask 2 | Dask 4 |
|---|---|---|---|---|---|---|---|
| 10,000 | 0.040 | 0.075 (0.53) | 0.067 (0.59) | 0.068 (0.58) | 0.500 (0.08) | 0.826 (0.05) | 1.244 (0.03) |
| 100,000 | 1.757 | 1.329 (1.32) | 0.883 (1.99) | 0.807 (2.18) | 2.074 (0.85) | 1.613 (1.09) | 2.506 (0.70) |
| 1,000,000 | 16.067 | 12.214 (1.32) | 6.832 (2.35) | 5.757 (2.79) | 13.026 (1.23) | 7.922 (2.03) | 6.645 (2.42) |

Efficiency for the best rows:

| Points | Mode | Workers | Efficiency |
|---|---|---|---|
| 100,000 | Multiprocessing | 2 | 0.99 |
| 100,000 | Multiprocessing | 4 | 0.54 |
| 1,000,000 | Multiprocessing | 2 | 1.18 |
| 1,000,000 | Multiprocessing | 4 | 0.70 |
| 1,000,000 | Dask | 2 | 1.01 |
| 1,000,000 | Dask | 4 | 0.60 |

![Execution time, 1M points](kmeans/charts/time_kmeans_1000000.png)
![Speedup, 1M points](kmeans/charts/speedup_kmeans_1000000.png)
![Scalability](kmeans/charts/scalability_kmeans.png)

What the table shows:

* With 10,000 points the sequential version takes 0.04 s and every parallel version is slower. There is nothing to gain from parallelism at this size. Dask is the worst (0.5 to 1.2 s) and gets worse with more workers, because every K-Means iteration needs a round trip between the scheduler and the workers, and the work per iteration is tiny.
* With 1,000,000 points multiprocessing with 4 workers reaches a speedup of 2.79 and Dask with 4 workers 2.42. Multiprocessing is ahead of Dask in `execution_time` by about 13%.
* The best efficiency is at 2 workers. At 4 workers it drops to 0.54 to 0.70 for multiprocessing and 0.18 to 0.60 for Dask.
* Karp-Flatt shows why. For 1,000,000 points the serial fraction at 4 workers is 0.14 (multiprocessing) and 0.22 (Dask), which corresponds to Amdahl limits of about 6.9 and 4.6. The part of K-Means that cannot be distributed is the update of the centers and the synchronization after every iteration, and this part gets relatively more expensive with more workers.

One result needs care. The efficiency of multiprocessing at 2 workers with 1,000,000 points is 1.18, and multiprocessing with only 1 worker is already 1.32 times faster than the sequential run (12.2 s against 16.1 s). A single worker cannot be faster than the sequential code because of parallelism, so part of the gain at 2 workers comes from something else (the sequential run processes the dataset as one big array, while the worker version processes the same data inside a pool process). We did not profile the exact reason. Because of this, the efficiency above 1.0 should not be read as true super-linear speedup, and the speedup of the multi-worker rows is probably a little optimistic compared with a perfectly equal baseline.

### 4.2 Start-up cost

| Mode | Workers | Start-up at 10k | 100k | 1M |
|---|---|---|---|---|
| Multiprocessing | 1 | 6.3 s | 6.8 s | 9.3 s |
| Multiprocessing | 2 | 12.8 s | 13.8 s | 15.1 s |
| Multiprocessing | 4 | 25.7 s | 27.3 s | 32.1 s |

The K-Means multiprocessing start-up grows almost linearly with the number of workers, about 6 to 8 seconds per worker. This is much more than the 2.7 to 3.5 s of the Monte Carlo pool. The most likely reason is that on Windows, Python starts workers with "spawn", and every worker has to import the whole K-Means module and its libraries again. We did not profile it, so this is an explanation and not a measurement.

The consequence is large. With start-up included, the 1,000,000-point run with 4 workers takes 5.76 + 32.1 = 37.9 s, which is more than twice the 16.1 s of the sequential run. On this machine, the multiprocessing K-Means only pays off if the pool is created once and reused for many runs.

For Dask, the K-Means engine reports `startup_time` as 0 and the cluster was created outside the measured part, so the total time of Dask K-Means is not comparable to the Dask total times of Monte Carlo and the graph engines (those include 4.4 to 5.8 s of cluster start-up).

### 4.3 Number of iterations and clustering quality

This report only covers time, memory and scaling. Iterations to convergence and clustering quality (including the check against scikit-learn) are not analyzed here.

---

## 5. Graph processing

Source: `graph_pagerank/comparison.csv`, `graph_bfs/comparison.csv`, charts in the `charts/` folder of each. The data size is the number of nodes (5,000, 20,000 and 50,000).

### 5.1 PageRank

Execution time in seconds (speedup in brackets):

| Nodes | Sequential | MP 1 | MP 2 | MP 4 | Dask 1 | Dask 2 | Dask 4 |
|---|---|---|---|---|---|---|---|
| 5,000 | 0.017 | 3.170 (0.005) | 3.060 (0.006) | 3.164 (0.005) | 0.728 (0.024) | 0.877 (0.020) | 1.229 (0.014) |
| 20,000 | 0.107 | 2.638 (0.041) | 2.771 (0.039) | 3.221 (0.033) | 0.681 (0.157) | 0.977 (0.110) | 1.926 (0.056) |
| 50,000 | 0.331 | 2.895 (0.114) | 3.044 (0.109) | 3.311 (0.100) | 0.909 (0.364) | 1.256 (0.264) | 1.648 (0.201) |

![Execution time, PageRank 50k](graph_pagerank/charts/time_graph_pagerank_50000.png)
![Scalability, PageRank](graph_pagerank/charts/scalability_graph_pagerank.png)

Every parallel run is slower than the sequential one. This is a real result and not a measurement error. The standard deviations in the CSV are small compared to the differences.

* The sequential PageRank finishes in 0.02 to 0.33 s. The graphs are small for the amount of overhead parallel modes carry.
* The multiprocessing time is almost constant (about 3 s) and does not depend on the number of nodes. That points to a fixed cost, and this fixed cost is inside the measured time for this engine: the process pool and the shared memory are created inside the timed region of the graph multiprocessing code. So the multiprocessing numbers for the graph engine include set-up that the Dask numbers do not include, and the comparison between them is not fully like-for-like. The multiprocessing speedups of the graph engine are therefore pessimistic.
* The Dask time is 0.7 to 1.9 s and grows with the number of workers. PageRank is iterative: after every iteration the workers must exchange the updated ranks, so more workers means more messages per iteration for the same amount of computation.
* The speedup improves with the size of the graph (Dask with 1 worker: 0.024, 0.157, 0.364 for 5k, 20k, 50k). Extrapolating, the break-even point would be at a graph much larger than 50,000 nodes, but we did not test that, so we cannot claim where it is.

### 5.2 BFS

Execution time in seconds (speedup in brackets):

| Nodes | Sequential | MP 1 | MP 2 | MP 4 | Dask 1 | Dask 2 | Dask 4 |
|---|---|---|---|---|---|---|---|
| 5,000 | 0.272 | 3.219 (0.084) | 5.245 (0.052) | 10.149 (0.027) | 0.673 (0.403) | 0.680 (0.399) | 0.663 (0.410) |
| 20,000 | 1.966 | 6.050 (0.325) | 7.227 (0.272) | 11.616 (0.169) | 4.158 (0.473) | 3.167 (0.621) | 2.751 (0.714) |
| 50,000 | 9.197 | 17.713 (0.519) | 15.126 (0.608) | 16.414 (0.560) | 17.213 (0.534) | 11.236 (0.819) | 8.705 (1.057) |

![Execution time, BFS 50k](graph_bfs/charts/time_graph_bfs_50000.png)
![Scalability, BFS](graph_bfs/charts/scalability_graph_bfs.png)

BFS behaves differently from PageRank:

* BFS from independent source nodes is easy to split, because each search does not depend on the others. This is visible in the Dask rows: for 20,000 and 50,000 nodes the time goes down with every added worker (4.16, 3.17, 2.75 s and 17.2, 11.2, 8.7 s).
* With 50,000 nodes and 4 Dask workers the speedup is 1.06 (efficiency 0.26). This is the only graph configuration in the whole test that is faster than sequential.
* Multiprocessing is slower than Dask in almost every row and gets worse with more workers on the small graphs (3.2, 5.2, 10.1 s for 5,000 nodes). The time increasing with the number of workers suggests that each worker pays a set-up cost that is repeated per worker (for example copying or mapping the graph), but we did not measure that.
* Part of the extra time of the graph multiprocessing runs is the pool set-up inside the timed region, as described for PageRank.

### 5.3 Why graph algorithms scale worse than Monte Carlo

The three problems have different dependencies between tasks:

| Problem | Dependency between tasks | Result |
|---|---|---|
| Monte Carlo | none | speedup up to 3.7 with 4 workers |
| K-Means | partial sums must be combined after every iteration | speedup up to 2.8 |
| BFS | independent searches, but the whole graph is needed by every worker | speedup about 1.0 at best |
| PageRank | every iteration needs the ranks of the previous one | no speedup |

This is the pattern the project asks us to analyze ("difficulty of parallelizing algorithms with dependencies"). The more often workers need to exchange data, and the more data they need, the less the parallel modes gain.

---

## 6. Static and dynamic scheduling, and load balancing

Source: `scheduling_comparison.csv`.

This experiment uses 160 CPU-bound tasks with very uneven costs (skew factor 6.0) on 4 worker processes. It uses a synthetic task, not one of the three algorithms, so that the task costs are known and the effect of the scheduling strategy can be isolated. These are the default settings of the scheduling demo in `performance/benchmark.py`.

| Strategy | Type | Wall time (s) | Load imbalance | Utilization | Overhead fraction | Improvement |
|---|---|---|---|---|---|---|
| Block | Static | 0.864 | 1.94 | 50.9% | 49.1% | 1.00x (baseline) |
| Round robin | Static | 0.512 | 1.09 | 86.9% | 13.1% | 1.69x |
| LPT (longest task first) | Static | 0.551 | 1.14 | 84.6% | 15.4% | 1.57x |
| Dynamic | Dynamic | 0.488 | 1.03 | 92.8% | 7.2% | 1.77x |

Before (static block):

![Worker utilization, static block](utilization_static_block_before.png)
![Task distribution, static block](tasks_static_block_before.png)

After (dynamic):

![Worker utilization, dynamic](utilization_dynamic_after.png)
![Task distribution, dynamic](tasks_dynamic_after.png)

What the results show:

* Block scheduling gives each worker one contiguous block of tasks. Because the expensive tasks are not spread evenly, one worker gets much more work than the others. Its load imbalance is 1.94, meaning the busiest worker works almost twice as long as the average one, and the workers are busy only 51% of the time.
* Changing the strategy is the load-balancing optimization. Moving from static block to dynamic scheduling cut the wall time from 0.864 s to 0.488 s (1.77x faster), the imbalance from 1.94 to 1.03 and raised the utilization from 51% to 93%.
* Dynamic scheduling is the best, but the three better strategies are close to each other (0.49 to 0.55 s). With the run-to-run variation described in section 2, we cannot say from this experiment alone that dynamic is clearly better than round robin. The result that is clear is that block scheduling is much worse than the other three.
* Round robin works well here because the tasks are scattered. It would not necessarily work if the expensive tasks happened to follow the round-robin pattern. LPT needs the task costs in advance, which real workloads usually do not provide. Dynamic scheduling needs neither, which is why it is the safest choice in general.
* The price of dynamic scheduling is one dispatch per task. It is small here (overhead fraction 7%), but it grows with the number of tasks, and section 7 shows how bad it can be when tasks are very small.

---

## 7. Chunk size

Source: `chunk_size_study.csv`, `chunk_size_study.png`.

Monte Carlo with 1,000,000 simulations, 4 workers, dynamic scheduling. The chunk size is the number of simulations per task, so a smaller chunk means more tasks.

![Chunk size study](chunk_size_study.png)

| Mode | Chunk size | Tasks | Time (s) | Speedup | Overhead fraction | Avg CPU | Peak memory (MB) |
|---|---|---|---|---|---|---|---|
| Multiprocessing | 1,000 | 1,000 | 1.547 | 1.20 | 0.57 | 53% | 568 |
| Multiprocessing | 10,000 | 100 | 1.019 | 1.82 | 0.17 | 70% | 452 |
| Multiprocessing | 100,000 | 10 | 0.709 | 2.62 | 0.14 | 66% | 582 |
| Multiprocessing | 500,000 | 2 | 1.077 | 1.73 | 0.51 | 46% | 508 |
| Dask | 1,000 | 1,000 | 24.281 | 0.08 | 0.97 | 51% | 853 |
| Dask | 10,000 | 100 | 1.847 | 1.01 | 0.58 | 69% | 557 |
| Dask | 100,000 | 10 | 0.960 | 1.94 | 0.25 | 58% | 660 |
| Dask | 500,000 | 2 | 1.109 | 1.67 | 0.52 | 54% | 604 |

The baseline for the speedup column is the sequential run of this study (1.858 s).

Chunk size has a clear sweet spot, and it works the same way for both modes:

* Chunks that are too small (1,000). There are 1,000 tasks, and the cost of creating, sending and collecting each one dominates. For Dask this is dramatic: 23.5 s of the 24.3 s are overhead, about 23 ms per task, so Dask is 13 times slower than sequential. For multiprocessing the per-task cost is about 0.85 ms, roughly 27 times lower than Dask, so it only loses some performance (speedup 1.20 instead of 2.62). The reason is that Dask schedules each task through its central scheduler and serializes it, while the multiprocessing pool uses a local queue.
* Chunks that are too large (500,000). There are only 2 tasks for 4 workers, so two workers stay idle. The average CPU drops to 46% (multiprocessing) and the speedup falls back to 1.7. This is a load-balancing problem and not an overhead problem: there are not enough tasks to keep all workers busy.
* The best chunk size is 100,000 (10 tasks) for both modes, with a speedup of 2.62 for multiprocessing and 1.94 for Dask. A good chunk size gives several tasks per worker, which is enough for dynamic scheduling to even out the load, without creating so many tasks that the overhead takes over. The best value is not a fixed number, it depends on the total size and the number of workers.
* Memory does not depend much on the chunk size. All rows are between 450 and 850 MB. The highest value is the 1,000-task Dask run (853 MB), which is the one that keeps the most pending tasks in the scheduler.

---

## 8. Memory and CPU

### 8.1 Peak memory

Peak memory in MB (sum of per-process peaks, see section 2):

| Engine | Size | Sequential | MP 2 | MP 4 | Dask 2 | Dask 4 |
|---|---|---|---|---|---|---|
| Monte Carlo | 100,000 | 130 | 271 | 416 | 327 | 512 |
| Monte Carlo | 1,000,000 | 164 | 336 | 530 | 391 | 638 |
| Monte Carlo | 10,000,000 | 181 | 349 | 560 | 421 | 671 |
| K-Means | 100,000 | 572 | 862 | 1,145 | 389 | 585 |
| K-Means | 1,000,000 | 781 | 1,191 | 1,546 | 665 | 900 |
| PageRank | 50,000 | 129 | 282 | 429 | 330 | 529 |
| BFS | 50,000 | 265 | 678 | 876 | 736 | 987 |

![Memory, Monte Carlo 10M](memory_monte_carlo_10000000.png)
![Memory, K-Means 1M](kmeans/charts/memory_kmeans_1000000.png)

* Memory grows with the number of workers in every engine, because every worker is a separate Python process with its own interpreter, libraries and copy of the data it works on. In Monte Carlo, going from sequential to 4 multiprocessing workers adds about 380 MB, which is roughly 95 MB per worker and mostly the cost of the process itself, since the simulations need almost no data.
* Dask uses more memory than multiprocessing for Monte Carlo and the graph engines (for example 671 MB against 560 MB for Monte Carlo 10M with 4 workers), because it adds the scheduler and the worker machinery on top of the processes.
* K-Means is the exception: Dask uses less than multiprocessing (900 MB against 1,546 MB for 1M points with 4 workers). Multiprocessing sends each worker its own copy of the points, while the Dask K-Means is cheaper in memory here. We did not trace the exact cause. The Dask workers were also already running before the monitor started, so the "memory increase" column (not the peak) understates their cost, and the peak values are the ones to compare.
* With only 5.9 GB of RAM, 1.5 GB for 1,000,000 points is fine, but a 10-million-point K-Means with 4 multiprocessing workers would be close to the memory limit of this machine. We did not run that size.

### 8.2 CPU

Average cores used during the run (`cores_used` is the CPU time of the process tree divided by the wall time):

| Engine | Size | MP 4 | Dask 4 |
|---|---|---|---|
| K-Means | 1,000,000 | 1.83 | 3.76 |
| PageRank | 50,000 | 3.19 | 2.81 |
| BFS | 50,000 | 2.20 | 3.38 |

* The number of cores used shows whether the workers are really busy, but it does not tell whether the work is useful. Dask K-Means with 4 workers uses 3.76 cores for 6.6 s and still only reaches a speedup of 2.4, so some of that CPU time is overhead (serialization, scheduler traffic).
* PageRank with 4 multiprocessing workers uses 3.19 cores but is 10 times slower than sequential. High CPU use with no speedup is what overhead and busy waiting look like. This is why CPU usage should always be read together with execution time.
* The `cores_used` value for the multiprocessing K-Means rows is averaged over a measured window that includes the long pool start-up, which pulls it down.

---

## 9. Communication overhead

Source: the `communication_overhead` and `overhead_fraction` columns. They are available for the Monte Carlo engine and for the scheduling and chunk-size experiments. The K-Means and graph engines do not expose per-task times, so these two columns are empty for them in the CSV files (the same applies to load imbalance and worker utilization).

Monte Carlo, chunk size 100,000 (overhead as a fraction of the wall time):

| Simulations | MP 2 | MP 4 | Dask 2 | Dask 4 |
|---|---|---|---|---|
| 100,000 | 0.21 | 0.40 | 0.45 | 0.77 |
| 1,000,000 | 0.04 | 0.16 | 0.07 | 0.27 |
| 10,000,000 | 0.04 | 0.05 | 0.03 | 0.04 |

* The overhead fraction goes down as the job gets bigger. At 10 million simulations it is only 3 to 5% in all modes, which explains the efficiency of 0.85 to 0.99 in section 3. At 100,000 simulations Dask with 4 workers spends 77% of its time on things other than computing.
* The overhead grows with the number of workers for the same job: more workers means more tasks waiting for the same dispatch path and more idle time at the end of the run.
* Dask has a higher overhead than multiprocessing in every small and medium job. In the chunk-size study the per-task cost of Dask is about 27 times that of the multiprocessing pool (23 ms against 0.85 ms).

The load imbalance in Monte Carlo is between 1.00 and 1.18. The larger values (1.15 to 1.18) are at 4 workers with small jobs, where a single slow task makes the difference. For 10,000,000 simulations the imbalance is 1.00 to 1.02, so the workers share the work almost perfectly.

---

## 10. Scalability

Scalability in this report is measured in two ways.

Strong scaling (fixed data size, more workers), efficiency of multiprocessing:

| Engine | Size | 1 worker | 2 workers | 4 workers |
|---|---|---|---|---|
| Monte Carlo | 10,000,000 | 1.00 (baseline) | 0.99 | 0.93 |
| K-Means | 1,000,000 | 1.32 | 1.18 | 0.70 |
| K-Means | 100,000 | 1.32 | 0.99 | 0.54 |

Efficiency decreases as workers are added, as expected. Monte Carlo keeps almost all of its efficiency up to 4 workers, K-Means loses about 40% of it.

Size scaling (fixed workers, bigger data), speedup of multiprocessing with 4 workers:

| Engine | Smallest size | Middle | Largest size |
|---|---|---|---|
| Monte Carlo | 1.85 (100k) | 2.77 (1M) | 3.71 (10M) |
| K-Means | 0.58 (10k) | 2.18 (100k) | 2.79 (1M) |

The speedup grows with the size of the problem in both engines, which is the usual behavior: the fixed costs (start-up, task creation, serial parts) are spread over more work. `scalability_monte_carlo.png`, `kmeans/charts/scalability_kmeans.png` and the two graph scalability charts show the same thing.

We did not run a weak-scaling experiment (data size growing together with the number of workers).

The Amdahl limits calculated from the Karp-Flatt serial fraction are in the `speedup_limit` column. For K-Means with 1,000,000 points and 4 multiprocessing workers it is 6.9 (measured speedup 2.8), and for Dask 4.6 (measured 2.4). The numbers are noisy when the speedup is close to 1 or the efficiency is above 1, and for those rows the column is empty or meaningless.

---

## 11. Limitations

* One machine, one session. The CPU has 4 physical cores and 5.9 GB of RAM. Results with more cores or a real network would be different, especially for Dask.
* Other programs were not controlled in any strict way during the runs, so background load is a possible source of noise.
* Three repetitions per configuration. The median is used, and the standard deviation is in the CSV, but this is not a statistical study. Differences below about 10% are within normal variation.
* The Windows "spawn" start method makes process start-up expensive (3 to 32 seconds in our runs). Linux would be much cheaper. All speedups in this report are based on `execution_time` and exclude start-up, which makes the parallel modes look better than they are for short jobs. Section 3.2 and 4.2 give the numbers with start-up included.
* The graph multiprocessing timings include the creation of the pool and the shared memory, while the Dask timings do not include cluster start-up. The comparison between those two modes for the graph engine is therefore not completely fair, and the multiprocessing numbers are pessimistic.
* The K-Means Dask start-up is reported as 0 because the cluster is created outside the timed part. Its total time is not comparable to the Dask total time of the other engines.
* K-Means multiprocessing with 1 worker is already faster than the sequential K-Means. We did not find out why, so some of the multi-worker speedups of K-Means may not be due to parallelism alone.
* Per-task statistics (communication overhead, load imbalance, worker utilization) exist only for Monte Carlo and for the scheduling experiment. K-Means and the graph engines do not provide them, so these metrics are empty for those engines.
* The scheduling experiment uses a synthetic task, not one of the real algorithms.
* Peak memory is a sum of per-process peaks and can be an overestimate when processes share pages. A worker that starts and ends between two samples (50 ms) can be missed.
* Graph sizes stop at 50,000 nodes, so the point where parallel PageRank would pay off was not reached.
* Fault tolerance is outside the scope of this report.

---

## 12. Conclusions

1. Parallel computing only helps when the work is large enough. For Monte Carlo with 100,000 simulations and K-Means with 10,000 points, the sequential version is as fast or faster. For Monte Carlo with 10,000,000 simulations, multiprocessing with 4 workers is 3.7 times faster with an efficiency of 0.93.
2. The structure of the algorithm decides how well it scales. Independent tasks (Monte Carlo) scale almost linearly. Algorithms that must synchronize at every iteration (K-Means, PageRank) scale worse, and PageRank on our graph sizes does not scale at all.
3. For Monte Carlo and K-Means, multiprocessing was faster than Dask in execution time on this single machine, and it also used less memory in Monte Carlo and the graph engines (K-Means was the opposite). Dask has a higher per-task and start-up cost, and its main advantage (running on several machines) cannot show on one laptop. For the graph engines Dask was faster than multiprocessing, but the multiprocessing time there includes the pool set-up (section 5), so that comparison is not fair.
4. Start-up cost is a big part of the total time on Windows, and it grows with the number of workers for K-Means. A pool or cluster should be created once and reused. For short jobs, the sequential code is the better option.
5. Scheduling and chunk size are the two settings that can be tuned without changing the algorithm. Dynamic scheduling reduced the load imbalance from 1.94 to 1.03 and the time by 43% compared with static block scheduling. The best chunk size gives about 2 to 3 tasks per worker or more (here 10 tasks for 4 workers); chunks that are too small make the overhead dominate, especially in Dask, and chunks that are too large leave workers idle.
6. Memory grows with the number of workers because each one is a separate process. This has to be considered on machines with little RAM.

---

## 13. How to reproduce

From the project root. The workers value should not be larger than the number of physical cores.

```
pip install -r requirements.txt
pip install reportlab scikit-learn

python -m performance.benchmark --demo montecarlo --out performance/results --workers 2 4 --sims 100000 1000000 10000000 --repeat 3

python -m experiment_manager.benchmark_suite --engine kmeans --preset project --workers 1 2 4 --repeat 3 --results tmp_history --out performance/results/kmeans
python -m experiment_manager.benchmark_suite --engine graph --algorithm pagerank --preset project --workers 1 2 4 --repeat 3 --results tmp_history --out performance/results/graph_pagerank
python -m experiment_manager.benchmark_suite --engine graph --algorithm bfs --preset project --workers 1 2 4 --repeat 3 --results tmp_history --out performance/results/graph_bfs
```

The scheduling and chunk-size experiments come from `python -m performance.benchmark --demo scheduling` and `--demo chunks`. The `tmp_history` folder is only a temporary experiment history and is not committed.

Close other programs during the runs. Browsers and similar programs change the timing.

The tests for the performance package:

```
python -m pytest performance experiment_manager -q
```

## 14. File index

| File or folder | Content |
|---|---|
| `hardware.json` | Machine and library versions |
| `montecarlo_comparison.csv`, `montecarlo_summary.md` | Monte Carlo table and summary |
| `time_*`, `speedup_*`, `efficiency_*`, `memory_*` (`monte_carlo_*.png`) | Monte Carlo charts per size |
| `scalability_monte_carlo.png`, `utilization_monte_carlo.png`, `tasks_monte_carlo.png` | Scalability, worker utilization and task distribution |
| `scheduling_comparison.csv` | Static and dynamic scheduling study |
| `utilization_static_block_before.png`, `utilization_dynamic_after.png`, `tasks_static_block_before.png`, `tasks_dynamic_after.png` | Load balancing before and after |
| `chunk_size_study.csv`, `chunk_size_study.png` | Chunk size study |
| `kmeans/` | K-Means results: `comparison.csv`, `experiments.csv`, `summary.md`, `report.pdf`, `charts/` |
| `graph_pagerank/` | PageRank results, same structure |
| `graph_bfs/` | BFS results, same structure |
