# Performance and Optimization (Member 6)

Engine-independent tools to **measure, compare and optimize** every engine of the project in its three execution modes (sequential, multiprocessing, Dask distributed).

| Module | What it does | Project requirement |
|---|---|---|
| `monitor.py` | Live monitor: CPU, RAM, active workers, completed / failed tasks, progress %, elapsed time. `snapshot()` for the GUI, `summary()` for reports. `profile_call()` measures any function. | C. Monitoring Engine, 5.5 |
| `metrics.py` | Speedup, efficiency, Karp-Flatt serial fraction, Amdahl limit, load imbalance, worker utilization, communication overhead, task statistics. | 7. Performance Evaluation |
| `scheduling.py` | **Static** (block, round-robin, LPT) vs **dynamic** scheduling with real worker processes, per-task and per-worker timing. | 5.1 Scheduling, 5.2 Load balancing |
| `adapters.py` | Converts the result of an engine (Monte Carlo, graph, **K-Means**) into one standard *run record*; validates it. | glue between engines |
| `analysis.py` | Comparison table (speedup / efficiency vs the sequential run), CSV export, summary. | Screen 5 and 6 |
| `charts.py` | The 7 required charts as PNG files + chunk-size chart. | D. Visualization Engine |
| `benchmark.py` | Ready experiments (`python -m performance.benchmark`). | experiments |
| `tests/` | 53 automated tests (every audit finding has a test). | 8. Testing |

## Quick start (from the project root)

```bash
pip install -r requirements.txt
python -m pytest performance -v                       # tests
python -m performance.benchmark --demo scheduling     # static vs dynamic + load balancing
python -m performance.benchmark --demo montecarlo     # 3 modes x workers x data sizes
python -m performance.benchmark --demo chunks         # chunk-size study
python -m performance.benchmark --demo all --workers 2 4 8
```

Add `--no-distributed` to skip Dask for a quick check. Results (CSV, PNG charts, `*_summary.md`) are written to `performance/results/`.

> On Windows, run scripts from a file that contains `if __name__ == "__main__":` (the benchmark already does).

## How the pieces fit together

```
engine result ──► adapters ──► run record ──► analysis.build_comparison ──► table (speedup, efficiency ...)
                                   │                                              │
 monitor / profile_call ───────────┘                                              ├─► export_csv  (Experiment Manager / GUI)
                                                                                  └─► charts      (GUI Screen 5, report)
```

A *run record* is one flat dictionary (one experiment). The fields are listed in `adapters.RECORD_FIELDS`.
`make_record` rejects impossible values (time <= 0 or not finite, workers < 1, a sequential run with more than 1 worker, unknown status).

## Timing contract (same meaning for every engine and mode)

| Field | Meaning |
|---|---|
| `execution_time` | compute phase only: everything after the pool / cluster is ready |
| `startup_time` | one-off start of the pool / cluster (0 for sequential) |
| `total_time` | `startup_time + execution_time` |
| `data_load_time` | generating / loading the input, measured outside the timed phase |

**Speedup is always computed from `execution_time`** (steady-state compute). Use `total_time` to discuss the end-to-end cost of a one-off run. Known limit: the graph *multiprocessing* engine creates its pool inside its own timed region and does not report it, so its `startup_time` is empty and its `execution_time` is slightly pessimistic compared with Dask (open issue for the graph owners).

## What enters a comparison table

`analysis.build_comparison` keeps **clean runs only**: status `completed`, no failed tasks, no fault injection, valid time. The others are counted in `df.attrs["excluded"]`. Repetitions are summarised with the **median** (`execution_time_std/min/max` show the spread). The sequential baseline is the median of the sequential runs with the same engine, data size and chunk size (fallback: the fastest sequential configuration). `ExperimentManager.compare()` uses the current session by default (`include_history=True` for everything).

## Monitoring method

* **CPU**: CPU seconds of the driver and all child processes. `cores_used = cpu_seconds / elapsed`; `avg_cpu_percent` is the share of the whole machine used by the experiment. System-wide CPU is reported separately (`system_cpu_*`). CPU used by workers that already existed before the run (a warm Dask cluster) is not counted. For runs shorter than about 0.1 s the monitor's own sampling dominates: do not interpret their CPU.
* **RAM**: `peak_memory_mb` = driver peak + sum of every child's peak (OS-reported per-process peaks, so short spikes inside a live process are caught). This is an upper bound of the simultaneous peak, and shared pages (graph shared memory) may be counted twice. Memory of workers that were already alive is inside the baseline, so `memory_increase_mb` understates their cost. A child that starts and exits between two samples can still be missed on Windows.
* **Workers**: child processes without the multiprocessing resource tracker, or `workers_fn` (recommended for Dask).
* **Memory limit**: `memory_limit_from_client(client)` returns the total Dask worker limit; `make_record(..., memory_limit_mb=...)` then fills `memory_peak_ratio` (warn above about 0.85).

## Using it from other parts of the project

**Monte Carlo (already connected):**
```python
import monte_carlo                              # import before numpy
from performance import record_from_monte_carlo
record = record_from_monte_carlo(run_simulation(market, cfg))
```

**Graph analytics (needs CPU / RAM, so wrap the call):**
```python
from performance import profile_call, record_from_graph_result
result, perf = profile_call(pagerank_multiprocessing, graph, num_processes=4)
record = record_from_graph_result(result, data_size=graph.num_nodes, perf=perf)
```

**K-Means (connected):** `experiment_manager.runners.run_kmeans` runs the engine under `profile_call` and uses `record_from_kmeans`.

**Connecting a new engine** - three lines, no change in this package:
```python
from performance import make_record
record = make_record("kmeans", "distributed", n_workers=4, data_size=1_000_000,
                     execution_time=12.3, chunk_size=50_000, peak_memory_mb=850,
                     completed_tasks=20, failed_tasks=0)
```
`mode` must be `sequential`, `multiprocessing` or `distributed`. To get speedup for an engine, run it once in `sequential` mode with the same `data_size`.

**Live monitoring for the GUI (Screen 4):**
```python
from performance import PerformanceMonitor
monitor = PerformanceMonitor(workers_fn=lambda: len(client.scheduler_info()["workers"]))
monitor.start()
# in the engine's progress callback:  monitor.update_tasks(completed, failed, total)
# in a GUI timer (every 200-500 ms):  gui.show(monitor.snapshot())
monitor.stop(); print(monitor.summary())
```

**Comparison + charts for the GUI (Screens 5 and 6):**
```python
from performance import analysis, charts
df = analysis.build_comparison(records)             # list of run records
analysis.export_csv(df, "results/experiments.csv")
charts.plot_speedup(df, "results/speedup.png", engine="monte_carlo", data_size=1_000_000)
```

## Definitions

| Metric | Formula / meaning |
|---|---|
| Speedup | `T_sequential / T_parallel` |
| Efficiency | `speedup / workers` (1.0 = ideal) |
| Serial fraction (Karp-Flatt) | `(1/S - 1/p) / (1 - 1/p)`; grows when overhead limits the speedup |
| Load imbalance | `max(worker busy time) / mean(worker busy time)`; 1.0 = balanced |
| Worker utilization | `worker busy time / wall time` |
| Communication overhead | `wall - sum(task times) / workers` (dispatch, serialization, transfer, waiting, imbalance); same definition as the Monte Carlo engine |
| Memory | peak RSS of the driver plus all child processes |

## Scheduling and load balancing (what the experiment shows)

* **Static block (baseline, "before optimization")**: task `i` goes to a fixed worker before the run. If the tasks are uneven, one worker gets the heavy ones and the others wait (high imbalance, low utilization).
* **Static round-robin**: simple interleaving, usually much better when cost grows along the task list.
* **Static LPT (Longest Processing Time first)**: the load-balancing strategy. It needs a cost estimate per task and gives the heaviest task to the least-loaded worker.
* **Dynamic**: workers pull the next task from a shared queue. No estimate needed and it adapts to surprises, but each task costs one dispatch, so very small tasks increase the overhead.

`compare_scheduling()` runs all of them on the same tasks and reports time, imbalance, utilization, overhead and the improvement over the baseline.

## Notes for the report

* Run the final experiments on the machine used for the demo, on a quiet system (close the browser). Use `--repeat 3`: every demo repeats, drops one warm-up run and reports the median. Keep `--workers` at or below the number of logical cores (the benchmark warns otherwise).
* Every result folder gets a `hardware.json` (CPU, cores, RAM, Python and library versions): quote it in the report.
* On small workloads, starting processes and moving data costs more than the computation: parallel modes can be slower than sequential. This is a valid finding; explain it with the overhead numbers.
* `execution_time` excludes the one-time pool / cluster start-up, which is reported separately as `startup_time` (see the timing contract).
