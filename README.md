# Distributed Final Project

A Python desktop application and computational engine for comparing **sequential**, **multi-core (multiprocessing)** and **distributed (Dask)** execution on three large-scale problems: **K-Means clustering**, **graph processing** and **Monte Carlo risk simulation**.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![Dask](https://img.shields.io/badge/Dask-Distributed-orange)
![Status](https://img.shields.io/badge/status-in%20development-yellow)

---

## Table of Contents

1. [Overview](#overview)
2. [Execution Modes](#execution-modes)
3. [Team and Responsibilities](#team-and-responsibilities)
4. [Project Status](#project-status)
5. [Repository Structure](#repository-structure)
6. [Getting Started](#getting-started)
7. [Running the Engines](#running-the-engines)
8. [Shared Infrastructure API](#shared-infrastructure-api)
9. [Performance Metrics](#performance-metrics)
10. [Sample Results](#sample-results)
11. [Team Workflow (Git)](#team-workflow-git)

---

## Overview

The goal of this project is to implement the same algorithms in three execution modes and to measure, compare and explain their performance.

| Problem | Operations |
|---|---|
| **K-Means Clustering** | Manual K-Means on 10K / 100K / 1M points, partial sums per chunk, convergence analysis |
| **Graph Processing** | BFS, shortest path, PageRank, degree centrality on generated and real networks |
| **Monte Carlo Simulation** | Portfolio simulation, average return, probability of loss, Value at Risk, worst-case outcomes (100K / 1M / 10M simulations) |

Advanced topics studied across the engines: dynamic vs static task scheduling, load balancing, fault tolerance, chunk-size optimization and performance monitoring.

## Execution Modes

| Mode | Technology | Description |
|---|---|---|
| Sequential | Plain Python | One process, no parallelism. Used as the baseline for speedup. |
| Multi-Core | `multiprocessing` | Independent chunks are executed by a pool of CPU processes. |
| Distributed | `dask.distributed` | Chunks are submitted as tasks to Dask workers; partial results are aggregated. |

## Team and Responsibilities

| # | Member | Role | Main deliverable |
|---|---|---|---|
| 1 | Mohamed Tarek | K-Means Engine | K-Means in 3 modes + tests |
| 2 | Mohamed Abdelhamed | Graph Traversal Engine | BFS and shortest path in 3 modes + tests |
| 3 | Fatma Saber | Graph Analytics Engine | Degree centrality and PageRank in 3 modes + tests |
| 4 | Fatma Hassan | Monte Carlo Engine | Portfolio risk simulation in 3 modes + tests |
| 5 | Fatma Mohamed | Distributed Infrastructure | Dask cluster, chunking, aggregation, task scheduling |
| 6 | Farida Asem | Performance and Optimization | Monitoring, speedup/efficiency, scheduling and load-balancing analysis, performance reports |
| 7 | Mahmoud | Fault Tolerance and Experiment Management | Failure detection and recovery, experiment manager, benchmarks, CSV/PDF export |

## Project Status

- [x] Distributed infrastructure (`distributed_infrastructure/`)
- [x] Graph analytics: degree centrality and PageRank (`graph_analytics/`)
- [x] Graph traversal: BFS and shortest path (`graph_analytics/traversal.py`, `graph_analytics/graph_builder.py`)
- [x] Monte Carlo engine (`monte_carlo/`)
- [ ] K-Means engine
- [ ] Performance and optimization package (Member 6)
- [ ] Fault tolerance and experiment manager (Member 7)
- [ ] Graphical user interface
- [ ] Final report

## Repository Structure

```
Distributed_Final_Project/
├── distributed_infrastructure/    Shared Dask utilities (Member 5)
│   ├── cluster_manager.py         create_cluster / close_cluster
│   ├── worker_manager.py          worker and cluster status
│   ├── chunk_manager.py           data splitting and chunk ranges
│   ├── task_scheduler.py          dynamic / static submission, retry
│   ├── aggregation.py             partial-result aggregation
│   └── utils.py                   Timer, system info, speedup, efficiency
├── graph_analytics/               Graph processing: BFS/Shortest Path (Member 2) + Degree centrality/PageRank (Member 3)
│   ├── graph_builder.py           random & synthetic graph generators (`generate_graph`, `generate_synthetic_graph`)
│   ├── traversal.py               BFS and shortest path in 3 modes (Member 2)
│   ├── tests/                     synthetic, real-dataset, Dask and traversal tests (`test_traversal.py`)
│   └── benchmarks/                benchmark script and saved results
├── monte_carlo/                   Monte Carlo engine (Member 4)
│   ├── engine.py                  sequential / multiprocessing / distributed runners
│   ├── market_model.py            correlated market model
│   ├── simulation_core.py         per-chunk simulation
│   └── monitoring.py              CPU / RAM resource monitor
├── kmeans_engine/                 K-Means engine: sequential / multiprocessing / Dask (Member 1)
├── performance/                   Monitoring, speedup/efficiency, run records, charts (Member 6)
├── fault_tolerance/               FaultTolerantRunner: failure detection and recovery (Member 7)
├── experiment_manager/            Runs any engine in any mode, history, CSV/PDF export (Member 7)
├── data/                          Shared datasets (financial analytics dataset)
├── test_cluster.py                Tests for the shared infrastructure
├── test_monte_carlo.py            Tests for the Monte Carlo engine
├── run_monte_carlo_benchmark.py   Monte Carlo benchmark runner
├── conftest.py                    Shared pytest fixtures
├── comparison.csv                 Graph benchmark comparison
├── MONTE_CARLO_README.md          Detailed Monte Carlo documentation
└── requirements.txt               Pinned dependencies
```

Each engine has its own detailed documentation: see [`graph_analytics/README.md`](graph_analytics/README.md) and [`MONTE_CARLO_README.md`](MONTE_CARLO_README.md).

## Getting Started

### Prerequisites

- Python 3.11 or newer (recommended)
- Git
- Visual Studio Code (recommended) and GitHub Desktop (optional)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Fareeda1310/Distributed_Final_Project.git
cd Distributed_Final_Project

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

> **Windows note:** any script that starts multiprocessing or a Dask cluster must be guarded with `if __name__ == "__main__":`.

## Running the Engines

### Tests

```bash
python -m pytest -v                                   # all tests
python -m pytest graph_analytics -v                   # graph analytics & traversal
python -m pytest graph_analytics/tests/test_traversal.py -v  # graph traversal (BFS & shortest path)
python -m pytest fault_tolerance -v                    # fault tolerance (run from the project root)
python -m pytest experiment_manager -v                # experiment manager (incl. K-Means integration)
python test_monte_carlo.py                            # Monte Carlo tests (~1 min)
python test_monte_carlo.py --full                     # include the 10M-simulation comparison
```

### Benchmarks

```bash
# Monte Carlo: 100K / 1M / 10M simulations in all three modes
python run_monte_carlo_benchmark.py
python run_monte_carlo_benchmark.py --experiment all  # + chunk size, scheduling, accuracy

# Graph analytics: sequential vs multiprocessing vs Dask
python -m graph_analytics.benchmarks.benchmark
python -m graph_analytics.benchmarks.benchmark --sizes 5000 10000 20000 --processes 1 2 4
```

### Minimal usage example (Monte Carlo)

```python
import monte_carlo                       # import before numpy (limits BLAS threads)
from monte_carlo import SimulationConfig, run_simulation, load_market_data

if __name__ == "__main__":
    market = load_market_data()
    cfg = SimulationConfig(
        n_simulations=1_000_000,
        chunk_size=100_000,
        n_workers=4,
        mode="distributed",              # sequential | multiprocessing | distributed
        scheduling="dynamic",            # dynamic | static
        seed=42,
    )
    result = run_simulation(market, cfg)
    print(result["statistics"])
```

### Minimal usage example (Graph Traversal — BFS & Shortest Path)

```python
from graph_analytics import (
    generate_graph,
    bfs_sequential,
    bfs_multiprocessing,
    bfs_dask,
    shortest_path_dask,
)

if __name__ == "__main__":
    graph = generate_graph(num_nodes=500, density=0.2, seed=42)
    sources = list(range(1, 51))
    pairs = [(1, 100), (2, 250), (10, 400)]

    r_seq = bfs_sequential(graph, sources)
    r_mp = bfs_multiprocessing(graph, sources, num_processes=2)
    r_dask = bfs_dask(graph, sources, n_workers=2)
    sp_dask = shortest_path_dask(graph, pairs, n_workers=2)
    print(r_seq.visited_counts[1], sp_dask.distances)
```

## Shared Infrastructure API

All engines build on `distributed_infrastructure`:

```python
from distributed_infrastructure import (
    create_cluster, close_cluster,        # Dask cluster lifecycle
    chunk_ranges, split_data,             # chunking
    submit_tasks, submit_static,          # dynamic / static scheduling
    gather_results, iter_completed,       # collecting results and progress
    run_with_retry,                       # simple fault tolerance
    aggregate_sum, aggregate_arrays,      # combining partial results
    Timer, speedup, efficiency,           # measurement helpers
)
```

Default cluster settings live in `distributed_infrastructure/config.py` (2 workers, 1 thread per worker, 1 GB memory limit per worker).

## Performance Metrics

The project evaluates every engine with the following metrics:

| Metric | Definition |
|---|---|
| Execution time | Wall-clock time of the computation |
| Speedup | `T_sequential / T_parallel` |
| Parallel efficiency | `Speedup / number_of_workers` |
| Scalability | Behaviour as workers and data size grow |
| Communication overhead | Time spent on transfer and serialization beyond pure computation |
| Memory consumption | Peak RAM of the driver and all worker processes |
| Worker utilization | Busy time of each worker relative to total run time |

## Sample Results

Graph analytics benchmark on the shared network (20,000 nodes, 100,000 edges, 2 workers), from `comparison.csv`:

| Algorithm | Sequential (s) | Multiprocessing (s) | Dask (s) | Result matches sequential |
|---|---|---|---|---|
| Degree centrality | 0.003 | 0.267 | 0.243 | Yes |
| PageRank | 0.636 | 0.961 | 0.979 | Yes |

On small workloads the cost of starting processes and moving data is larger than the computation itself, so parallel modes are not always faster. This is why the project studies chunk size, overhead and scalability rather than assuming parallel is better.

## Team Workflow (Git)

1. Always update before starting work: `git pull`
2. Work on your own branch, for example `performance-member6`.
3. Keep changes inside your own folder to avoid merge conflicts.
4. Commit with a short, clear message, then push your branch.
5. Open a Pull Request on GitHub; at least one teammate reviews and merges it.
6. Do not commit large generated datasets, virtual environments or result dumps. The Python `.gitignore` already covers common cases.

## Fault Tolerance, Retry and Events (Phase 3)

### Running on Windows

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m gui.main                          :: start the GUI
python -m pytest -v                         :: all tests
python -m pytest -m "not slow" -v           :: skip the slow real worker-kill tests
```

### Retry, back-off and error classes

`fault_tolerance.RetryPolicy(max_retries, base_delay, factor, max_delay, jitter)` waits
`min(max_delay, base_delay * factor**(attempt-1)) + jitter` seconds before retry number `attempt`.
The default `base_delay=0` retries immediately (the old behaviour); the Experiment Manager passes it as the
parameter `retry_base_delay`. `classify_error` sorts every failure into a class:

| Class | Examples | Retried? |
|---|---|---|
| `transient` | KilledWorker, CommClosedError, OSError, TimeoutError | yes |
| `injected` | InjectedFailure (test harness) | yes |
| `unknown` | anything not listed | yes (the safe choice) |
| `permanent` | ValueError, TypeError, ZeroDivisionError, KeyError | no, `task_gave_up` at once (`reason=permanent_error`) |

### Event categories

Every event keeps its name and `time` and has two extra fields, `category` and `schema` (=1).

| Category | Events |
|---|---|
| `injection` | `worker_killed`, `kill_skipped` |
| `detection` | `worker_lost`, `worker_joined` |
| `failure` | `task_failed`, `task_gave_up`, `timeout`, `fault_injection_error` |
| `retry` | `task_rescheduled` |
| `recovery` | `recovery_summary` |
| `control` | `cancelled` (user action) |

The Experiment Manager keeps the events of **every repetition** (tagged `repetition`, at most 500 per experiment,
`events_truncated` says how many were cut) and stores `fault_summary` (retries, recoveries, failures, workers_lost,
recovered_tasks, `by_repetition`). The CSV has the columns `retries`, `recoveries`, `failures`; both PDF reports
have a "Fault tolerance indicators" table (N/A = not stored).

### Known limitations

- **Static scheduling does not recover**: a task pinned to a dead worker is reported as lost after `timeout`. Retry
  of failed tasks works with dynamic scheduling only.
- **Monte Carlo** has its own worker-kill and recovery path (not `FaultTolerantRunner`); it only shares the event schema.
- **K-Means recovery** re-scatters the lost chunks from the driver; the recovery time is reported separately
  (`recovery_time`) and such runs are left out of speedup comparisons.
- **Windows**: there is no `SIGKILL`, so a worker is stopped with `SIGTERM`. It is tested on Linux by simulating the
  missing `SIGKILL`, not yet on a real Windows machine.
- **CPU figures are system-wide**: a killed worker and its replacement affect them; do not read CPU values of a run with faults as clean.
- The driver or the Dask scheduler dying cannot be recovered; the run must be restarted.
- Real worker-kill tests start real clusters and are slow on one core (`@pytest.mark.slow`).

## Course Context

Final project for the Distributed Computing course. Programming language: Python. Team size: 7.
