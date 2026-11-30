# Experiment Manager and Benchmark Suite (Member 7)

One shared place to run experiments on every engine and mode, save their configuration and results, compare
them and export CSV / PDF.

```python
import experiment_manager                       # keep this import before numpy
from experiment_manager import ExperimentConfig, ExperimentManager

manager = ExperimentManager("results")
exp = manager.run(ExperimentConfig(engine="monte_carlo", mode="distributed",
                                   data_size=1_000_000, n_workers=4, repetitions=3))
manager.list_experiments()                      # history table (Screen 6)
manager.compare()                               # DataFrame with speedup / efficiency
manager.export_csv("history.csv");  manager.export_pdf("report.pdf")
```

On Windows the script must use `if __name__ == "__main__":`.

## Engines

| `engine` | Notes |
|---|---|
| `monte_carlo` | `data_size` = simulations. `params`: `kill_worker_after`, `fail_chunks`, `retries`, `skew` |
| `graph` | `algorithm` = `pagerank` / `degree` / `bfs` / `shortest_path`; `data_size` = nodes. `params`: `avg_degree`, `n_sources`, `n_pairs` |
| `fault_tolerance` | failure demo: `data_size` = tasks (distributed only). `params`: `kill_worker_after`, `fail_tasks`, `max_retries` |
| `kmeans` | **not connected yet**: Member 1's engine is not in the repository. Gives a clean "failed" experiment until then |

Connecting K-Means later = one function in `runners.py` (copy `run_monte_carlo`) plus
`register_engine("kmeans", run_kmeans)`; nothing else changes.

## For the GUI (Member's screens)

* **Start / Stop:** `thread, stop = manager.run_async(config, progress_cb, on_finish)`; the Stop button calls `stop.set()`.
  The GUI stays responsive because the experiment runs in a background thread.
* **Monitoring (Screen 4):** `progress_cb` receives `completed_tasks`, `failed_tasks`, `progress`, `elapsed`, `active_workers`...
* **Invalid input:** `config.validate()` raises `ValueError` (show it to the user). Errors *inside* an engine do not raise:
  the experiment is saved with `status="failed"` and `error`.
* **History (Screen 6):** `list_experiments()`, `load(id)`, `delete(id)`, `compare(ids)`, `export_csv`, `export_pdf`.
* **Failure information:** `exp["fault_events"]` holds the events to display after a fault-tolerance run.

Storage: one JSON file per experiment in `<results_dir>/experiments/`.

## Benchmark suite (scalability)

```bash
python -m experiment_manager.benchmark_suite --engine monte_carlo --preset quick
python -m experiment_manager.benchmark_suite --engine monte_carlo --preset project --repeat 3 --workers 1 2 4 8
python -m experiment_manager.benchmark_suite --engine graph --algorithm pagerank --sizes 5000 20000 --workers 1 2 4
```

For each size it runs a sequential baseline, then multiprocessing and distributed with every worker count, and writes
`experiments.csv`, `comparison.csv` (speedup, efficiency), charts (Member 6's `charts.py`), `summary.md` and `report.pdf`.
Use `--repeat 3` for the final numbers and close other programs while it runs.

Tests: `python -m pytest experiment_manager -v`.
