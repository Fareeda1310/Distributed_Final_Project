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
| `kmeans` | `data_size` = points (synthetic investors, standardized). `params`: `n_clusters` (5), `max_iterations` (100), `tolerance` (1e-4). `seed` seeds both the data and the initial centroids. `scheduling` is ignored. `distributed` mode = Dask. Result metadata (inertia, iterations, converged, n_clusters, empty_cluster_events, checksums, ...) is in `record["extra"]` |

Connecting another engine = one function in `runners.py` (copy `run_monte_carlo`) plus
`register_engine("name", runner)`; nothing else changes.

## For the GUI (Member's screens)

* **Start / Stop:** `thread, stop = manager.run_async(config, progress_cb, on_finish)`; the Stop button calls `stop.set()`.
  The GUI stays responsive because the experiment runs in a background thread.
* **Monitoring (Screen 4):** `progress_cb` receives `completed_tasks`, `failed_tasks`, `progress`, `elapsed`, `active_workers`...
* **Invalid input:** `config.validate()` raises `ValueError` (show it to the user). Errors *inside* an engine do not raise:
  the experiment is saved with `status="failed"` and `error`.
* **History (Screen 6):** `list_experiments()`, `load(id)`, `delete(id)`, `compare(ids)`, `export_csv`, `export_pdf`.
* **Failure information:** `exp["fault_events"]` holds the events to display after a fault-tolerance run.

Storage: one JSON file per experiment in `<results_dir>/experiments/`.

## Reliability (Phase 2)

* **Ids** are `exp_<YYYYmmdd_HHMMSS>_<32 hex UUID4>` and are never reused (an existing file is never overwritten by a new
  experiment). Older files with short ids (`exp_20261201_101010_ab12`) still load and are listed next to new ones.
* **The config you pass in is never modified.** The engine receives a private copy (a fresh one for every repetition).
  An experiment without a name is named after its id; the saved `name` / records use it, your `ExperimentConfig` keeps `name=""`.
* **What is saved** (besides `config`, `records`, `status`, `error`, `fault_events`, `wall_time`):
  * `result_summary`: `{"engine", "algorithm", "seed", "dataset_checksum", "runs": [{"repetition", "status", "error", "summary"}]}`.
    `summary` is a small, engine-specific result: K-Means centroids / cluster sizes / inertia / checksums, Monte Carlo
    mean, std, VaR, expected shortfall..., graph headline numbers (top nodes, iterations, visited counts...), fault-tolerance
    counters. Raw datasets and per-node / per-point arrays are never stored. `dataset_checksum` exists for engines that compute
    one (K-Means); the other engines are reproducible from `seed` + `config`. An engine may return its own `"summary"` dict
    from its runner; without one the value is `None`.
  * `execution_config`: what was `requested`, what the engine actually used (`effective`: mode, workers, chunk size, scheduling,
    tasks), the `seed` and the `environment` (Python, platform, CPU count).
  * `schema_version` (2). Files without it are Phase 1 files; missing keys are filled with defaults when loading (nothing is rewritten).
* **Atomic writes:** every file is written to a temporary file, flushed, then moved over the target (`os.replace`, retried a few times
  on Windows). A crash or Ctrl-C leaves the previous file untouched; a leftover `*.tmp` is ignored by the history and safe to delete.
  If saving fails, `run()` still returns the finished experiment with a `save_error` key (and logs an error) instead of losing it.
* **Corrupted history:** an unreadable file (truncated JSON, wrong structure, ...) is logged with `logging.getLogger("experiment_manager").warning`,
  listed in `manager.load_errors` (`[{"file", "error"}]`) and skipped; the other experiments load normally. Files are never deleted or
  changed. `manager.load(id)` raises `ExperimentLoadError` (a `ValueError`) for a corrupted file and `FileNotFoundError` for a missing one.
  Methods that take `ids` skip a missing / corrupted id with a warning.
* **Statuses are honest:** `completed` only if every repetition completed. A raised exception, an unknown status, a malformed runner result or
  `"completed"` without a run record all make the experiment `failed` (with an `error`); a Ctrl-C saves it as `cancelled` and re-raises.
* **`run_many(configs, progress, stop_event)`** returns exactly one experiment per configuration, in order. An invalid configuration or a
  failing engine only fails its own experiment (saved as `failed` with the error). After `stop_event.set()` the running experiment ends as
  `cancelled` and every remaining configuration is returned (and saved) as `cancelled` without running. `run()` itself still raises
  `ValueError` for an invalid configuration.
* **`compare(ids=None, include=())`:** by default only `completed`, non-fault-injected experiments are compared. `include` adds categories
  back: `"partial"`, `"failed"`, `"cancelled"`, `"fault_injected"` (a name, a list, or `"all"`); an experiment needs *all* of its
  categories included. Fault-injected = `kill_worker_after` / `fail_chunks` / `fail_tasks` set, or fault events recorded.
  Speedup and efficiency are computed only against a sequential run of the **same workload** (engine, algorithm, data size, seed, and
  engine parameters; fault-injection options do not count); otherwise they are `NaN`. The result has a `comparison_group` column.
  Records with a missing / non-positive / non-finite time or invalid worker count are ignored with a warning.
  The PDF report, `export_comparison_csv(path, ids, include)` and the benchmark suite use the same rules; the history CSV still lists everything.

## Benchmark suite (scalability)

```bash
python -m experiment_manager.benchmark_suite --engine monte_carlo --preset quick
python -m experiment_manager.benchmark_suite --engine monte_carlo --preset project --repeat 3 --workers 1 2 4 8
python -m experiment_manager.benchmark_suite --engine graph --algorithm pagerank --sizes 5000 20000 --workers 1 2 4
```

For each size it runs a sequential baseline, then multiprocessing and distributed with every worker count, and writes
`experiments.csv`, `comparison.csv` (speedup, efficiency), charts (Member 6's `charts.py`), `summary.md` and `report.pdf`.
Use `--repeat 3` for the final numbers and close other programs while it runs.

Tests: `python -m pytest experiment_manager -v` (`test_experiment_manager.py` = Phase 1, `test_phase2_reliability.py` = Phase 2).
