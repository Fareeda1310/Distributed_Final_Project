# K-Means Engine

Run all commands from the project root.

    python -m pytest kmeans_engine/tests

Open `kmeans_experiments.ipynb` to run the experiments.

## Results saving and reporting

Benchmark results are stored in `kmeans_engine/benchmarks/results/`:

- `kmeans_results.csv` - append-only record of every benchmark (duplicates are skipped, earlier rows are never rewritten).
- `kmeans_report.md` - regenerated from the CSV after every save.

`benchmark.run_experiment_group("dataset_size", ...)` saves automatically. To register the already-measured 10K / 100K
results and regenerate the report (no experiment is run):

    python -m kmeans_engine.benchmarks.results_store

Tests: `python -m unittest kmeans_engine.tests.test_results_store`

## Measurement notes (sequential baseline, chunks, monitor window)

* **Sequential = one core.** `run_sequential_kmeans` runs its fit inside `threads.single_thread()`
  (`threadpoolctl.threadpool_limits(limits=1)`), so BLAS / OpenMP threads cannot make the baseline use more than one
  core. Only the sequential path is limited; the parallel engines are unchanged. If a sequential run still reports
  more than one core, run `python -m performance.diagnose_sequential_cores` on that machine: it lists the CPU time of
  every thread and says who used the extra core.
* **Same chunks everywhere.** `run_sequential_kmeans(..., chunk_size=N)` processes the same chunk partition the
  parallel engines use, one chunk after the other (`chunk_size=None` = whole data set, as before). The benchmark suite
  gives every config of a data size, the baseline included, one chunk size and at least 3 repetitions
  (`experiment_manager.benchmark_suite`, `--chunk-size`, `--repeat`).
* **CPU / memory window = timed phase.** All three engines accept `on_timed_start` / `on_timed_end` hooks; the
  Experiment Manager passes the monitor's `phase_start` / `phase_end` (`profile_call(..., timed_phase=True)`), so the
  monitored window is the engine's execution time, not pool / cluster start-up. The record stores
  `extra["monitor_scope"]` ("timed phase" or "whole call").
