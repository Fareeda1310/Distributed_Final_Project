# Scaling runner - fixes (Member 3)

Files (same layout as the previous ZIP; copy over `graph_analytics/` yourself - nothing was integrated):
- benchmarks/scaling_benchmark.py  (replaces the older file of the same name in benchmarks/)
- benchmarks/scaling_report.py     (CSV columns changed, see below)
- tests/test_scaling_output.py     (updated to the new columns)
- tests/test_scaling_runner_safety.py (new, one test class per fix)

Not touched: algorithms, timed_runs.py, compare_timing.py, other members' files, results/old_results,
results/new_results, the stray graph_analytics/scaling_benchmark.py.

## Fixes
1. _reject_archived: only the results ROOT and old_results/ + new_results/ (and their contents, case-insensitive)
   are refused; results/new/ is allowed. Files are opened with exclusive-create ("x"): no overwrite is possible.
2. One Pool/cluster alive at a time: no cluster is created at start-up or cached; a cluster is created per
   configuration and closed in `finally` before the next one starts.
3. Dask Cold = create + readiness probe + run + close, a fresh cluster per repeat (protocol of timed_runs).
   Warm = call on a cluster verified before the window; one cluster per configuration, closed afterwards.
4. Every configuration is isolated (ERROR / SKIPPED rows, experiment continues); same for graph generation and
   the Sequential baseline (dependants become SKIPPED).
5. Pre-flight is labelled an estimate; it is re-checked per configuration against the RAM free at that moment;
   MemoryError is isolated; free RAM and parent RSS are stored per row.
6. Sequential/Multiprocessing call timed_runs.run_cold / run_warm directly. Dask mirrors them in the runner.
   Documented differences: --dask-memory-limit is passed to create_cluster; Sequential uses one set of
   repeats for both Cold and Warm; no extra untimed warm-up run (like timed_runs, warmup_runs=0).

## CSV columns changed
init_s / exec_* / total_* / speedup_exec|total  ->  cold_startup_s, cold_exec_s, cold_shutdown_s, cold_total_s,
warm_exec_median_s/min/max, warm_total_s, speedup_warm, speedup_cold, efficiency_*, plus status, error,
ready_workers, ram_available_gb. boot_wait_est_s was dropped (pools are probe-verified before use).

## Tested (Python 3.12.3, Linux sandbox, 1 CPU): 35 tests OK (11 updated/existing + 24 new)
Real: spawn Pools on 300-node graphs. FAKE: Dask infrastructure. Real Dask was NOT run.
