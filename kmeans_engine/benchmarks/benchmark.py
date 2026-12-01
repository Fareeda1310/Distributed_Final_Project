import uuid

import numpy as np
import pandas as pd

from .. import kmeans_core
from ..dask_engine import DASK_REGISTRY, DaskClusterRegistry, run_dask_kmeans
from ..multiprocessing_engine import run_multiprocessing_kmeans
from ..sequential import run_sequential_kmeans
from ..validation import VALIDATION_FIELDS, validation_fields
from . import results_store

MODE_ORDER = ["sequential", "multiprocessing", "dask"]
PARALLEL_MODES = ["multiprocessing", "dask"]
MODE_COLORS = {"sequential": "tab:blue", "multiprocessing": "tab:orange", "dask": "tab:green"}

SEQUENTIAL_BASELINES = {}
CONFIGURATION_RUNS = {}
EXPERIMENT_RECORDS = []
CONFIGURATION_COUNTER = [0]
PENDING_RECORDS = []
COLD_WARM_EXPERIMENTS = {
    "sequential": "cold_warm_sequential",
    "multiprocessing": "cold_warm_multiprocessing",
    "dask_cold": "cold_warm_dask_cold",
    "dask_warm": "cold_warm_dask_warm",
}
SESSION_ID = uuid.uuid4().hex[:8]


def validate_repeats(repeats):
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError(f"repeats must be an integer >= 1, got {repeats!r}")
    return repeats


def repeat_and_take_median(run_function, repeats):
    """Run `run_function` `repeats` times and return the last run with each timing component aggregated.

    Aggregation rules (every component is aggregated across all repeats, never taken from a single run):
      execution_time - median of the per-run execution times (min/max are kept alongside).
      transfer_time  - median of the per-run transfer times, so computation_time = execution_time - transfer_time
                       is the difference of two medians taken over the same set of runs. Because each run has
                       transfer_time <= execution_time, this difference is never negative.
      startup_time   - median when every run starts workers (multiprocessing pool); the single cold start when
                       later runs reuse the workers and report 0.0 (Dask cluster).
    """
    validate_repeats(repeats)
    runs = [run_function() for _ in range(repeats)]
    times = [run.execution_time for run in runs]
    selected_run = runs[-1]
    selected_run.execution_times = times
    selected_run.execution_time = float(np.median(times))
    selected_run.transfer_time = float(np.median([run.transfer_time for run in runs]))
    selected_run.execution_time_min = float(min(times))
    selected_run.execution_time_max = float(max(times))
    startup_times = [run.startup_time for run in runs]
    # A multiprocessing pool is started by every run, so its start-up is the median over the repeats. A Dask cluster
    # is only started by the first run (later runs reuse it and report 0.0), so its single cold start is kept.
    if all(startup > 0 for startup in startup_times):
        selected_run.startup_time = float(np.median(startup_times))
    else:
        selected_run.startup_time = float(sum(startup_times))
    return selected_run


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else float("nan")


def next_configuration_id():
    CONFIGURATION_COUNTER[0] += 1
    return CONFIGURATION_COUNTER[0]


def make_run_id(experiment_name, configuration_id):
    return f"{SESSION_ID}-{experiment_name}-{configuration_id}"


def build_record(experiment_name, configuration_id, mode, run, baseline, validate=True):
    cluster_startup_time = 0.0 if mode == "sequential" else run.startup_time
    # total_time is the end-to-end cost built from the aggregated components: start-up + median execution_time, where
    # execution_time = data_transfer_time + computation_time. The sequential baseline has no start-up, so its total
    # equals its median execution_time.
    total_time = cluster_startup_time + run.execution_time
    baseline_total_time = baseline.execution_time
    speedup = safe_ratio(baseline.execution_time, run.execution_time)
    speedup_total = safe_ratio(baseline_total_time, total_time)
    computation_time = run.execution_time - run.transfer_time
    record = {
        "experiment": experiment_name,
        "configuration_id": configuration_id,
        "run_id": make_run_id(experiment_name, configuration_id),
        "timestamp": results_store.timestamp_now(),
        "mode": mode,
        "n_rows": run.n_rows,
        "n_clusters": run.n_clusters,
        "n_workers": run.n_workers,
        "n_chunks": run.n_chunks,
        "chunk_size_used": run.chunk_size,
        "max_iterations": run.max_iterations,
        "tolerance": run.tolerance,
        "iterations": run.iterations,
        "converged": run.converged,
        "execution_time": run.execution_time,
        "execution_time_min": run.execution_time_min,
        "execution_time_max": run.execution_time_max,
        "timing_repeats": len(run.execution_times),
        "startup_time": run.startup_time,
        "cluster_startup_time": cluster_startup_time,
        # Same definitions for every mode: total_time = cluster_startup_time + data_transfer_time +
        # computation_time, and execution_time = data_transfer_time + computation_time. For dask the transfer is
        # scatter(); for sequential there is none; for multiprocessing the data is shipped while the pool
        # starts, so that cost is inside cluster_startup_time and data_transfer_time is 0.
        "data_transfer_time": run.transfer_time,
        "computation_time": computation_time,
        "total_time": total_time,
        "time_per_iteration": computation_time / max(run.iterations, 1),
        "inertia": run.inertia,
        "empty_cluster_events": run.empty_cluster_events,
        "speedup": speedup,
        "efficiency": speedup / run.n_workers,
        "speedup_total": speedup_total,
        "efficiency_total": speedup_total / run.n_workers,
    }
    if validate:
        record.update(validation_fields(baseline, run))
    else:
        record.update({name: None for name in VALIDATION_FIELDS})
    return record


def build_records(experiment_name, configuration_id, runs, validate=True):
    baseline = runs["sequential"]
    return [build_record(experiment_name, configuration_id, mode, runs[mode], baseline, validate) for mode in MODE_ORDER]


def save_records(records):
    pending = PENDING_RECORDS + list(records)
    if not pending:
        return None
    try:
        added, skipped = results_store.save_benchmark_records(pending)
    except Exception as error:  # noqa: BLE001
        PENDING_RECORDS[:] = pending
        print(f"WARNING: {len(pending)} result record(s) could not be written to {results_store.csv_path()}: {error}")
        return None
    PENDING_RECORDS.clear()
    print(f"results saved to {results_store.csv_path()} ({added} added, {skipped} duplicate(s) skipped)")
    return added, skipped


def flush_pending_results():
    save_records([])
    if PENDING_RECORDS:
        raise RuntimeError(
            f"{len(PENDING_RECORDS)} result record(s) are still not saved to {results_store.csv_path()}; "
            "close any program that has the file open and run this cell again."
        )


def record_run(experiment_name, configuration_id, run, baseline):
    record = build_record(experiment_name, configuration_id, run.mode, run, baseline)
    save_records([record])
    return record


def run_three_modes(prepared, n_clusters, n_workers, chunk_size, max_iterations, tolerance, seed, experiment_name=None):
    initial_centroids = kmeans_core.initialize_centroids(prepared.features, n_clusters, seed)
    configuration_id = next_configuration_id() if experiment_name is not None else None
    runs = {}

    def finish(mode, run):
        runs[mode] = run
        if experiment_name is not None:
            save_records([build_record(experiment_name, configuration_id, mode, run, runs["sequential"])])

    finish("sequential", run_sequential_kmeans(prepared.features, initial_centroids, max_iterations, tolerance))
    finish(
        "multiprocessing",
        run_multiprocessing_kmeans(prepared.features, initial_centroids, n_workers, chunk_size, max_iterations, tolerance),
    )
    finish("dask", run_dask_kmeans(prepared.features, initial_centroids, n_workers, chunk_size, max_iterations, tolerance))
    return runs


def measure_dask_cold_and_warm(prepared, initial_centroids, n_workers, max_iterations, tolerance, warm_repeats,
                               on_cold_run=None):
    DASK_REGISTRY.close_all()
    isolated_registry = DaskClusterRegistry()
    runs = []
    try:
        for index in range(1 + warm_repeats):
            run = run_dask_kmeans(
                prepared.features, initial_centroids, n_workers, None, max_iterations, tolerance, registry=isolated_registry
            )
            runs.append(run)
            if index == 0 and on_cold_run is not None:
                on_cold_run(run)
        return runs
    finally:
        isolated_registry.close_all()


def measure_cold_and_warm(prepared, initial_centroids, n_workers, max_iterations, tolerance, repeats, record=True):
    validate_repeats(repeats)
    configuration_id = next_configuration_id() if record else None

    def save(scenario, mode, run, baseline):
        if record:
            save_records([build_record(COLD_WARM_EXPERIMENTS[scenario], configuration_id, mode, run, baseline)])

    sequential = repeat_and_take_median(
        lambda: run_sequential_kmeans(prepared.features, initial_centroids, max_iterations, tolerance),
        repeats,
    )
    save("sequential", "sequential", sequential, sequential)
    multiprocessing_run = repeat_and_take_median(
        lambda: run_multiprocessing_kmeans(
            prepared.features, initial_centroids, n_workers, None, max_iterations, tolerance
        ),
        repeats,
    )
    save("multiprocessing", "multiprocessing", multiprocessing_run, sequential)
    dask_runs = measure_dask_cold_and_warm(
        prepared, initial_centroids, n_workers, max_iterations, tolerance, repeats,
        on_cold_run=lambda run: save("dask_cold", "dask", run, sequential),
    )
    dask_cold = dask_runs[0]
    warm_runs = iter(dask_runs[1:])
    dask_warm = repeat_and_take_median(lambda: next(warm_runs), repeats)
    save("dask_warm", "dask", dask_warm, sequential)
    dask_warm_times = dask_warm.execution_times
    dask_warm_median = dask_warm.execution_time

    return pd.DataFrame(
        [
            {"scenario": "sequential", "startup_s": 0.0, "computation_s": sequential.execution_time,
             "total_s": sequential.execution_time, "computation_min_s": sequential.execution_time_min,
             "computation_max_s": sequential.execution_time_max},
            {"scenario": "multiprocessing (pool start-up reported separately)",
             "startup_s": multiprocessing_run.startup_time,
             "computation_s": multiprocessing_run.execution_time,
             "total_s": multiprocessing_run.startup_time + multiprocessing_run.execution_time,
             "computation_min_s": multiprocessing_run.execution_time_min,
             "computation_max_s": multiprocessing_run.execution_time_max},
            {"scenario": "dask cold start (new cluster, first run)", "startup_s": dask_cold.startup_time,
             "computation_s": dask_cold.execution_time, "total_s": dask_cold.startup_time + dask_cold.execution_time,
             "computation_min_s": dask_cold.execution_time, "computation_max_s": dask_cold.execution_time},
            {"scenario": f"dask warm cluster (median of {len(dask_warm_times)} runs)", "startup_s": 0.0,
             "computation_s": dask_warm_median, "total_s": dask_warm_median,
             "computation_min_s": min(dask_warm_times), "computation_max_s": max(dask_warm_times)},
        ]
    ).set_index("scenario")


def get_sequential_baseline(prepared, initial_centroids, n_clusters, max_iterations, tolerance, seed, repeats):
    key = (prepared.n_rows, n_clusters, max_iterations, tolerance, seed, repeats)
    if key not in SEQUENTIAL_BASELINES:
        SEQUENTIAL_BASELINES[key] = repeat_and_take_median(
            lambda: run_sequential_kmeans(prepared.features, initial_centroids, max_iterations, tolerance),
            repeats,
        )
    return SEQUENTIAL_BASELINES[key]


def run_configuration(prepared, n_clusters, n_workers, chunk_size, max_iterations, tolerance, seed, repeats,
                      experiment_name=None, configuration_id=None, records=None):
    validate_repeats(repeats)
    initial_centroids = kmeans_core.initialize_centroids(prepared.features, n_clusters, seed)
    runs = {}

    def finish(mode, run):
        runs[mode] = run
        if experiment_name is not None:
            record = build_record(experiment_name, configuration_id, mode, run, runs["sequential"])
            if records is not None:
                records.append(record)
            save_records([record])

    finish(
        "sequential",
        repeat_and_take_median(
            lambda: run_sequential_kmeans(prepared.features, initial_centroids, max_iterations, tolerance),
            repeats,
        ),
    )
    finish(
        "multiprocessing",
        repeat_and_take_median(
            lambda: run_multiprocessing_kmeans(
                prepared.features, initial_centroids, n_workers, chunk_size, max_iterations, tolerance
            ),
            repeats,
        ),
    )
    DASK_REGISTRY.close_all()
    finish(
        "dask",
        repeat_and_take_median(
            lambda: run_dask_kmeans(
                prepared.features, initial_centroids, n_workers, chunk_size, max_iterations, tolerance
            ),
            repeats,
        ),
    )
    return runs


def run_experiment_group(group_name, parameter_overrides, prepared_datasets, defaults, seed, repeats):
    for stale_id in {record["configuration_id"] for record in EXPERIMENT_RECORDS if record["experiment"] == group_name}:
        CONFIGURATION_RUNS.pop(stale_id, None)
    EXPERIMENT_RECORDS[:] = [record for record in EXPERIMENT_RECORDS if record["experiment"] != group_name]
    for overrides in parameter_overrides:
        configuration = {**defaults, **overrides}
        configuration_id = next_configuration_id()
        configuration_records = []
        runs = run_configuration(
            prepared_datasets[configuration["n_rows"]],
            configuration["n_clusters"], configuration["n_workers"], configuration["chunk_size"],
            configuration["max_iterations"], configuration["tolerance"], seed, repeats,
            experiment_name=group_name, configuration_id=configuration_id, records=configuration_records,
        )
        CONFIGURATION_RUNS[configuration_id] = runs
        EXPERIMENT_RECORDS.extend(configuration_records)
        print(
            f"[{group_name}] rows={configuration['n_rows']:,} K={configuration['n_clusters']} "
            f"workers={configuration['n_workers']} chunk={configuration['chunk_size']} "
            f"max_iter={configuration['max_iterations']} tol={configuration['tolerance']} -> "
            + " | ".join(
                f"{mode} {runs[mode].execution_time:.3f}s [{runs[mode].execution_time_min:.3f}-{runs[mode].execution_time_max:.3f}] ({runs[mode].iterations} it)"
                for mode in MODE_ORDER
            )
        )
    results = pd.DataFrame(EXPERIMENT_RECORDS)
    return results[results["experiment"] == group_name]


def validate_recorded_configurations():
    for record in EXPERIMENT_RECORDS:
        if record["validation_passed"] is None:
            runs = CONFIGURATION_RUNS[record["configuration_id"]]
            record.update(validation_fields(runs["sequential"], runs[record["mode"]]))