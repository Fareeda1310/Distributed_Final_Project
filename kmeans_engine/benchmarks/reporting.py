import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ..synthetic_data import FEATURE_COLUMNS
from .benchmark import MODE_ORDER, PARALLEL_MODES, safe_ratio

TABLE_COLUMNS = [
    "experiment", "mode", "n_rows", "n_clusters", "n_workers", "n_chunks", "chunk_size_used",
    "max_iterations", "tolerance", "iterations", "converged", "execution_time", "execution_time_min",
    "execution_time_max", "startup_time", "cluster_startup_time", "data_transfer_time", "computation_time",
    "total_time", "inertia", "speedup", "efficiency", "speedup_total", "efficiency_total",
]


def format_table(frame, columns=TABLE_COLUMNS):
    formatted = frame[[column for column in columns if column in frame.columns]].copy()
    for column, digits in [("execution_time", 4), ("execution_time_min", 4), ("execution_time_max", 4), ("startup_time", 3),
                           ("cluster_startup_time", 3), ("data_transfer_time", 4), ("computation_time", 4),
                           ("total_time", 4), ("inertia", 2), ("speedup", 3), ("efficiency", 3),
                           ("speedup_total", 3), ("efficiency_total", 3)]:
        if column in formatted.columns:
            formatted[column] = formatted[column].round(digits)
    return formatted.reset_index(drop=True)


def summarize_runs(runs):
    return pd.DataFrame(
        [
            {
                "mode": run.mode,
                "workers": run.n_workers,
                "chunks": run.n_chunks,
                "iterations": run.iterations,
                "converged": run.converged,
                "execution_time_s": round(run.execution_time, 4),
                "startup_time_s": round(run.startup_time, 4),
                "transfer_time_s": round(run.transfer_time, 4),
                "total_time_s": round(run.startup_time + run.execution_time, 4),
                "inertia": round(run.inertia, 4),
                "empty_cluster_events": run.empty_cluster_events,
            }
            for run in runs
        ]
    )


def describe_clusters(run, prepared):
    centroids = prepared.scaler.inverse_transform(run.centroids)
    centroid_table = pd.DataFrame(centroids, columns=FEATURE_COLUMNS).round(2).rename_axis("cluster")
    centroid_table["cluster_size"] = np.bincount(run.labels, minlength=run.n_clusters)
    contingency_table = pd.crosstab(
        pd.Series(run.labels, name="cluster"),
        pd.Series(prepared.reference_labels, name="reference_segment"),
    )
    rand_index = adjusted_rand_score(prepared.reference_labels, run.labels)
    return centroid_table, contingency_table, rand_index


def build_summary_table(all_results):
    mode_rank = all_results["mode"].map({mode: rank for rank, mode in enumerate(MODE_ORDER)})
    ordered = all_results.assign(mode_rank=mode_rank).sort_values(["configuration_id", "mode_rank"])
    return format_table(ordered, TABLE_COLUMNS + ["validation_passed"])


def build_validation_summary(all_results):
    return (
        all_results[all_results["mode"].isin(PARALLEL_MODES)]
        .groupby(["experiment", "mode"])
        .agg(
            runs=("validation_passed", "size"),
            runs_passed=("validation_passed", "sum"),
            max_centroid_abs_diff=("centroid_max_abs_diff", "max"),
            min_label_agreement=("label_agreement", "min"),
        )
    )


def build_correctness_summary(all_results):
    return (
        all_results[all_results["mode"].isin(PARALLEL_MODES)]
        .groupby("mode")
        .agg(
            runs=("validation_passed", "size"),
            runs_passed=("validation_passed", "sum"),
            max_centroid_abs_diff=("centroid_max_abs_diff", "max"),
            min_label_agreement=("label_agreement", "min"),
            max_inertia_relative_diff=("inertia_relative_difference", "max"),
        )
    )


def build_mode_comparison(all_results):
    mode_comparison = (
        all_results.groupby("mode")
        .agg(
            runs=("execution_time", "size"),
            mean_time_s=("execution_time", "mean"),
            median_time_s=("execution_time", "median"),
            median_speedup=("speedup", "median"),
            best_speedup=("speedup", "max"),
            median_efficiency=("efficiency", "median"),
            median_total_time_s=("total_time", "median"),
            median_speedup_total=("speedup_total", "median"),
            mean_iterations=("iterations", "mean"),
        )
        .reindex(MODE_ORDER)
        .round(4)
    )
    fastest = all_results.loc[all_results.groupby("configuration_id")["execution_time"].idxmin()]
    mode_comparison["configurations_won"] = fastest["mode"].value_counts().reindex(MODE_ORDER).fillna(0).astype(int)
    return mode_comparison


def print_timing_notes(repeats):
    print(f"All times are medians of {repeats} repeated runs; validation was done after timing.")
    print("Definitions (all modes): execution_time = data_transfer_time + computation_time (fit loop); it excludes worker start-up.")
    print("total_time = cluster_startup_time + data_transfer_time + computation_time. Speedup = sequential execution_time / mode execution_time; speedup_total uses total_time.")
    print("Multiprocessing: pool start-up (process spawn, data delivery via Pool initargs, waiting for all workers) is cluster_startup_time; data_transfer_time is 0 because it cannot be separated from that start-up.")
    print("Dask: cluster_startup_time = LocalCluster start-up measured for the run (0 when an existing cluster is reused), data_transfer_time = client.scatter. Sequential has neither. Efficiency = speedup / workers.")


def generate_findings(results, cpu_count):
    findings = []

    fastest = results.loc[results.groupby("configuration_id")["execution_time"].idxmin()]
    wins = fastest["mode"].value_counts()
    findings.append(
        "Fastest implementation per configuration: "
        + ", ".join(f"{mode} in {count} of {len(fastest)}" for mode, count in wins.items())
        + "."
    )

    for mode in PARALLEL_MODES:
        mode_rows = results[results["mode"] == mode]
        best = mode_rows.loc[mode_rows["speedup"].idxmax()]
        worst = mode_rows.loc[mode_rows["speedup"].idxmin()]
        findings.append(
            f"{mode}: speedup above 1.0 in {int((mode_rows['speedup'] > 1).sum())} of {len(mode_rows)} runs; "
            f"best {best['speedup']:.2f}x ({int(best['n_rows']):,} rows, {int(best['n_workers'])} workers, "
            f"{int(best['n_chunks'])} chunks), lowest {worst['speedup']:.2f}x "
            f"({int(worst['n_rows']):,} rows, {int(worst['n_workers'])} workers)."
        )

    size_rows = results[results["experiment"] == "dataset_size"]
    if not size_rows.empty:
        for n_rows, block in size_rows.groupby("n_rows"):
            times = ", ".join(f"{row.mode} {row.execution_time:.2f}s" for row in block.itertuples())
            fastest_mode = block.loc[block["execution_time"].idxmin(), "mode"]
            findings.append(f"Dataset size {n_rows:,}: {times}; fastest was {fastest_mode}.")
        sequential_sizes = size_rows[size_rows["mode"] == "sequential"].sort_values("n_rows")
        if len(sequential_sizes) > 1:
            first, last = sequential_sizes.iloc[0], sequential_sizes.iloc[-1]
            findings.append(
                f"Sequential time grew {last['execution_time'] / first['execution_time']:.1f}x while the number of rows grew "
                f"{last['n_rows'] / first['n_rows']:.0f}x (iterations: {int(first['iterations'])} to {int(last['iterations'])})."
            )
        smallest = size_rows[size_rows["n_rows"] == size_rows["n_rows"].min()]
        sequential_time = smallest[smallest["mode"] == "sequential"]["execution_time"].iloc[0]
        for mode in PARALLEL_MODES:
            parallel_time = smallest[smallest["mode"] == mode]["execution_time"].iloc[0]
            findings.append(
                f"Overhead at {int(smallest['n_rows'].iloc[0]):,} rows: {mode} took {parallel_time / sequential_time:.2f}x "
                f"the sequential time."
            )

    worker_rows = results[results["experiment"] == "workers"]
    if not worker_rows.empty:
        for mode in PARALLEL_MODES:
            mode_rows = worker_rows[worker_rows["mode"] == mode].sort_values("n_workers")
            description = "; ".join(
                f"workers={int(row.n_workers)}: {row.execution_time:.2f}s, speedup {row.speedup:.2f}x, efficiency {row.efficiency:.2f}"
                for row in mode_rows.itertuples()
            )
            best = mode_rows.loc[mode_rows["execution_time"].idxmin()]
            findings.append(f"Workers, {mode}: {description}. Lowest time with workers={int(best['n_workers'])}.")
        findings.append(f"The machine reports {cpu_count} CPU core(s); worker counts above that oversubscribe the cores.")

    chunk_rows = results[results["experiment"] == "chunk_size"]
    if not chunk_rows.empty:
        for mode in PARALLEL_MODES:
            mode_rows = chunk_rows[chunk_rows["mode"] == mode]
            best = mode_rows.loc[mode_rows["execution_time"].idxmin()]
            worst = mode_rows.loc[mode_rows["execution_time"].idxmax()]
            findings.append(
                f"Chunk size, {mode}: fastest at {int(best['chunk_size_used']):,} rows per chunk ({best['execution_time']:.2f}s), "
                f"slowest at {int(worst['chunk_size_used']):,} ({worst['execution_time']:.2f}s)."
            )

    for group_name, column in [("cluster_count", "n_clusters"), ("max_iterations", "max_iterations"), ("tolerance", "tolerance")]:
        group_rows = results[(results["experiment"] == group_name) & (results["mode"] == "sequential")].sort_values(column)
        if not group_rows.empty:
            description = "; ".join(
                f"{column}={getattr(row, column)}: {int(row.iterations)} iterations, {row.execution_time:.2f}s, converged={row.converged}"
                for row in group_rows.itertuples()
            )
            findings.append(f"Sequential baseline versus {column}: {description}.")

    dask_rows = results[results["mode"] == "dask"]
    sequential_reference = dask_rows["execution_time"] * dask_rows["speedup"]
    findings.append(
        f"Dask computation time was below the sequential time in {int((dask_rows['execution_time'] < sequential_reference).sum())} of {len(dask_rows)} runs; "
        f"including cluster start-up, dask total time was below the sequential time in {int((dask_rows['total_time'] < sequential_reference).sum())} of {len(dask_rows)} runs."
    )

    mp_rows = results[results["mode"] == "multiprocessing"]
    findings.append(
        f"Multiprocessing end-to-end (pool start-up + computation) was below the sequential time in "
        f"{int((mp_rows['speedup_total'] > 1).sum())} of {len(mp_rows)} runs; computation alone in "
        f"{int((mp_rows['speedup'] > 1).sum())} of {len(mp_rows)} runs."
    )

    started_dask_rows = dask_rows[dask_rows["cluster_startup_time"] > 0]
    if not started_dask_rows.empty:
        description = ", ".join(
            f"workers={int(workers)}: {block['cluster_startup_time'].min():.1f}-{block['cluster_startup_time'].max():.1f}s ({len(block)} runs)"
            for workers, block in started_dask_rows.groupby("n_workers")
        )
        findings.append(f"Dask LocalCluster start-up measured for the runs that started a cluster (excluded from Dask computation time): {description}.")

    passed = int(results["validation_passed"].sum())
    findings.append(
        f"Correctness: {passed} of {len(results)} runs matched the sequential baseline within tolerance "
        f"(maximum centroid difference {results['centroid_max_abs_diff'].max():.2e}, minimum label agreement "
        f"{results['label_agreement'].min():.6f})."
    )
    return findings


def build_final_report(results):
    rows = []
    for configuration_id, block in results.groupby("configuration_id"):
        by_mode = block.set_index("mode")
        sequential = by_mode.loc["sequential"]
        multiprocessing_row = by_mode.loc["multiprocessing"]
        dask_row = by_mode.loc["dask"]
        compute_times = {
            "sequential": sequential["execution_time"],
            "multiprocessing": multiprocessing_row["execution_time"],
            "dask": dask_row["execution_time"],
        }
        total_times = {
            "sequential": sequential["total_time"],
            "multiprocessing": multiprocessing_row["total_time"],
            "dask": dask_row["total_time"],
        }
        rows.append(
            {
                "experiment": sequential["experiment"],
                "dataset_size": int(sequential["n_rows"]),
                "K": int(sequential["n_clusters"]),
                "workers": int(multiprocessing_row["n_workers"]),
                "chunks": int(multiprocessing_row["n_chunks"]),
                "sequential_median_s": sequential["execution_time"],
                "multiprocessing_median_s": multiprocessing_row["execution_time"],
                "dask_compute_median_s": dask_row["execution_time"],
                "dask_startup_s": dask_row["cluster_startup_time"],
                "dask_total_s": dask_row["total_time"],
                "dask_transfer_s": dask_row["data_transfer_time"],
                "multiprocessing_startup_s": multiprocessing_row["cluster_startup_time"],
                "multiprocessing_total_s": multiprocessing_row["total_time"],
                "speedup_multiprocessing_total": multiprocessing_row["speedup_total"],
                "multiprocessing_total_vs_sequential": safe_ratio(multiprocessing_row["total_time"], sequential["total_time"]),
                "speedup_multiprocessing": multiprocessing_row["speedup"],
                "speedup_dask_compute": dask_row["speedup"],
                "speedup_dask_total": safe_ratio(sequential["execution_time"], dask_row["total_time"]),
                "efficiency_multiprocessing": multiprocessing_row["efficiency"],
                "efficiency_dask_compute": dask_row["efficiency"],
                "multiprocessing_vs_sequential": safe_ratio(multiprocessing_row["execution_time"], sequential["execution_time"]),
                "dask_compute_vs_sequential": safe_ratio(dask_row["execution_time"], sequential["execution_time"]),
                "dask_total_vs_sequential": safe_ratio(dask_row["total_time"], sequential["execution_time"]),
                "fastest_mode": min(compute_times, key=compute_times.get),
                "fastest_mode_with_dask_startup": min(total_times, key=total_times.get),
                "fastest_mode_total": min(total_times, key=total_times.get),
                "timing_repeats": int(sequential["timing_repeats"]),
            }
        )
    return pd.DataFrame(rows)


def build_timing_range_table(results):
    rows = []
    for configuration_id, block in results.groupby("configuration_id"):
        row = {"configuration_id": configuration_id, "dataset_size": int(block["n_rows"].iloc[0]), "K": int(block["n_clusters"].iloc[0])}
        for record in block.itertuples():
            row[f"{record.mode}_min_median_max_s"] = f"{record.execution_time_min:.3f} / {record.execution_time:.3f} / {record.execution_time_max:.3f}"
        rows.append(row)
    return pd.DataFrame(rows)