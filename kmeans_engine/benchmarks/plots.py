import matplotlib.pyplot as plt
import numpy as np

from ..synthetic_data import FEATURE_COLUMNS
from .benchmark import MODE_COLORS, MODE_ORDER, PARALLEL_MODES

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


def draw_metric_bars(axis, frame, category_column, metric_column, modes, title, ylabel, log_scale=False, reference_value=None):
    pivot = frame.pivot_table(index=category_column, columns="mode", values=metric_column, aggfunc="mean")
    pivot = pivot[[mode for mode in modes if mode in pivot.columns]]
    pivot.plot(kind="bar", ax=axis, color=[MODE_COLORS[mode] for mode in pivot.columns], rot=0, logy=log_scale)
    if reference_value is not None:
        axis.axhline(reference_value, color="black", linestyle="--", linewidth=1)
    axis.set_title(title)
    axis.set_xlabel(category_column.replace("_", " "))
    axis.set_ylabel(ylabel)


def draw_metric_lines(axis, frame, x_column, metric_column, modes, title, ylabel, log_x=False, log_y=False, reference_value=None):
    for mode in modes:
        mode_frame = frame[frame["mode"] == mode].groupby(x_column, as_index=False)[metric_column].mean()
        if not mode_frame.empty:
            axis.plot(mode_frame[x_column], mode_frame[metric_column], marker="o", label=mode, color=MODE_COLORS[mode])
    if reference_value is not None:
        axis.axhline(reference_value, color="black", linestyle="--", linewidth=1)
    if log_x:
        axis.set_xscale("log")
    if log_y:
        axis.set_yscale("log")
    axis.set_title(title)
    axis.set_xlabel(x_column.replace("_", " "))
    axis.set_ylabel(ylabel)
    axis.legend()


def plot_performance_bars(frame, category_column, heading):
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    draw_metric_bars(axes[0], frame, category_column, "execution_time", MODE_ORDER,
                     "Execution time", "seconds (log scale)", log_scale=True)
    draw_metric_bars(axes[1], frame, category_column, "speedup", PARALLEL_MODES,
                     "Speedup (Sequential time / parallel time)", "speedup", reference_value=1.0)
    draw_metric_bars(axes[2], frame, category_column, "efficiency", PARALLEL_MODES,
                     "Parallel efficiency (speedup / workers)", "efficiency", reference_value=1.0)
    figure.suptitle(heading)
    figure.tight_layout()
    plt.show()


def plot_clusters(run, prepared, seed, sample_size=20_000):
    centroids = prepared.scaler.inverse_transform(run.centroids)
    generator = np.random.default_rng(seed)
    indices = generator.choice(prepared.n_rows, size=min(sample_size, prepared.n_rows), replace=False)
    points = prepared.scaler.inverse_transform(prepared.features[indices])

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].scatter(points[:, 0], points[:, 1], c=run.labels[indices], cmap="tab10", s=4, alpha=0.6)
    axes[0].scatter(centroids[:, 0], centroids[:, 1], c="black", marker="X", s=120, label="centroids")
    axes[0].set_xlabel(FEATURE_COLUMNS[0])
    axes[0].set_ylabel(FEATURE_COLUMNS[1])
    axes[0].set_title(f"{run.mode.capitalize()} clusters (sample of {len(indices):,} points)")
    axes[0].legend()

    sizes = np.bincount(run.labels, minlength=run.n_clusters)
    axes[1].bar(range(run.n_clusters), sizes, color="tab:blue")
    axes[1].set_xlabel("cluster")
    axes[1].set_ylabel("rows")
    axes[1].set_title("Cluster distribution")

    axes[2].plot(range(1, len(run.inertia_history) + 1), run.inertia_history, marker="o", markersize=3)
    axes[2].set_xlabel("iteration")
    axes[2].set_ylabel("inertia before centroid update")
    axes[2].set_title("Inertia per iteration")
    figure.tight_layout()
    plt.show()


def plot_cold_warm(table, title):
    figure, axis = plt.subplots(figsize=(9, 4.5))
    positions = np.arange(len(table))
    axis.bar(positions, table["startup_s"], color="lightgray", edgecolor="black", label="cluster start-up")
    axis.bar(positions, table["computation_s"], bottom=table["startup_s"], color="tab:blue", label="computation")
    axis.set_xticks(positions)
    axis.set_xticklabels(["sequential", "multiprocessing", "dask cold", "dask warm"])
    axis.set_ylabel("seconds")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    plt.show()


def plot_dataset_size(frame, heading):
    plot_performance_bars(frame, "n_rows", heading)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    draw_metric_lines(axes[0], frame, "n_rows", "execution_time", MODE_ORDER,
                      "Execution time versus dataset size", "seconds", log_x=True, log_y=True)
    draw_metric_lines(axes[1], frame, "n_rows", "speedup", PARALLEL_MODES,
                      "Speedup versus dataset size", "speedup", log_x=True, reference_value=1.0)
    figure.tight_layout()
    plt.show()


def plot_workers(frame):
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    draw_metric_lines(axes[0], frame, "n_workers", "execution_time", PARALLEL_MODES,
                      "Execution time versus workers", "seconds")
    axes[0].axhline(frame[frame["mode"] == "sequential"]["execution_time"].iloc[0],
                    color=MODE_COLORS["sequential"], linestyle="--", label="sequential")
    axes[0].legend()
    draw_metric_lines(axes[1], frame, "n_workers", "speedup", PARALLEL_MODES,
                      "Speedup versus workers", "speedup", reference_value=1.0)
    draw_metric_lines(axes[2], frame, "n_workers", "efficiency", PARALLEL_MODES,
                      "Efficiency versus workers", "efficiency", reference_value=1.0)
    figure.tight_layout()
    plt.show()


def plot_chunk_size(frame):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    draw_metric_lines(axes[0], frame, "chunk_size_used", "execution_time", PARALLEL_MODES,
                      "Execution time versus chunk size", "seconds", log_x=True)
    draw_metric_lines(axes[1], frame, "chunk_size_used", "speedup", PARALLEL_MODES,
                      "Speedup versus chunk size", "speedup", log_x=True, reference_value=1.0)
    figure.tight_layout()
    plt.show()


def plot_summary(all_results):
    figure, axes = plt.subplots(2, 3, figsize=(18, 9))
    size_frame = all_results[all_results["experiment"] == "dataset_size"]
    worker_frame = all_results[all_results["experiment"] == "workers"]
    chunk_frame = all_results[all_results["experiment"] == "chunk_size"]

    draw_metric_lines(axes[0, 0], size_frame, "n_rows", "execution_time", MODE_ORDER,
                      "Execution time versus dataset size", "seconds", log_x=True, log_y=True)
    draw_metric_lines(axes[0, 1], size_frame, "n_rows", "speedup", PARALLEL_MODES,
                      "Speedup versus dataset size", "speedup", log_x=True, reference_value=1.0)
    draw_metric_lines(axes[0, 2], size_frame, "n_rows", "efficiency", PARALLEL_MODES,
                      "Efficiency versus dataset size", "efficiency", log_x=True, reference_value=1.0)
    draw_metric_lines(axes[1, 0], worker_frame, "n_workers", "speedup", PARALLEL_MODES,
                      "Speedup versus workers", "speedup", reference_value=1.0)
    draw_metric_lines(axes[1, 1], worker_frame, "n_workers", "efficiency", PARALLEL_MODES,
                      "Efficiency versus workers", "efficiency", reference_value=1.0)
    draw_metric_lines(axes[1, 2], chunk_frame, "chunk_size_used", "execution_time", PARALLEL_MODES,
                      "Execution time versus chunk size", "seconds", log_x=True)
    figure.tight_layout()
    plt.show()


def plot_execution_time_comparison(size_report):
    figure, axis = plt.subplots(figsize=(9, 4.8))
    bar_columns = [
        ("sequential_median_s", "sequential", MODE_COLORS["sequential"]),
        ("multiprocessing_median_s", "multiprocessing", MODE_COLORS["multiprocessing"]),
        ("dask_compute_median_s", "dask (computation)", MODE_COLORS["dask"]),
        ("dask_total_s", "dask (start-up + computation)", "darkgreen"),
    ]
    positions = np.arange(len(size_report))
    for offset, (column, label, color) in enumerate(bar_columns):
        axis.bar(positions + (offset - 1.5) * 0.2, size_report[column], width=0.2, label=label, color=color)
    axis.set_xticks(positions)
    axis.set_xticklabels([f"{size:,}" for size in size_report["dataset_size"]])
    axis.set_yscale("log")
    axis.set_xlabel("dataset size (rows)")
    axis.set_ylabel("median time (seconds, log scale)")
    axis.set_title("Execution time comparison")
    axis.legend()
    figure.tight_layout()
    plt.show()
