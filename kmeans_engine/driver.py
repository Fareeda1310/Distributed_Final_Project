import logging
from dataclasses import dataclass, field

import numpy as np

from . import kmeans_core
from .preprocessing import array_checksum


log = logging.getLogger(__name__)


def notify(callback):
    """Call an optional ``on_timed_start`` / ``on_timed_end`` hook. A broken monitor must never fail a run."""
    if callback is None:
        return
    try:
        callback()
    except Exception as exc:                           # noqa: BLE001
        log.warning("timed-phase hook failed: %r", exc)


@dataclass
class KMeansRun:
    mode: str
    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    iterations: int
    converged: bool
    # Timing definitions (identical for every mode):
    #   startup_time   - one-off cost of bringing up the workers (Dask LocalCluster, or the multiprocessing Pool
    #                    until every worker process is ready). 0.0 for sequential.
    #   transfer_time  - separately measurable data transfer to workers (Dask client.scatter). 0.0 where it cannot
    #                    be separated; multiprocessing ships data through Pool initargs while workers spawn, so
    #                    that cost is part of startup_time.
    #   execution_time - everything after startup: transfer_time + computation (the K-Means fit loop).
    #   end-to-end     - startup_time + execution_time (reported as total_time by the benchmark).
    execution_time: float
    startup_time: float
    transfer_time: float
    n_workers: int
    n_chunks: int
    chunk_size: int
    empty_cluster_events: int
    n_rows: int
    n_clusters: int
    max_iterations: int
    tolerance: float
    dataset_checksum: str
    initialization_checksum: str
    inertia_history: list
    execution_times: list = field(default_factory=list)
    execution_time_min: float = 0.0
    execution_time_max: float = 0.0
    # Per-task measurements of the parallel modes (empty for sequential): [{"worker": "pid-N", "seconds": s}],
    # the wall time of all parallel steps (compute window) and the engine's estimate of non-compute time in them.
    task_records: list = field(default_factory=list)
    dispatch_wall_seconds: float = None
    non_compute_seconds: float = None
    # Fault recovery (Phase 3 / P3), Dask only. ``execution_time`` still contains the recovery (it is real elapsed
    # time); ``recovery_time`` says how much of it was spent recovering, so it is never hidden.
    #   fault_injected - a worker kill was injected into this run (kill_worker_after)
    #   recovered      - at least one failure happened and the run still finished with the full result
    #   fault_events   - P1 event dicts (``category``: injection / failure / retry / recovery / detection)
    fault_injected: bool = False
    recovered: bool = False
    recovery_time: float = 0.0
    recovery_rounds: int = 0
    fault_events: list = field(default_factory=list)
    fault_counts: dict = field(default_factory=dict)


def fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance):
    if initial_centroids.ndim != 2:
        raise ValueError(f"initial_centroids must be a 2-D array, got shape {initial_centroids.shape}")
    kmeans_core.validate_n_clusters(initial_centroids.shape[0])
    kmeans_core.validate_max_iterations(max_iterations)
    kmeans_core.validate_tolerance(tolerance)
    n_clusters, n_features = initial_centroids.shape
    centroids = initial_centroids.copy()
    inertia_history = []
    empty_cluster_events = 0
    converged = False
    iterations_completed = 0

    for iteration_number in range(1, max_iterations + 1):
        chunk_statistics = collect_statistics(centroids, False)
        total_sums, total_counts, total_inertia = kmeans_core.aggregate_chunk_statistics(
            chunk_statistics, n_clusters, n_features
        )
        updated_centroids, empty_clusters = kmeans_core.update_centroids(centroids, total_sums, total_counts)
        empty_cluster_events += empty_clusters
        inertia_history.append(total_inertia)
        converged, _ = kmeans_core.check_convergence(centroids, updated_centroids, tolerance)
        centroids = updated_centroids
        iterations_completed = iteration_number
        if converged:
            break

    final_statistics = collect_statistics(centroids, True)
    _, _, final_inertia = kmeans_core.aggregate_chunk_statistics(final_statistics, n_clusters, n_features)
    final_labels = np.concatenate([statistics[3] for statistics in final_statistics])

    return {
        "centroids": centroids,
        "labels": final_labels,
        "inertia": final_inertia,
        "iterations": iterations_completed,
        "converged": converged,
        "empty_cluster_events": empty_cluster_events,
        "inertia_history": inertia_history,
    }


def package_run(mode, outcome, data, initial_centroids, execution_time, startup_time,
                n_workers, n_chunks, chunk_size, max_iterations, tolerance, transfer_time=0.0, task_log=None, fault_tracker=None):
    return KMeansRun(
        mode=mode,
        centroids=outcome["centroids"],
        labels=outcome["labels"],
        inertia=outcome["inertia"],
        iterations=outcome["iterations"],
        converged=outcome["converged"],
        execution_time=execution_time,
        startup_time=startup_time,
        transfer_time=transfer_time,
        n_workers=n_workers,
        n_chunks=n_chunks,
        chunk_size=chunk_size,
        empty_cluster_events=outcome["empty_cluster_events"],
        n_rows=data.shape[0],
        n_clusters=initial_centroids.shape[0],
        max_iterations=max_iterations,
        tolerance=tolerance,
        dataset_checksum=array_checksum(data),
        initialization_checksum=array_checksum(initial_centroids),
        inertia_history=outcome["inertia_history"],
        execution_times=[execution_time],
        execution_time_min=execution_time,
        execution_time_max=execution_time,
        task_records=list(task_log.records) if task_log is not None else [],
        dispatch_wall_seconds=task_log.wall_seconds if task_log is not None else None,
        non_compute_seconds=task_log.non_compute_seconds if task_log is not None else None,
        fault_injected=bool(fault_tracker.injected) if fault_tracker is not None else False,
        recovered=bool(fault_tracker.recovered) if fault_tracker is not None else False,
        recovery_time=float(fault_tracker.recovery_seconds) if fault_tracker is not None else 0.0,
        recovery_rounds=int(fault_tracker.recovery_rounds) if fault_tracker is not None else 0,
        fault_events=list(fault_tracker.events) if fault_tracker is not None else [],
        fault_counts=dict(fault_tracker.counts) if fault_tracker is not None else {},
    )