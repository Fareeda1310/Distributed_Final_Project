import atexit
import os
import sys
import time

import numpy as np

from . import kmeans_core
from .driver import fit_kmeans, notify, package_run
from .recovery import ChunkRecovery, FaultTracker, RetryPolicy, WorkerKiller
from .task_timing import TaskLog

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_infrastructure():
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    import distributed_infrastructure

    return distributed_infrastructure


class DaskClusterRegistry:
    def __init__(self):
        self.environments = {}
        self.startup_log = {}

    @property
    def startup_times(self):
        return {n_workers: float(np.median(times)) for n_workers, times in self.startup_log.items()}

    def acquire(self, n_workers):
        if n_workers in self.environments:
            client = self.environments[n_workers][1]
            if self._is_healthy(client, n_workers):
                return client, 0.0
            # A worker was killed (fault injection / crash) and did not come back: rebuild the cluster so the
            # next experiment never runs on fewer workers than it reports.
            self.close_all()
        else:
            self.close_all()
        infrastructure = load_infrastructure()
        started = time.perf_counter()
        cluster, client = infrastructure.create_cluster(n_workers=n_workers)
        try:
            client.wait_for_workers(n_workers)
        except BaseException:
            infrastructure.close_cluster(cluster, client)
            raise
        startup_time = time.perf_counter() - started
        self.environments[n_workers] = (cluster, client)
        self.startup_log.setdefault(n_workers, []).append(startup_time)
        return client, startup_time

    @staticmethod
    def _is_healthy(client, n_workers, wait_seconds=30):
        """True if the client is usable and has ``n_workers`` workers (waits for the Nanny to restart one)."""
        try:
            if len(client.scheduler_info()["workers"]) >= n_workers:
                return True
            client.wait_for_workers(n_workers, timeout=wait_seconds)
            return len(client.scheduler_info()["workers"]) >= n_workers
        except Exception:
            return False

    def close_all(self):
        if not self.environments:
            return
        infrastructure = load_infrastructure()
        for cluster, client in list(self.environments.values()):
            try:
                infrastructure.close_cluster(cluster, client)
            except Exception:
                pass
        self.environments.clear()


DASK_REGISTRY = DaskClusterRegistry()
atexit.register(DASK_REGISTRY.close_all)


def run_dask_kmeans(data, initial_centroids, n_workers, chunk_size, max_iterations, tolerance, registry=DASK_REGISTRY,
                    retry_policy=None, kill_worker_after=None, recover=True,
                    on_timed_start=None, on_timed_end=None):
    """Dask K-Means. Survives the loss of a worker during the fit (Phase 3 / P3).

    retry_policy       P1 ``RetryPolicy`` bounding / delaying the recovery rounds of ONE step (default: 3 retries,
                       immediate). Permanent errors (e.g. a ValueError in the task) are never retried.
    kill_worker_after  fault injection: kill one worker this many seconds after the fit starts.
    recover            False restores the old behaviour (the first worker failure fails the run).
    """
    data, initial_centroids = kmeans_core.validate_inputs(data, initial_centroids, max_iterations, tolerance)
    n_workers = kmeans_core.validate_n_workers(n_workers)
    chunk_size = kmeans_core.validate_chunk_size(chunk_size)
    infrastructure = load_infrastructure()
    client, startup_time = registry.acquire(n_workers)
    n_rows = data.shape[0]
    resolved_chunk_size = kmeans_core.resolve_chunk_size(n_rows, n_workers, chunk_size)
    chunk_bounds = infrastructure.chunk_ranges(n_rows, resolved_chunk_size)

    # Data transfer (client.scatter) is timed separately from computation so the two can be
    # reported individually, in addition to their sum (kept as `execution_time` for backward
    # compatibility with anything that already reads it as "everything after cluster start-up").
    notify(on_timed_start)                  # timed phase = scatter + fit (cluster start-up is already behind us)
    transfer_started = time.perf_counter()
    chunk_futures = client.scatter([np.ascontiguousarray(data[start:end]) for start, end in chunk_bounds], hash=False)
    transfer_time = time.perf_counter() - transfer_started

    task_log = TaskLog(n_workers)
    tracker = FaultTracker()
    recovery = ChunkRecovery(client, infrastructure, data, chunk_bounds, chunk_futures, n_workers,
                             retry_policy or RetryPolicy(max_retries=3), tracker) if recover else None

    def collect_statistics(centroids, return_labels):
        if recovery is not None:
            before = tracker.recovery_seconds
            statistics = task_log.run(lambda: recovery.collect(centroids, return_labels))
            task_log.discount(tracker.recovery_seconds - before)
            return statistics

        def step():
            task_futures = [
                infrastructure.submit_task(
                    client, kmeans_core.compute_chunk_statistics_timed, chunk_future, centroids, return_labels,
                    pure=False
                )
                for chunk_future in chunk_futures
            ]
            return infrastructure.gather_results(client, task_futures)
        return task_log.run(step)

    killer = None
    computation_started = time.perf_counter()
    tracker.t0 = computation_started
    if kill_worker_after is not None:
        killer = WorkerKiller(client, tracker, kill_worker_after, chunk_futures)
        killer.start()
    try:
        outcome = fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance)
    finally:
        if killer is not None:
            killer.stop()
        if recovery is not None and tracker.injected:
            try:        # a killed worker that held no needed data is still a detected worker loss
                recovery.detect_worker_changes()
            except Exception:       # noqa: BLE001
                pass
        tracker.finish()
        client.cancel(chunk_futures)
    computation_time = time.perf_counter() - computation_started
    execution_time = transfer_time + computation_time
    notify(on_timed_end)

    return package_run(
        "dask", outcome, data, initial_centroids, execution_time, startup_time,
        n_workers=n_workers, n_chunks=len(chunk_bounds), chunk_size=resolved_chunk_size,
        max_iterations=max_iterations, tolerance=tolerance, transfer_time=transfer_time, task_log=task_log,
        fault_tracker=tracker,
    )