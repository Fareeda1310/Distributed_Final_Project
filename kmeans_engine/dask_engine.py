import atexit
import os
import sys
import time

import numpy as np

from . import kmeans_core
from .driver import fit_kmeans, package_run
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
            return self.environments[n_workers][1], 0.0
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


def run_dask_kmeans(data, initial_centroids, n_workers, chunk_size, max_iterations, tolerance, registry=DASK_REGISTRY):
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
    transfer_started = time.perf_counter()
    chunk_futures = client.scatter([np.ascontiguousarray(data[start:end]) for start, end in chunk_bounds], hash=False)
    transfer_time = time.perf_counter() - transfer_started

    task_log = TaskLog(n_workers)

    def collect_statistics(centroids, return_labels):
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

    computation_started = time.perf_counter()
    try:
        outcome = fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance)
    finally:
        client.cancel(chunk_futures)
    computation_time = time.perf_counter() - computation_started
    execution_time = transfer_time + computation_time

    return package_run(
        "dask", outcome, data, initial_centroids, execution_time, startup_time,
        n_workers=n_workers, n_chunks=len(chunk_bounds), chunk_size=resolved_chunk_size,
        max_iterations=max_iterations, tolerance=tolerance, transfer_time=transfer_time, task_log=task_log,
    )