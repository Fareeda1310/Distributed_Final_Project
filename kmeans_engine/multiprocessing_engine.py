import multiprocessing
import time

from . import kmeans_core
from .driver import fit_kmeans, notify, package_run
from .task_timing import TaskLog

READY_TIMEOUT_SECONDS = 120
_READY_BARRIER = None


def _initialize_pool_worker(data, ready_barrier):
    global _READY_BARRIER
    kmeans_core.initialize_worker_data(data)
    _READY_BARRIER = ready_barrier


def _wait_until_ready(_):
    # Every worker blocks here until all n_workers workers have started and received the data, so each worker
    # takes exactly one of these tasks and pool start-up is finished once the warm-up map returns.
    _READY_BARRIER.wait(READY_TIMEOUT_SECONDS)
    return True


def run_multiprocessing_kmeans(data, initial_centroids, n_workers, chunk_size, max_iterations, tolerance,
                               on_timed_start=None, on_timed_end=None):
    data, initial_centroids = kmeans_core.validate_inputs(data, initial_centroids, max_iterations, tolerance)
    n_workers = kmeans_core.validate_n_workers(n_workers)
    chunk_size = kmeans_core.validate_chunk_size(chunk_size)
    n_rows = data.shape[0]
    resolved_chunk_size = kmeans_core.resolve_chunk_size(n_rows, n_workers, chunk_size)
    chunk_bounds = kmeans_core.build_chunk_bounds(n_rows, resolved_chunk_size)
    spawn_context = multiprocessing.get_context("spawn")

    # Start-up = spawning the worker processes, delivering the data (Pool initargs) and waiting until every worker
    # is ready. It is reported as startup_time and is not part of execution_time (computation).
    startup_started = time.perf_counter()
    ready_barrier = spawn_context.Barrier(n_workers)
    pool = spawn_context.Pool(
        processes=n_workers,
        initializer=_initialize_pool_worker,
        initargs=(data, ready_barrier),
    )

    task_log = TaskLog(n_workers)

    def collect_statistics(centroids, return_labels):
        tasks = [(start, end, centroids, return_labels) for start, end in chunk_bounds]
        return task_log.run(lambda: pool.starmap(kmeans_core.compute_range_statistics_timed, tasks, chunksize=1))

    try:
        pool.map(_wait_until_ready, range(n_workers), chunksize=1)
        startup_time = time.perf_counter() - startup_started
        notify(on_timed_start)                      # the resource monitor's window starts with the timed phase
        computation_started = time.perf_counter()
        outcome = fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance)
        execution_time = time.perf_counter() - computation_started
        notify(on_timed_end)
        pool.close()
    except BaseException:
        pool.terminate()
        raise
    finally:
        pool.join()

    return package_run(
        "multiprocessing", outcome, data, initial_centroids, execution_time, startup_time,
        n_workers=n_workers, n_chunks=len(chunk_bounds), chunk_size=resolved_chunk_size,
        max_iterations=max_iterations, tolerance=tolerance, task_log=task_log,
    )
