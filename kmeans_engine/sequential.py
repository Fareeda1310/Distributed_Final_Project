import time

from . import kmeans_core
from .driver import fit_kmeans, notify, package_run
from .threads import single_thread


def run_sequential_kmeans(data, initial_centroids, max_iterations, tolerance, chunk_size=None,
                          on_timed_start=None, on_timed_end=None):
    """Single-process K-Means.

    chunk_size       None = the whole data set in one step (the original behaviour). A number = the same chunk
                     partition the parallel engines use, processed one chunk after the other in this process, so a
                     comparison against a parallel run with that chunk size is like for like.
    on_timed_start / on_timed_end   optional hooks called right before / after the timed phase (the resource
                     monitor uses them to measure exactly that phase).

    The fit runs with BLAS / OpenMP threads limited to 1 (see ``threads.py``): the baseline uses one core.
    """
    data, initial_centroids = kmeans_core.validate_inputs(data, initial_centroids, max_iterations, tolerance)
    chunk_size = kmeans_core.validate_chunk_size(chunk_size)
    n_rows = data.shape[0]
    resolved_chunk_size = n_rows if chunk_size is None else int(min(chunk_size, n_rows))
    chunk_bounds = kmeans_core.build_chunk_bounds(n_rows, resolved_chunk_size)

    def collect_statistics(centroids, return_labels):
        return [kmeans_core.compute_chunk_statistics(data[start:end], centroids, return_labels)
                for start, end in chunk_bounds]

    with single_thread():
        notify(on_timed_start)
        started = time.perf_counter()
        outcome = fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance)
        execution_time = time.perf_counter() - started
        notify(on_timed_end)

    return package_run(
        "sequential", outcome, data, initial_centroids, execution_time, 0.0,
        n_workers=1, n_chunks=len(chunk_bounds), chunk_size=resolved_chunk_size,
        max_iterations=max_iterations, tolerance=tolerance,
    )
