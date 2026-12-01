import time

from . import kmeans_core
from .driver import fit_kmeans, package_run


def run_sequential_kmeans(data, initial_centroids, max_iterations, tolerance):
    data, initial_centroids = kmeans_core.validate_inputs(data, initial_centroids, max_iterations, tolerance)

    def collect_statistics(centroids, return_labels):
        return [kmeans_core.compute_chunk_statistics(data, centroids, return_labels)]

    started = time.perf_counter()
    outcome = fit_kmeans(initial_centroids, collect_statistics, max_iterations, tolerance)
    execution_time = time.perf_counter() - started

    return package_run(
        "sequential", outcome, data, initial_centroids, execution_time, 0.0,
        n_workers=1, n_chunks=1, chunk_size=data.shape[0],
        max_iterations=max_iterations, tolerance=tolerance,
    )
