import math
import numbers
import time

import numpy as np

_WORKER_DATA = None


def initialize_worker_data(data):
    global _WORKER_DATA
    _WORKER_DATA = data


def _require_integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def validate_n_clusters(n_clusters, n_rows=None):
    n_clusters = _require_integer("n_clusters (K)", n_clusters, 1)
    if n_rows is not None and n_clusters > n_rows:
        raise ValueError(f"n_clusters (K)={n_clusters} cannot exceed the number of data points ({n_rows})")
    return n_clusters


def validate_max_iterations(max_iterations):
    return _require_integer("max_iterations", max_iterations, 1)


def validate_tolerance(tolerance):
    if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
        raise ValueError(f"tolerance must be a real number, got {tolerance!r}")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    return float(tolerance)


def validate_kmeans_parameters(n_rows, n_clusters, max_iterations, tolerance):
    if n_rows < 1:
        raise ValueError("The dataset must contain at least one point")
    validate_n_clusters(n_clusters, n_rows)
    validate_max_iterations(max_iterations)
    validate_tolerance(tolerance)


def validate_n_workers(n_workers):
    return _require_integer("n_workers", n_workers, 1)


def validate_chunk_size(chunk_size):
    if chunk_size is None:
        return None
    return _require_integer("chunk_size", chunk_size, 1)


def _require_numeric_array(name, array):
    if array.dtype == np.bool_ or not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
        raise ValueError(f"{name} must contain only numeric (integer or float) values, got dtype {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must not contain NaN or Inf values")


def validate_data(data):
    try:
        array = np.asarray(data)
    except ValueError as error:
        raise ValueError(f"data must be a regular 2-D numeric array: {error}") from None
    if array.ndim != 2:
        raise ValueError(f"data must be a 2-D array (rows x features), got {array.ndim} dimension(s) with shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"data must not be empty, got shape {array.shape}")
    _require_numeric_array("data", array)
    return array


def validate_centroids(centroids, n_features=None):
    array = np.asarray(centroids)
    if array.ndim != 2:
        raise ValueError(f"initial centroids must be a 2-D array (K x features), got shape {array.shape}")
    validate_n_clusters(array.shape[0])
    if array.shape[1] == 0:
        raise ValueError(f"initial centroids must have at least one feature, got shape {array.shape}")
    _require_numeric_array("initial centroids", array)
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(
            f"initial centroids have {array.shape[1]} feature(s) but the data has {n_features}; the dimensions must match"
        )
    return array


def validate_inputs(data, initial_centroids, max_iterations, tolerance):
    data = validate_data(data)
    initial_centroids = validate_centroids(initial_centroids, data.shape[1])
    validate_kmeans_parameters(data.shape[0], initial_centroids.shape[0], max_iterations, tolerance)
    return data, initial_centroids


def initialize_centroids(points, n_clusters, seed):
    points = validate_data(points)
    n_clusters = validate_n_clusters(n_clusters, points.shape[0])
    random_generator = np.random.default_rng(seed)
    selected_indices = random_generator.choice(points.shape[0], size=n_clusters, replace=False)
    return points[selected_indices].copy()


def compute_euclidean_distances(points, centroids):
    squared_distances = np.empty((points.shape[0], centroids.shape[0]), dtype=np.float64)
    for centroid_index in range(centroids.shape[0]):
        difference = points - centroids[centroid_index]
        squared_distances[:, centroid_index] = np.einsum("ij,ij->i", difference, difference)
    return np.sqrt(squared_distances)


def assign_to_nearest_centroid(points, centroids):
    distances = compute_euclidean_distances(points, centroids)
    labels = np.argmin(distances, axis=1)
    nearest_distances = distances[np.arange(points.shape[0]), labels]
    return labels, nearest_distances


def compute_cluster_sums_and_counts(points, labels, n_clusters):
    counts = np.bincount(labels, minlength=n_clusters).astype(np.int64)
    sums = np.empty((n_clusters, points.shape[1]), dtype=np.float64)
    for feature_index in range(points.shape[1]):
        sums[:, feature_index] = np.bincount(labels, weights=points[:, feature_index], minlength=n_clusters)
    return sums, counts


def compute_chunk_statistics(points, centroids, return_labels=False):
    labels, nearest_distances = assign_to_nearest_centroid(points, centroids)
    sums, counts = compute_cluster_sums_and_counts(points, labels, centroids.shape[0])
    inertia = float(np.sum(nearest_distances ** 2))
    chunk_labels = labels.astype(np.int32) if return_labels else None
    return sums, counts, inertia, chunk_labels


def compute_range_statistics(start, end, centroids, return_labels=False):
    return compute_chunk_statistics(_WORKER_DATA[start:end], centroids, return_labels)


def compute_range_statistics_timed(start, end, centroids, return_labels=False):
    """``compute_range_statistics`` plus the time this worker spent on it: ``(statistics, TaskTime)``."""
    from .task_timing import task_seconds
    t = time.perf_counter()
    statistics = compute_range_statistics(start, end, centroids, return_labels)
    return statistics, task_seconds(t)


def compute_chunk_statistics_timed(points, centroids, return_labels=False):
    """``compute_chunk_statistics`` plus the time this worker spent on it: ``(statistics, TaskTime)``."""
    from .task_timing import task_seconds
    t = time.perf_counter()
    statistics = compute_chunk_statistics(points, centroids, return_labels)
    return statistics, task_seconds(t)


def aggregate_chunk_statistics(statistics_list, n_clusters, n_features):
    total_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
    total_counts = np.zeros(n_clusters, dtype=np.int64)
    total_inertia = 0.0
    for chunk_sums, chunk_counts, chunk_inertia, _ in statistics_list:
        total_sums += chunk_sums
        total_counts += chunk_counts
        total_inertia += chunk_inertia
    return total_sums, total_counts, total_inertia


def update_centroids(previous_centroids, total_sums, total_counts):
    updated_centroids = previous_centroids.copy()
    non_empty = total_counts > 0
    updated_centroids[non_empty] = total_sums[non_empty] / total_counts[non_empty, None]
    return updated_centroids, int(np.count_nonzero(~non_empty))


def check_convergence(previous_centroids, updated_centroids, tolerance):
    maximum_shift = float(np.linalg.norm(updated_centroids - previous_centroids, axis=1).max())
    return maximum_shift <= tolerance, maximum_shift


def resolve_chunk_size(n_rows, n_workers, chunk_size):
    if chunk_size is None:
        return int(-(-n_rows // n_workers))
    return int(min(chunk_size, n_rows))


def build_chunk_bounds(n_rows, chunk_size):
    return [(start, min(start + chunk_size, n_rows)) for start in range(0, n_rows, chunk_size)]
