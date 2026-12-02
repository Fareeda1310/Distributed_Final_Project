from numbers import Real, Integral

# NumPy is imported lazily inside the functions that need it, so that importing
# this package does not load NumPy (see cluster_manager.__getattr__).


def aggregate_sum(partial_results):
    """
    Aggregate partial results by calculating their sum.
    """

    if partial_results is None:
        raise ValueError("Partial results cannot be None")

    results = list(partial_results)

    if not results:
        raise ValueError("Partial results cannot be empty")

    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in results
    ):
        raise TypeError("Partial results must contain numeric values")

    # Python ints never overflow; NumPy integers would wrap around silently.
    return sum(int(v) if isinstance(v, Integral) else v for v in results)


def aggregate_weighted_mean(partial_sums, partial_counts):
    """
    Calculate the weighted mean from partial sums and counts.

    Args:
        partial_sums: Sum of values from each partition.
        partial_counts: Number of values in each partition.

    Returns:
        The overall weighted mean.
    """

    if partial_sums is None or partial_counts is None:
        raise ValueError("Partial sums and counts cannot be None")

    partial_sums = list(partial_sums)
    partial_counts = list(partial_counts)

    if len(partial_sums) != len(partial_counts):
        raise ValueError("Partial sums and counts must have the same length")

    if not partial_sums:
        raise ValueError("Partial results cannot be empty")

    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in partial_sums
    ):
        raise TypeError("Partial sums must contain numeric values")

    if any(
        isinstance(count, bool)
        or not isinstance(count, Integral)
        or count < 0
        for count in partial_counts
    ):
        raise ValueError("Partial counts must be non-negative integers")

    total_count = sum(partial_counts)

    if total_count == 0:
        raise ValueError("Total count must be greater than zero")

    return sum(partial_sums) / total_count


def aggregate_arrays(partial_arrays):
    """
    Aggregate NumPy arrays element by element.

    All arrays must have the same shape and numeric data types.
    """

    if partial_arrays is None:
        raise ValueError("Partial arrays cannot be None")

    partial_arrays = list(partial_arrays)

    if len(partial_arrays) == 0:
        raise ValueError("Partial arrays cannot be empty")

    import numpy as np

    arrays = [np.asarray(array) for array in partial_arrays]

    first_shape = arrays[0].shape

    if any(array.shape != first_shape for array in arrays):
        raise ValueError("All arrays must have the same shape")

    if any(
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.bool_)
        for array in arrays
    ):
        raise TypeError("All arrays must contain numeric values")

    return np.sum(arrays, axis=0)


def _validate_numeric_list(values, name):
    if values is None:
        raise ValueError(f"{name} cannot be None")

    values = list(values)

    if not values:
        raise ValueError(f"{name} cannot be empty")

    if any(isinstance(v, bool) or not isinstance(v, Real) for v in values):
        raise TypeError(f"{name} must contain numeric values")

    if any(v != v for v in values):
        raise ValueError(f"{name} must not contain NaN")

    return values


def aggregate_min(partial_results):
    """Smallest value among partial results (e.g. worst-case outcome)."""
    return min(_validate_numeric_list(partial_results, "Partial results"))


def aggregate_max(partial_results):
    """Largest value among partial results."""
    return max(_validate_numeric_list(partial_results, "Partial results"))


def aggregate_concat(partial_arrays):
    """
    Concatenate arrays in order (e.g. cluster labels per chunk, or simulated
    portfolio values that are later used for VaR percentiles).
    """

    if partial_arrays is None:
        raise ValueError("Partial arrays cannot be None")

    partial_arrays = list(partial_arrays)

    if not partial_arrays:
        raise ValueError("Partial arrays cannot be empty")

    import numpy as np

    return np.concatenate([np.asarray(a) for a in partial_arrays], axis=0)


def aggregate_counts(partial_counts):
    """
    Merge dictionaries of counts (e.g. degree counts, BFS visit counts)
    by summing values of equal keys.
    """

    if partial_counts is None:
        raise ValueError("Partial counts cannot be None")

    partial_counts = list(partial_counts)

    if not partial_counts:
        raise ValueError("Partial counts cannot be empty")

    total = {}

    for counts in partial_counts:
        if not isinstance(counts, dict):
            raise TypeError("Each partial count must be a dictionary")

        for key, value in counts.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError("Count values must be numeric")

            total[key] = total.get(key, 0) + value

    return total