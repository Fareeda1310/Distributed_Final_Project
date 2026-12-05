"""Pure performance formulas. Plain Python only (no numpy), easy to test."""

import math


def speedup(sequential_time, parallel_time):
    """Speedup S = T_sequential / T_parallel."""
    if sequential_time <= 0 or parallel_time <= 0:
        raise ValueError("Times must be positive")
    return sequential_time / parallel_time


def efficiency(sequential_time, parallel_time, n_workers):
    """Parallel efficiency E = S / p  (1.0 = perfect, ideal)."""
    if isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers <= 0:
        raise ValueError("Number of workers must be a positive integer")
    return speedup(sequential_time, parallel_time) / n_workers


def karp_flatt(measured_speedup, n_workers):
    """Experimentally determined serial fraction e = (1/S - 1/p) / (1 - 1/p).

    A large or growing e means overhead (communication, start-up, imbalance)
    is limiting the speedup, not only the inherently serial part of the code.
    """
    if n_workers <= 1:
        return 0.0
    if measured_speedup <= 0:
        raise ValueError("Speedup must be positive")
    return (1.0 / measured_speedup - 1.0 / n_workers) / (1.0 - 1.0 / n_workers)


def amdahl_max_speedup(serial_fraction, n_workers):
    """Amdahl's law: best possible speedup for a given serial fraction."""
    if not 0.0 <= serial_fraction <= 1.0:
        raise ValueError("serial_fraction must be between 0 and 1")
    return 1.0 / (serial_fraction + (1.0 - serial_fraction) / n_workers)


def load_imbalance(busy_times):
    """max(busy) / mean(busy).  1.0 = perfectly balanced, 2.0 = slowest worker
    works twice as long as the average one (others sit idle)."""
    values = [float(v) for v in _values(busy_times)]
    if not values:
        return 1.0
    mean = sum(values) / len(values)
    return max(values) / mean if mean > 0 else 1.0


def coefficient_of_variation(busy_times):
    """std / mean of the per-worker busy time (0 = balanced)."""
    values = [float(v) for v in _values(busy_times)]
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean <= 0:
        return 0.0
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(var) / mean


def worker_utilization(busy_times, wall_time):
    """busy_time / wall_time for every worker (dict or list in, same shape out)."""
    if wall_time <= 0:
        raise ValueError("wall_time must be positive")
    if isinstance(busy_times, dict):
        return {w: min(1.0, b / wall_time) for w, b in busy_times.items()}
    return [min(1.0, b / wall_time) for b in busy_times]


def communication_overhead(wall_time, task_times, n_workers):
    """Estimated time NOT spent computing: wall - (sum of task times / workers).

    Contains dispatch, serialization, result transfer, idle waiting and
    imbalance. Same definition as the Monte Carlo engine, so numbers are
    comparable between engines. Returns (seconds, fraction_of_wall_time).
    """
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    if wall_time <= 0:
        return 0.0, 0.0
    overhead = max(0.0, wall_time - sum(task_times) / n_workers)
    return overhead, overhead / wall_time


def task_statistics(task_times):
    """count / total / mean / min / max / std of individual task durations."""
    values = [float(v) for v in task_times]
    if not values:
        return {"count": 0, "total": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {"count": len(values), "total": sum(values), "mean": mean,
            "min": min(values), "max": max(values), "std": math.sqrt(var)}


def _values(busy_times):
    return busy_times.values() if isinstance(busy_times, dict) else busy_times


# ---------------------------------------------------------------- safe variants (never raise)
def is_valid_time(value):
    """True for a real, finite, strictly positive duration in seconds."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def safe_speedup(sequential_time, parallel_time):
    """Like ``speedup`` but returns NaN for invalid times instead of raising."""
    if not (is_valid_time(sequential_time) and is_valid_time(parallel_time)):
        return float("nan")
    return sequential_time / parallel_time


def safe_efficiency(sequential_time, parallel_time, n_workers):
    """Like ``efficiency`` but returns NaN for invalid input instead of raising."""
    s = safe_speedup(sequential_time, parallel_time)
    if math.isnan(s) or isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers <= 0:
        return float("nan")
    return s / n_workers
