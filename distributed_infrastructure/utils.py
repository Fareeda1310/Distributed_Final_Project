import math
import os
import time
from numbers import Integral, Real

import psutil

# Prime psutil's CPU counter: the first cpu_percent(interval=None) call is
# meaningless, so it is made once at import time.
psutil.cpu_percent(interval=None)


class Timer:
    """
    Measure elapsed time:

        with Timer() as timer:
            ...
        print(timer.elapsed)
    """

    def __enter__(self):
        self.elapsed = 0.0
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.elapsed = time.perf_counter() - self._start
        return False


def get_system_info():
    """CPU cores, total/available memory and current CPU/RAM usage."""

    memory = psutil.virtual_memory()

    # Respect CPU affinity (containers, taskset) where the OS supports it.
    if hasattr(os, "sched_getaffinity"):
        cpu_cores = len(os.sched_getaffinity(0))
    else:
        cpu_cores = os.cpu_count()

    return {
        "cpu_cores": cpu_cores,
        "total_memory": memory.total,
        "available_memory": memory.available,
        "memory_percent": memory.percent,
        "cpu_percent": psutil.cpu_percent(interval=None)
    }


def _validate_time(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number")

    if not math.isfinite(value) or value <= 0:
        raise ValueError("Times must be positive")


def speedup(sequential_time, parallel_time):
    """Speedup = T_sequential / T_parallel (both times must be positive and finite)."""

    _validate_time(sequential_time, "Sequential time")
    _validate_time(parallel_time, "Parallel time")

    return sequential_time / parallel_time


def efficiency(sequential_time, parallel_time, n_workers):
    """Efficiency = Speedup / number of workers."""

    if isinstance(n_workers, bool) or not isinstance(n_workers, Integral) or n_workers <= 0:
        raise ValueError("Number of workers must be a positive integer")

    return speedup(sequential_time, parallel_time) / int(n_workers)
