import os
import time

import psutil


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

    return {
        "cpu_cores": os.cpu_count(),
        "total_memory": memory.total,
        "available_memory": memory.available,
        "memory_percent": memory.percent,
        "cpu_percent": psutil.cpu_percent(interval=None)
    }


def speedup(sequential_time, parallel_time):
    """Speedup = T_sequential / T_parallel."""

    if sequential_time < 0 or parallel_time <= 0:
        raise ValueError("Times must be positive")

    return sequential_time / parallel_time


def efficiency(sequential_time, parallel_time, n_workers):
    """Efficiency = Speedup / number of workers."""

    if isinstance(n_workers, bool) or not isinstance(n_workers, int) or n_workers <= 0:
        raise ValueError("Number of workers must be a positive integer")

    return speedup(sequential_time, parallel_time) / n_workers