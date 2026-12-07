"""Per-task timing for the K-Means engines (multiprocessing and Dask).

``TaskTime`` is a ``float`` (seconds a worker spent on one task) that also remembers WHICH process ran it
(``.worker`` = ``"pid-N"``, read with ``os.getpid()`` inside the worker). Because it is a plain float subclass the
task functions keep returning the same tuples and nothing downstream has to change. ``TaskLog`` collects the
times of every parallel step and measures the wall time of the step (the compute window used for utilization).
"""

import os
import time


class TaskTime(float):
    def __new__(cls, seconds, worker=None):
        obj = super().__new__(cls, seconds)
        obj.worker = worker
        return obj


def task_seconds(started):
    """``perf_counter() - started`` tagged with this process (call it INSIDE the worker)."""
    return TaskTime(time.perf_counter() - started, f"pid-{os.getpid()}")


class TaskLog:
    """Collects ``{"worker", "seconds"}`` for every task and the wall time of every parallel step.

    ``wall_seconds``         sum of the wall times of all parallel steps (submit -> all results back);
    ``non_compute_seconds``  the engine's ESTIMATE of time not spent computing: per step, wall time minus the best
                             possible compute time on ``workers`` workers, ``max(slowest task, sum / workers)``
                             (it also contains transfer, idle waiting and load imbalance).
    """

    def __init__(self, workers):
        self.workers = max(1, int(workers))
        self.records = []
        self.wall_seconds = 0.0
        self.non_compute_seconds = 0.0

    def run(self, step):
        """``step()`` returns ``[(statistics, TaskTime), ...]``; returns the statistics only."""
        started = time.perf_counter()
        pairs = list(step())
        wall = time.perf_counter() - started
        times = [pair[1] for pair in pairs]
        self.records.extend({"worker": getattr(t, "worker", None), "seconds": float(t)} for t in times)
        if times:
            critical = max(max(times), sum(times) / self.workers)
            self.non_compute_seconds += max(0.0, wall - critical)
        self.wall_seconds += wall
        return [pair[0] for pair in pairs]

    def discount(self, seconds):
        """Remove ``seconds`` of failure recovery from the measured window.

        Recovery time is reported on its own (``recovery_time``); keeping it in the dispatch wall time would make a
        recovered run look like a run with a huge communication overhead.
        """
        seconds = max(0.0, float(seconds))
        self.wall_seconds = max(0.0, self.wall_seconds - seconds)
        self.non_compute_seconds = max(0.0, self.non_compute_seconds - seconds)
