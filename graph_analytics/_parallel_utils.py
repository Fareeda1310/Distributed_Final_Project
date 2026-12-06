"""
_parallel_utils.py
==================

Internal helpers shared by the Degree Centrality and PageRank multiprocessing
code (not part of the public API):

* strict parameter validation (positive integers, finite numbers),
* work partitioning into contiguous index ranges,
* a pool context manager with deterministic cleanup and timing,
* a tiny helper to measure pickling cost.

Windows note: the pools always use the ``spawn`` start method (the only one
Windows has, and also available on Linux/macOS) so behaviour is identical on
every platform. Worker entry points and initializers are therefore plain
module-level functions, and everything sent to workers must be picklable.
Callers must be inside ``if __name__ == "__main__":`` (or pytest) on Windows.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import numbers
import os
import pickle
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def require_positive_int(name: str, value: Any) -> int:
    """Return ``int(value)`` or raise ValueError/TypeError. Rejects bool, float, 0, negatives."""
    if not _is_int(value):
        raise TypeError(f"{name} must be a positive integer, got {value!r} ({type(value).__name__})")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer (>= 1), got {value}")
    return int(value)


def require_finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r} ({type(value).__name__})")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def require_graph(graph: Any) -> Any:
    """
    Return ``graph`` unchanged if it is a :class:`~graph_analytics.data_loading.GraphData`,
    otherwise raise ``TypeError`` (message contains "GraphData").

    Every public entry point (sequential, multiprocessing and Dask, for both algorithms)
    calls this FIRST, so a wrong object (``None``, a dict, a networkx graph, ...) fails
    immediately with a clear message instead of an ``AttributeError`` deep inside a worker.
    ``GraphData`` is imported lazily to keep this helper module free of import cycles.
    """
    from .data_loading import GraphData

    if not isinstance(graph, GraphData):
        raise TypeError(f"graph must be a GraphData instance, got {type(graph).__name__}")
    return graph


def validate_parallel_params(num_processes: Any, chunk_size: Any) -> Tuple[int, Optional[int]]:
    """``num_processes``: positive int. ``chunk_size``: positive int or None."""
    num_processes = require_positive_int("num_processes", num_processes)
    if chunk_size is not None:
        chunk_size = require_positive_int("chunk_size", chunk_size)
    return num_processes, chunk_size


# --------------------------------------------------------------------------- #
# Partitioning
# --------------------------------------------------------------------------- #

def make_ranges(num_items: int, num_processes: int, chunk_size: Optional[int] = None) -> List[Tuple[int, int]]:
    """
    Split ``range(num_items)`` into contiguous ``(start, end)`` ranges.

    * ``chunk_size`` given: ranges of exactly that many items (last may be shorter).
    * otherwise: ``num_processes`` near-equal ranges (fewer if there are fewer items).
    The ranges are disjoint and cover every item exactly once.
    """
    if num_items <= 0:
        return []
    if chunk_size is None:
        chunk_size = -(-num_items // num_processes)  # ceil division
    return [(s, min(s + chunk_size, num_items)) for s in range(0, num_items, chunk_size)]


# --------------------------------------------------------------------------- #
# Pool management
# --------------------------------------------------------------------------- #

@contextmanager
def managed_pool(
    processes: int,
    initializer: Optional[Callable] = None,
    initargs: tuple = (),
    stats: Optional[Dict[str, float]] = None,
) -> Iterator[Any]:
    """
    Create a ``spawn`` Pool and clean it up deterministically.

    * normal exit  -> ``close()`` + ``join()`` (workers finish and exit cleanly)
    * exception    -> ``terminate()`` + ``join()`` (no orphan workers)

    If ``stats`` is given it receives ``pool_create_seconds`` (time for the
    Pool constructor; under spawn this includes pickling ``initargs`` for each
    worker and launching the interpreters) and ``pool_shutdown_seconds``.
    """
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    pool = ctx.Pool(processes=processes, initializer=initializer, initargs=initargs)
    if stats is not None:
        stats["pool_create_seconds"] = time.perf_counter() - t0
    ok = False
    try:
        yield pool
        ok = True
    finally:
        t1 = time.perf_counter()
        if ok:
            pool.close()
        else:
            pool.terminate()
        pool.join()
        if stats is not None:
            stats["pool_shutdown_seconds"] = time.perf_counter() - t1


@contextmanager
def pool_scope(
    processes: int,
    initializer: Optional[Callable] = None,
    initargs: tuple = (),
    stats: Optional[Dict[str, float]] = None,
    pool: Any = None,
) -> Iterator[Any]:
    """
    Resource scope used by the multiprocessing algorithms.

    * ``pool is None``  -> the algorithm OWNS the pool: :func:`managed_pool` creates it and
      closes it (``terminate()`` on error), exactly as before.
    * ``pool`` given     -> the caller owns the pool (e.g. a Warm Run reusing one pool). It is
      used as-is and is NEVER closed or terminated here, not even on error.
    """
    if pool is not None:
        yield pool
        return
    with managed_pool(processes, initializer, initargs, stats=stats) as owned:
        yield owned


def probe_worker(_: Any) -> int:
    """
    Readiness probe (module-level so it pickles under spawn). Importing ``pagerank`` inside the
    worker loads the package and NumPy, so a probed worker is really ready to run tasks. The short
    sleep keeps one worker from draining the whole probe batch, so different workers get tasks.
    """
    import os

    from . import pagerank  # noqa: F401  (import is the point)
    time.sleep(0.02)
    return os.getpid()


def verify_pool_ready(pool: Any, workers: int, timeout: float = 60.0) -> List[int]:
    """
    Prove that ``workers`` DISTINCT worker processes of ``pool`` are alive and executing tasks.

    Sends probe batches until ``workers`` different PIDs have answered. ``timeout`` (seconds) is a hard
    bound on the whole call: every wait uses ``map_async(...).get(remaining)``, so a pool whose workers
    are stuck makes this raise ``RuntimeError`` after about ``timeout`` seconds instead of blocking
    forever. Returns the sorted PIDs. A pool that merely finished its constructor is not enough: under
    ``spawn`` the interpreters boot asynchronously.

    On timeout the pool is NOT touched (it may belong to the caller); probe tasks already queued in it
    stay queued, so a timed-out pool should be discarded by whoever owns it.
    """
    deadline = time.perf_counter() + timeout
    seen: set = set()
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise RuntimeError(f"only {len(seen)} of {workers} pool workers became ready within {timeout}s")
        batch = pool.map_async(probe_worker, range(workers * 8), chunksize=1)
        try:
            seen.update(batch.get(timeout=remaining))
        except mp.TimeoutError:
            raise RuntimeError(
                f"pool workers did not answer the readiness probe within {timeout}s "
                f"({len(seen)} of {workers} ready)") from None
        if len(seen) >= workers:
            return sorted(seen)


# --------------------------------------------------------------------------- #
# Serialization measurement
# --------------------------------------------------------------------------- #

def pickle_cost(obj: Any, repeats: int = 3) -> Tuple[int, float]:
    """Return ``(size_in_bytes, best_dumps_seconds)`` for ``pickle.dumps(obj)``.

    This measures only the parent-side serialization CPU time and the payload
    size. It does NOT include pipe transfer, unpickling in the worker or
    scheduling latency, so it is a lower bound on the real communication cost.
    """
    best = float("inf")
    size = 0
    for _ in range(max(1, repeats)):
        t = time.perf_counter()
        data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        best = min(best, time.perf_counter() - t)
        size = len(data)
    return size, best


class TaskTime(float):
    """Seconds a worker spent on ONE task, tagged with the process that ran it (``.worker``, e.g. ``"pid-4242"``).

    It is a ``float`` subclass on purpose: every task function keeps returning the same tuple shape with a plain
    number in the last slot, so all existing code (``sum(task_times)``, ``max(...)``, unpacking, comparisons) is
    unchanged, while the parent can still read WHICH worker produced the number. It survives pickling through a
    ``multiprocessing`` Pool and through Dask. Nothing is estimated: the pid is ``os.getpid()`` inside the worker.
    """

    def __new__(cls, seconds: float, worker: Optional[str] = None) -> "TaskTime":
        obj = super().__new__(cls, seconds)
        obj.worker = worker
        return obj


def task_seconds(started: float) -> TaskTime:
    """``time.perf_counter() - started`` as a :class:`TaskTime` tagged with this process (call inside the worker)."""
    return TaskTime(time.perf_counter() - started, f"pid-{os.getpid()}")


def make_task_records(task_times: Any) -> List[Dict[str, Any]]:
    """``[{"worker": "pid-N" | None, "seconds": float}, ...]`` from the task times a run collected."""
    return [{"worker": getattr(t, "worker", None), "seconds": float(t)} for t in task_times]


def noop(x: Any) -> Any:
    """Trivial worker task (module-level so it pickles under spawn); used to time pool lifecycle."""
    return x
