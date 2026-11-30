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


def noop(x: Any) -> Any:
    """Trivial worker task (module-level so it pickles under spawn); used to time pool lifecycle."""
    return x
