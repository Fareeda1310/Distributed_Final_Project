"""
timed_runs.py
=============

Unified Cold / Warm timing for Degree Centrality and PageRank in all three modes
(sequential / multiprocessing / distributed)  -  fix for audit finding F-04.

Why this exists
---------------
``result.execution_time_seconds`` used to mean different things per mode: it included pool
start-up and shutdown for multiprocessing, but excluded cluster start-up/shutdown for Dask. The
algorithms now accept an existing resource (``pool=`` / ``client=``) and, when given one, time
ONLY the computation. This module builds the two measurement protocols on top of that. The
algorithms' results and the default behaviour of the existing functions are unchanged.

Definitions (every number is a ``time.perf_counter()`` reading around the real operation)
-----------------------------------------------------------------------------------------
Cold Run  - the resources are created, used once and closed inside the measurement:
    startup_seconds   create the Pool / LocalCluster AND prove every worker answers a probe task
    execution_seconds the algorithm only (``result.execution_time_seconds``; includes its own CSR /
                      shared-memory setup, identical in every mode)
    shutdown_seconds  close / terminate the resources
    total_seconds     wall clock from before the first startup step until after the last shutdown
Warm Run  - resources already exist and are verified ready BEFORE the measurement window:
    execution_seconds the algorithm only; startup / shutdown are ``None`` (not part of the window)
    total_seconds     wall clock of the measured call (>= execution_seconds; the small gap is
                      argument validation and result wrapping, never resource handling)
Subtracting startup from a Cold time is NOT used to obtain a Warm time anywhere.

Sequential owns no resources: startup / shutdown are ``None`` ("n/a"), never a made-up 0.

Resource ownership
------------------
* Created by these functions  -> closed by these functions (``finally``; ``terminate`` on error).
* Passed in by the caller (``pool=`` / ``client=``) -> used, verified ready, NEVER closed - not even
  when the readiness check fails or the algorithm raises.

Error handling when closing
---------------------------
Every owned resource gets its own close attempt, so one failing close never leaves another resource
(e.g. the Dask cluster after a Pool) open. If an exception is already in flight (the algorithm or a
readiness check failed) it is the one that propagates; close failures are attached to it as notes
(``add_note``, Python 3.11+). If nothing else failed, the first close error is raised and any further
close errors are attached to it.

Readiness timeouts
------------------
``ready_timeout`` bounds every readiness proof. Pool: ``map_async(...).get(remaining)``. Dask: the
Dask calls are run in a daemon thread that is waited on for at most the remaining time - no Dask
keyword is assumed. A timed-out Dask call cannot be cancelled from here; its thread is abandoned.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ._parallel_utils import require_graph, require_positive_int, verify_pool_ready
from .data_loading import GraphData

ALGORITHMS = ("degree", "pagerank")
MODES = ("sequential", "multiprocessing", "distributed")


@dataclass
class RunTiming:
    run_kind: str                       # "cold" | "warm"
    algorithm: str                      # "degree" | "pagerank"
    mode: str                           # "sequential" | "multiprocessing" | "distributed"
    workers: int
    execution_seconds: float
    startup_seconds: Optional[float]    # None -> not part of this measurement
    shutdown_seconds: Optional[float]   # None -> not part of this measurement
    total_seconds: float
    resources_created_here: bool        # True: created (and closed) by timed_runs; False: caller's / none
    ready_workers: int = 0              # distinct workers proven ready by a probe (0 for sequential)


@dataclass
class TimedRun:
    result: Any                         # DegreeCentralityResult | PageRankResult (unchanged by timing)
    timing: RunTiming


# --------------------------------------------------------------------------- #
# Error-collecting helpers
# --------------------------------------------------------------------------- #

def _attempt(errors: List[BaseException], fn: Callable[..., Any], *args: Any) -> None:
    """Run ``fn(*args)``; record (do not raise) an ``Exception`` so the caller can go on closing."""
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001 - collected and re-reported by _report_close_errors
        errors.append(exc)


def _note(target: BaseException, other: BaseException) -> None:
    add = getattr(target, "add_note", None)           # Python 3.11+
    if add is not None:
        add(f"additional error while closing resources: {type(other).__name__}: {other}")


def _report_close_errors(errors: List[BaseException], original: Optional[BaseException]) -> None:
    """
    ``original`` set  -> attach the close errors to it and return (the original keeps propagating).
    ``original`` None -> raise the first close error, with the others attached to it.
    """
    if not errors:
        return
    if original is not None:
        for e in errors:
            _note(original, e)
        return
    for e in errors[1:]:
        _note(errors[0], e)
    raise errors[0]


def _bounded(fn: Callable[[], Any], timeout: float, what: str) -> Any:
    """Run ``fn`` in a daemon thread and wait at most ``timeout`` s; RuntimeError on timeout."""
    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True, name=f"timed_runs:{what}")
    thread.start()
    thread.join(max(0.0, timeout))
    if thread.is_alive():
        raise RuntimeError(f"{what} did not finish within {timeout}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


# --------------------------------------------------------------------------- #
# Resource helpers
# --------------------------------------------------------------------------- #

def _dask_probe() -> int:
    """Runs ON each Dask worker: imports what the tasks need, returns the worker PID."""
    import os

    from . import dask_analytics, pagerank  # noqa: F401
    return os.getpid()


def verify_dask_ready(client: Any, expected: int, timeout: float = 60.0) -> int:
    """
    Prove ``expected`` Dask workers are connected AND executing code; returns how many answered.
    The whole check (connect wait + probe on every worker) is bounded by ``timeout`` seconds.
    """
    deadline = time.perf_counter() + timeout

    def left() -> float:
        return deadline - time.perf_counter()

    _bounded(lambda: client.wait_for_workers(expected), left(), "waiting for Dask workers")
    answers = _bounded(lambda: client.run(_dask_probe), left(), "Dask worker probe")
    if len(answers) < expected:
        raise RuntimeError(f"only {len(answers)} of {expected} Dask workers answered the probe")
    return len(answers)


def close_pool(pool: Any, ok: bool = True) -> None:
    """
    Close (``ok=True``) or terminate (``ok=False``) a Pool and join it. ``join`` is always attempted,
    and if a graceful ``close`` fails the pool is terminated before joining. The first error raised.
    """
    errors: List[BaseException] = []
    _attempt(errors, pool.close if ok else pool.terminate)
    if errors and ok:                                  # graceful close failed: do not leave it running
        _attempt([], pool.terminate)
    _attempt(errors, pool.join)
    _report_close_errors(errors, None)


def create_ready_pool(workers: int, timeout: float = 60.0):
    """
    Create a ``spawn`` Pool and verify all its workers are ready. Returns ``(pool, ready_workers)``.
    If the readiness proof fails or times out the Pool is terminated before the error propagates.
    """
    require_positive_int("workers", workers)
    pool = mp.get_context("spawn").Pool(processes=workers)
    try:
        ready = len(verify_pool_ready(pool, workers, timeout))
    except BaseException as exc:
        errors: List[BaseException] = []
        _attempt(errors, close_pool, pool, False)
        _report_close_errors(errors, exc)
        raise
    return pool, ready


def create_ready_cluster(workers: int, timeout: float = 60.0):
    """Member 5's ``create_cluster`` + readiness proof. Returns ``(infra, cluster, client, ready_workers)``."""
    from .dask_analytics import load_infrastructure

    require_positive_int("workers", workers)
    infra = load_infrastructure()
    cluster, client = infra.create_cluster(n_workers=workers)
    try:
        ready = verify_dask_ready(client, workers, timeout)
    except BaseException as exc:
        errors: List[BaseException] = []
        _attempt(errors, infra.close_cluster, cluster, client)
        _report_close_errors(errors, exc)
        raise
    return infra, cluster, client, ready


class WarmResources:
    """
    Context manager that owns the resources of a Warm Run and shares them between runs::

        with WarmResources(workers=2, modes=("multiprocessing", "distributed")) as res:
            run_warm("degree", "multiprocessing", graph, 2, pool=res.pool)
            run_warm("pagerank", "distributed", graph, 2, client=res.client)

    Creation and closing happen OUTSIDE any measured window; their durations are kept in
    ``create_seconds`` / ``close_seconds`` for transparency only. Every resource is closed on exit
    (each in its own attempt, see the module docstring), also when the body raised. A mode whose
    resource cannot be built is recorded in ``errors`` instead of aborting the other modes.
    """

    def __init__(self, workers: int, modes=("multiprocessing", "distributed"), ready_timeout: float = 60.0):
        self.workers = require_positive_int("workers", workers)
        self.modes = tuple(modes)
        self.ready_timeout = ready_timeout
        self.pool = None
        self.client = None
        self._cluster = None
        self._infra = None
        self.ready: Dict[str, int] = {}
        self.errors: Dict[str, BaseException] = {}
        self.create_seconds: Dict[str, float] = {}
        self.close_seconds: Dict[str, float] = {}

    def __enter__(self) -> "WarmResources":
        try:
            if "multiprocessing" in self.modes:
                t = time.perf_counter()
                try:
                    self.pool, self.ready["multiprocessing"] = create_ready_pool(self.workers, self.ready_timeout)
                    self.create_seconds["multiprocessing"] = time.perf_counter() - t
                except Exception as exc:  # noqa: BLE001 - reported per mode, not hidden
                    self.errors["multiprocessing"] = exc
            if "distributed" in self.modes:
                t = time.perf_counter()
                try:
                    self._infra, self._cluster, self.client, self.ready["distributed"] = \
                        create_ready_cluster(self.workers, self.ready_timeout)
                    self.create_seconds["distributed"] = time.perf_counter() - t
                except Exception as exc:  # noqa: BLE001
                    self.errors["distributed"] = exc
        except BaseException as exc:
            self._close_all(exc)
            raise
        return self

    def _close_all(self, original: Optional[BaseException]) -> None:
        errors: List[BaseException] = []
        if self.pool is not None:
            pool, self.pool = self.pool, None              # forget first: never closed twice
            t = time.perf_counter()
            _attempt(errors, close_pool, pool, original is None)
            self.close_seconds["multiprocessing"] = time.perf_counter() - t
        if self.client is not None:                       # attempted even if the pool close failed
            infra, cluster, client = self._infra, self._cluster, self.client
            self.client = self._cluster = None
            t = time.perf_counter()
            _attempt(errors, infra.close_cluster, cluster, client)
            self.close_seconds["distributed"] = time.perf_counter() - t
        _report_close_errors(errors, original)

    def __exit__(self, exc_type, exc, tb) -> None:
        self._close_all(exc if exc_type is not None else None)


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #

def _runner(algorithm: str, mode: str) -> Callable[..., Any]:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if algorithm == "degree":
        from .degree_centrality import degree_centrality_multiprocessing as mp_fn
        from .degree_centrality import degree_centrality_sequential as seq_fn
        if mode == "distributed":
            from .dask_analytics import degree_centrality_dask as dask_fn
    else:
        from .pagerank import pagerank_multiprocessing as mp_fn
        from .pagerank import pagerank_sequential as seq_fn
        if mode == "distributed":
            from .dask_analytics import pagerank_dask as dask_fn
    if mode == "sequential":
        return lambda graph, workers, pool, client, kw: seq_fn(graph, **kw)
    if mode == "multiprocessing":
        return lambda graph, workers, pool, client, kw: mp_fn(graph, num_processes=workers, pool=pool, **kw)
    return lambda graph, workers, pool, client, kw: dask_fn(graph, client=client, n_workers=workers, **kw)


# --------------------------------------------------------------------------- #
# Cold / Warm
# --------------------------------------------------------------------------- #

def run_cold(algorithm: str, mode: str, graph: GraphData, workers: int = 2, *,
             ready_timeout: float = 60.0, **algo_kwargs) -> TimedRun:
    """Cold Run: create resources, run once, close them - all inside the measured window."""
    require_graph(graph)
    workers = require_positive_int("workers", workers)
    run = _runner(algorithm, mode)
    t_total = time.perf_counter()
    startup = shutdown = None
    ready = 0

    if mode == "sequential":
        result = run(graph, 1, None, None, algo_kwargs)
        workers = 1
    elif mode == "multiprocessing":
        t = time.perf_counter()
        pool, ready = create_ready_pool(workers, ready_timeout)
        startup = time.perf_counter() - t
        original: Optional[BaseException] = None
        try:
            result = run(graph, workers, pool, None, algo_kwargs)
        except BaseException as exc:
            original = exc
            raise
        finally:
            t = time.perf_counter()
            errors: List[BaseException] = []
            _attempt(errors, close_pool, pool, original is None)
            shutdown = time.perf_counter() - t
            _report_close_errors(errors, original)
    else:
        t = time.perf_counter()
        infra, cluster, client, ready = create_ready_cluster(workers, ready_timeout)
        startup = time.perf_counter() - t
        original = None
        try:
            result = run(graph, workers, None, client, algo_kwargs)
        except BaseException as exc:
            original = exc
            raise
        finally:
            t = time.perf_counter()
            errors = []
            _attempt(errors, infra.close_cluster, cluster, client)
            shutdown = time.perf_counter() - t
            _report_close_errors(errors, original)

    total = time.perf_counter() - t_total
    timing = RunTiming(
        run_kind="cold", algorithm=algorithm, mode=mode,
        workers=result.num_processes if mode != "sequential" else 1,
        execution_seconds=result.execution_time_seconds, startup_seconds=startup,
        shutdown_seconds=shutdown, total_seconds=total,
        resources_created_here=mode != "sequential", ready_workers=ready,
    )
    return TimedRun(result, timing)


def run_warm(algorithm: str, mode: str, graph: GraphData, workers: int = 2, *,
             pool: Any = None, client: Any = None, warmup_runs: int = 0,
             ready_timeout: float = 60.0, **algo_kwargs) -> TimedRun:
    """
    Warm Run: resources exist and are verified ready BEFORE the measured window.

    ``pool`` (multiprocessing) / ``client`` (distributed) given -> the caller's resource: re-verified
    (within ``ready_timeout``), used, never closed - also not when that verification fails. Not given ->
    created here, verified, used and closed AFTER the measurement; its creation/closing is outside the
    window and not reported as startup/shutdown. ``warmup_runs`` extra untimed runs of the same
    algorithm can be requested before the measured one.
    """
    require_graph(graph)
    workers = require_positive_int("workers", workers)
    warmup_runs = int(warmup_runs)
    run = _runner(algorithm, mode)
    own_pool = None
    own_cluster = None
    created_here = False
    ready = 0
    original: Optional[BaseException] = None
    try:
        if mode == "multiprocessing":
            if pool is None:
                pool, ready = create_ready_pool(workers, ready_timeout)
                own_pool = pool
                created_here = True
            else:
                ready = len(verify_pool_ready(pool, workers, ready_timeout))
        elif mode == "distributed":
            if client is None:
                infra, cluster, client, ready = create_ready_cluster(workers, ready_timeout)
                own_cluster = (infra, cluster, client)
                created_here = True
            else:
                ready = verify_dask_ready(client, workers, ready_timeout)
        else:
            workers = 1

        for _ in range(warmup_runs):                       # untimed, optional
            run(graph, workers, pool, client, algo_kwargs)

        t_window = time.perf_counter()                     # ---- measured window starts
        result = run(graph, workers, pool, client, algo_kwargs)
        window = time.perf_counter() - t_window            # ---- measured window ends
    except BaseException as exc:
        original = exc
        raise
    finally:                                               # only resources created HERE are closed
        errors: List[BaseException] = []
        if own_pool is not None:
            _attempt(errors, close_pool, own_pool, original is None)
        if own_cluster is not None:
            _attempt(errors, own_cluster[0].close_cluster, own_cluster[1], own_cluster[2])
        _report_close_errors(errors, original)

    timing = RunTiming(
        run_kind="warm", algorithm=algorithm, mode=mode,
        workers=result.num_processes if mode != "sequential" else 1,
        execution_seconds=result.execution_time_seconds, startup_seconds=None, shutdown_seconds=None,
        total_seconds=window, resources_created_here=created_here, ready_workers=ready,
    )
    return TimedRun(result, timing)
