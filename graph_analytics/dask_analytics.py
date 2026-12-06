"""
dask_analytics.py
=================

Dask implementations of Degree Centrality and PageRank (Member 3), built on
top of Member 5's shared ``distributed_infrastructure`` package.

Nothing here re-implements cluster management, task scheduling, chunking or
aggregation - those come from Member 5's package (unchanged):

======================================  =====================================
Member 5 utility                        Used for
======================================  =====================================
``create_cluster`` / ``close_cluster``  only when the caller passes no client
``get_workers_info``                    number of workers (default chunking)
``chunk_ranges``                        split the node indices into chunks
``submit_tasks`` + ``gather_results``   Degree Centrality (one task / chunk)
``submit_task``  + ``gather_results``   PageRank (one task / chunk / iteration)
``aggregate_concat``                    ordered merge of the per-chunk arrays
``speedup`` / ``efficiency``            benchmark only (benchmarks/benchmark.py)
======================================  =====================================

Numerics are shared with the existing code: PageRank reuses the very same
kernel (``pagerank._rank_range``), setup and convergence test as the
Sequential/Multiprocessing modes, so the Dask scores are identical to the
sequential ones (every node's neighbour sum is accumulated in the same order).

Design
------
Degree Centrality - one task per chunk of nodes; a task receives only its
chunk's adjacency lists and returns the chunk's degrees (same decomposition as
the multiprocessing mode). Chunks are merged in order with ``aggregate_concat``.

PageRank - the CSR graph (two typed arrays) is *scattered once* to every worker
(``client.scatter(..., broadcast=True)``); each iteration the parent computes
the contribution vector, scatters it to every worker, submits one task per
chunk (Futures passed to ``submit_task`` become task dependencies) and gathers
the results. ``gather_results`` is the per-iteration barrier: iteration t+1 is
built only after every chunk of iteration t has been merged, so all workers
always read the same previous-iteration scores and nothing mutable is shared.

Client handling
---------------
``client=None`` (default): a local cluster is created with Member 5's
``create_cluster(n_workers)`` and closed again with ``close_cluster`` (also on
error). To reuse a cluster across calls (recommended - starting worker
processes is slow), create it yourself and pass ``client=``.
``execution_time_seconds`` covers the computation on an *already running*
cluster; cluster start-up/shutdown are reported separately in
``result.overhead["measured"]`` (``cluster_create_seconds`` /
``cluster_close_seconds``) when the function created the cluster itself.

Imports: this module imports neither Dask nor Member 5's package at import time
(so ``import graph_analytics`` keeps working on machines without Dask); they
are loaded on first use. Task functions are module-level, so workers only ever
import ``graph_analytics`` (never ``distributed_infrastructure``).

Windows note: ``create_cluster`` starts worker *processes* (spawn), so scripts
must be run under ``if __name__ == "__main__":`` (pytest and the benchmark CLI
already are).
"""

from __future__ import annotations

import sys
import time
from array import array
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from ._parallel_utils import make_task_records, pickle_cost, require_graph, require_positive_int, task_seconds
from .data_loading import GraphData
from .degree_centrality import DegreeCentralityResult, _centrality_from_degrees
from . import pagerank as _pr
from .pagerank import (
    PageRankResult,
    _empty_result,
    _prepare_iteration,
    _rank_range,
    _setup,
    _validate_pagerank_params,
    shared_rank_task,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Lazy access to Member 5's infrastructure
# --------------------------------------------------------------------------- #

def load_infrastructure():
    """
    Import and return Member 5's ``distributed_infrastructure`` package.

    The package lives in the project root (next to ``graph_analytics/``); the
    root is added to ``sys.path`` if needed. Raises ``ImportError`` with
    install instructions if the package or Dask is missing.
    """
    try:
        import distributed_infrastructure as infra
        return infra
    except ImportError as first_error:
        root = str(PROJECT_ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)
            try:
                import distributed_infrastructure as infra
                return infra
            except ImportError as second_error:
                first_error = second_error
        raise ImportError(
            "The Dask modes need Member 5's `distributed_infrastructure` package (project root) and its "
            "dependencies. Install them with `pip install -r requirements.txt` "
            f"(dask[distributed], numpy, pandas, psutil). Original error: {first_error}"
        ) from first_error


@contextmanager
def _client_scope(infra, client, n_workers: int, stats: Dict[str, float]) -> Iterator[Any]:
    """Use the caller's client, or create/close one with Member 5's cluster utilities."""
    if client is not None:
        yield client
        return
    t = time.perf_counter()
    cluster, new_client = infra.create_cluster(n_workers=n_workers)
    stats["cluster_create_seconds"] = time.perf_counter() - t
    try:
        yield new_client
    finally:
        t = time.perf_counter()
        infra.close_cluster(cluster, new_client)
        stats["cluster_close_seconds"] = time.perf_counter() - t


def _validate_dask_params(n_workers: Any, chunk_size: Any) -> None:
    require_positive_int("n_workers", n_workers)
    if chunk_size is not None:
        require_positive_int("chunk_size", chunk_size)


def _count_workers(infra, client) -> int:
    workers = len(infra.get_workers_info(client))
    if workers == 0:
        raise RuntimeError("The Dask cluster has no active workers")
    return workers


def _chunk_ranges(infra, n: int, workers: int, chunk_size: Optional[int]):
    """Member 5's ``chunk_ranges``; default chunk = one near-equal chunk per worker."""
    size = chunk_size if chunk_size is not None else -(-n // workers)
    return infra.chunk_ranges(n, size)


# --------------------------------------------------------------------------- #
# Degree Centrality
# --------------------------------------------------------------------------- #

def _degree_chunk_task(task):
    """Worker: degrees of one chunk. Module-level so Dask can ship it by reference."""
    start, adjacency_lists = task
    t = time.perf_counter()
    degrees = array("q", map(len, adjacency_lists))
    return start, degrees, task_seconds(t)


def degree_centrality_dask(
    graph: GraphData,
    client=None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
) -> DegreeCentralityResult:
    """
    Degree centrality computed with Dask (same output as the sequential mode).

    Parameters
    ----------
    client : an active ``dask.distributed.Client``; ``None`` -> a local cluster
             of ``n_workers`` workers is created (Member 5's ``create_cluster``)
             and closed afterwards.
    n_workers : positive int; used only when ``client`` is ``None``.
    chunk_size : positive int or ``None`` - nodes per task (``None`` -> one
             near-equal chunk per worker).
    measure_overhead : also pickle the real task payloads once (outside the
             timed region) to report their size/pickling time.

    ``result.num_processes`` is the number of Dask workers used.
    """
    require_graph(graph)
    _validate_dask_params(n_workers, chunk_size)
    n = graph.num_nodes
    if n == 0:  # nothing to distribute: no cluster needed
        return DegreeCentralityResult(
            degree={}, centrality={}, num_nodes=0, mode="dask", num_processes=n_workers,
            execution_time_seconds=0.0, chunk_size=chunk_size, num_chunks=0,
        )

    infra = load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        nodes, adjacency = graph.node_ids, graph.adjacency
        ranges = _chunk_ranges(infra, n, workers, chunk_size)
        tasks = [(s, [adjacency[node] for node in nodes[s:e]]) for s, e in ranges]
        measured["parent_prep_seconds"] = time.perf_counter() - start

        t = time.perf_counter()
        futures = infra.submit_tasks(active, _degree_chunk_task, tasks)
        results = infra.gather_results(active, futures)  # blocks until ALL chunks are done
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        if [r[0] for r in results] != [s for s, _ in ranges]:  # defensive: gather keeps task order
            raise RuntimeError("Dask returned chunks out of order")
        degrees = infra.aggregate_concat([r[1] for r in results])
        degree = dict(zip(nodes, degrees.tolist()))
        centrality = _centrality_from_degrees(degree, n)
        measured["merge_seconds"] = time.perf_counter() - t

        elapsed = time.perf_counter() - start

    task_times = [r[2] for r in results]
    measured["worker_compute_seconds_sum"] = sum(task_times)
    measured["worker_compute_seconds_max_task"] = max(task_times)
    critical = max(max(task_times), sum(task_times) / workers)
    overhead: Dict[str, Dict[str, float]] = {
        "measured": measured,
        "estimated": {
            # dispatch wall time minus the best possible compute time on `workers` workers:
            # scheduling, serialisation, network/IPC, result transfer, load imbalance.
            "first_dispatch_non_compute_seconds": max(0.0, measured["dispatch_wall_seconds"] - critical),
        },
    }
    if measure_overhead:  # outside the timed region
        size, secs = pickle_cost(tasks, repeats=1)
        rsize, rsecs = pickle_cost(results, repeats=1)
        measured["task_payload_bytes_total"] = size
        measured["task_pickle_seconds_total"] = secs
        measured["result_payload_bytes_total"] = rsize
        measured["result_pickle_seconds_total"] = rsecs

    return DegreeCentralityResult(
        degree=degree, centrality=centrality, num_nodes=n, mode="dask",
        num_processes=workers, execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0], num_chunks=len(ranges), overhead=overhead,
        task_records=make_task_records(task_times),
    )


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #

def _pagerank_chunk_task(offsets, neighbors, contrib, start, end, base, damping):
    """
    Worker: new scores for node indices ``[start, end)``. ``offsets``, ``neighbors`` and
    ``contrib`` arrive as (scattered) Futures resolved by Dask; they are only read.
    """
    t = time.perf_counter()
    out = _rank_range(start, end, offsets, neighbors, contrib, base, damping)
    return start, out, task_seconds(t)


def _client_is_local(client) -> bool:
    """True when the scheduler (and therefore the LocalCluster workers) run on this machine."""
    try:
        address = str(client.scheduler.address)
    except Exception:
        return False
    return address.startswith("inproc://") or any(h in address for h in ("127.0.0.1", "localhost", "[::1]"))


def _pagerank_dask_shared(infra, active, workers, graph, damping, max_iterations, tolerance,
                          chunk_size, measure_overhead, measured, start) -> PageRankResult:
    """
    Dask PageRank over shared memory (LocalCluster only): the graph is copied once into named shared
    blocks, every task carries just ``(token, n, nnz, start, end, base, damping)`` and writes its slice
    of the result in place, so no graph / contribution vector / score chunk is serialised by Dask.
    Same kernel arithmetic as the other modes -> identical scores.
    """
    from ._shared import SharedGraphBuffers
    np = _pr._np
    n = graph.num_nodes
    ranges = _chunk_ranges(infra, n, workers, chunk_size)
    iterations_run, converged, final_diff = 0, False, float("inf")
    prep = dispatch = merge = compute_sum = 0.0
    first_dispatch = first_non_compute = steady_non_compute = 0.0
    last_task = last_result = None
    task_log: List[Dict[str, Any]] = []
    buf = None
    contrib = out = None
    try:
        t = time.perf_counter()
        csr, inv_degree, dangling = _setup(graph)
        measured["csr_build_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        buf = SharedGraphBuffers(csr.offsets, csr.neighbors, n)
        measured["scatter_graph_seconds"] = time.perf_counter() - t   # = copy into shared memory
        measured["shared_memory_bytes"] = float(buf.total_bytes)
        contrib, out = buf.views["contrib"], buf.views["out"]
        inv = np.frombuffer(inv_degree, dtype=np.float64)
        dang = np.frombuffer(dangling, dtype=np.int64)
        cur = np.full(n, 1.0 / n)

        for iteration in range(1, max_iterations + 1):
            t0 = time.perf_counter()
            dangling_mass = float(cur[dang].sum()) if len(dang) else 0.0
            base = (1.0 - damping) / n + damping * dangling_mass / n
            np.multiply(cur, inv, out=contrib)
            tasks = [(buf.token, n, buf.nnz, s, e, base, damping) for s, e in ranges]
            t1 = time.perf_counter()

            futures = [infra.submit_task(active, shared_rank_task, task) for task in tasks]
            # Barrier: returns only when EVERY chunk of this iteration is done.
            results = infra.gather_results(active, futures)
            t2 = time.perf_counter()
            del futures

            if [r[0] for r in results] != [s for s, _ in ranges]:
                raise RuntimeError("Dask returned chunks out of order")
            final_diff = float(np.abs(out - cur).sum())
            np.copyto(cur, out)
            t3 = time.perf_counter()

            task_times = [r[1] for r in results]
            task_log.extend(make_task_records(task_times))
            critical = max(max(task_times), sum(task_times) / workers)
            prep += t1 - t0
            dispatch += t2 - t1
            merge += t3 - t2
            compute_sum += sum(task_times)
            non_compute = max(0.0, (t2 - t1) - critical)
            if iteration == 1:
                first_dispatch, first_non_compute = t2 - t1, non_compute
            else:
                steady_non_compute += non_compute
            last_task, last_result = tasks[0], results[0]

            iterations_run = iteration
            if final_diff < tolerance:
                converged = True
                break

        result_scores = dict(zip(csr.node_ids, cur.tolist()))
        elapsed = time.perf_counter() - start
    finally:
        contrib = out = None
        if buf is not None:
            buf.close()

    measured.update({
        "parent_prep_seconds": prep,
        "scatter_contrib_seconds": 0.0,   # nothing is scattered: the vector is written in place
        "dispatch_wall_seconds": dispatch,
        "first_dispatch_wall_seconds": first_dispatch,
        "merge_seconds": merge,
        "worker_compute_seconds_sum": compute_sum,
        "uses_shared_memory": 1.0,
    })
    overhead: Dict[str, Dict[str, float]] = {
        "measured": measured,
        "estimated": {
            "first_dispatch_non_compute_seconds": first_non_compute,
            "steady_state_non_compute_seconds": steady_non_compute,
        },
    }
    if measure_overhead:  # outside the timed region
        task_size, task_secs = pickle_cost(last_task, repeats=1)
        res_size, res_secs = pickle_cost(last_result, repeats=1)
        measured.update({
            # bytes placed in shared memory (written once / per iteration) - NOT serialised by Dask
            "init_payload_bytes": float(buf.total_bytes if buf is not None else 0), "init_pickle_seconds": 0.0,
            "contrib_payload_bytes": float(8 * n), "contrib_pickle_seconds": 0.0,
            "task_payload_bytes": task_size, "task_pickle_seconds": task_secs,
            "result_payload_bytes": res_size, "result_pickle_seconds": res_secs,
        })

    return PageRankResult(
        scores=result_scores, num_nodes=n, damping=damping, max_iterations=max_iterations,
        tolerance=tolerance, iterations_run=iterations_run, converged=converged,
        final_diff=final_diff, mode="dask", num_processes=workers, execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0], num_chunks=len(ranges), overhead=overhead,
        task_records=task_log,
    )


def pagerank_dask(
    graph: GraphData,
    damping: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
    client=None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
    use_shared_memory: Optional[bool] = None,
) -> PageRankResult:
    """
    Standard PageRank computed with Dask (same scores / iteration count as the
    sequential mode; design and synchronisation argument in the module docstring).

    ``client`` / ``n_workers`` / ``chunk_size`` / ``measure_overhead`` as in
    :func:`degree_centrality_dask`. ``result.num_processes`` is the number of workers.

    ``use_shared_memory``: ``None`` (default) -> on a LOCAL cluster with the NumPy kernel the graph
    and score vectors are shared through ``multiprocessing.shared_memory`` instead of being serialised
    through the Dask scheduler (far less overhead, identical scores). ``False`` forces the original
    scatter design (required for a remote cluster); ``True`` forces shared memory.
    """
    import numpy as np

    require_graph(graph)
    damping, max_iterations, tolerance = _validate_pagerank_params(damping, max_iterations, tolerance)
    _validate_dask_params(n_workers, chunk_size)
    n = graph.num_nodes
    if n == 0:
        return _empty_result("dask", damping, max_iterations, tolerance, n_workers, time.perf_counter())

    infra = load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        from ._shared import shared_memory_available
        use_shm = use_shared_memory
        if use_shm is None:
            use_shm = _pr._np is not None and _client_is_local(active) and shared_memory_available()
        if use_shm:
            if _pr._np is None:
                raise ImportError("use_shared_memory=True needs the NumPy kernel")
            return _pagerank_dask_shared(infra, active, workers, graph, damping, max_iterations, tolerance,
                                         chunk_size, measure_overhead, measured, start)

        csr, inv_degree, dangling = _setup(graph)
        ranges = _chunk_ranges(infra, n, workers, chunk_size)
        scores = array("d", [1.0 / n]) * n
        iterations_run, converged, final_diff = 0, False, float("inf")

        # The graph is sent to every worker ONCE and reused by every iteration.
        t = time.perf_counter()
        offsets_f, neighbors_f = active.scatter([csr.offsets, csr.neighbors], broadcast=True, hash=False)
        measured["scatter_graph_seconds"] = time.perf_counter() - t

        prep = scatter_c = dispatch = merge = compute_sum = 0.0
        first_dispatch = first_non_compute = steady_non_compute = 0.0
        sample_contrib = None
        last_results: List[Any] = []
        task_log: List[Dict[str, Any]] = []

        try:
            for iteration in range(1, max_iterations + 1):
                t0 = time.perf_counter()
                contrib, base = _prepare_iteration(scores, inv_degree, dangling, n, damping)
                t1 = time.perf_counter()
                (contrib_f,) = active.scatter([contrib], broadcast=True, hash=False)
                t2 = time.perf_counter()

                futures = [
                    infra.submit_task(active, _pagerank_chunk_task, offsets_f, neighbors_f, contrib_f,
                                      s, e, base, damping)
                    for s, e in ranges
                ]
                # Barrier: returns only when EVERY chunk of this iteration is done.
                results = infra.gather_results(active, futures)
                t3 = time.perf_counter()
                del futures, contrib_f  # let the scheduler release this iteration's contrib vector

                if [r[0] for r in results] != [s for s, _ in ranges]:
                    raise RuntimeError("Dask returned chunks out of order")
                merged = infra.aggregate_concat([r[1] for r in results])
                if merged.shape[0] != n:
                    raise RuntimeError(f"Expected {n} scores from the chunks, got {merged.shape[0]}")
                new_scores = array("d")
                new_scores.frombytes(np.ascontiguousarray(merged, dtype=np.float64).tobytes())
                final_diff = sum(abs(a - b) for a, b in zip(new_scores, scores))
                scores = new_scores
                t4 = time.perf_counter()

                task_times = [r[2] for r in results]
                task_log.extend(make_task_records(task_times))
                critical = max(max(task_times), sum(task_times) / workers)
                prep += t1 - t0
                scatter_c += t2 - t1
                dispatch += t3 - t2
                merge += t4 - t3
                compute_sum += sum(task_times)
                non_compute = max(0.0, (t3 - t2) - critical)
                if iteration == 1:  # also pays one-off costs (workers importing graph_analytics, etc.)
                    first_dispatch, first_non_compute = t3 - t2, non_compute
                else:
                    steady_non_compute += non_compute
                if sample_contrib is None:
                    sample_contrib = contrib
                last_results = results

                iterations_run = iteration
                if final_diff < tolerance:
                    converged = True
                    break
        finally:
            del offsets_f, neighbors_f

        result_scores = dict(zip(csr.node_ids, scores))
        elapsed = time.perf_counter() - start

    measured.update({
        "parent_prep_seconds": prep,                    # contrib vector (serial part)
        "scatter_contrib_seconds": scatter_c,           # contrib vector -> every worker, per iteration
        "dispatch_wall_seconds": dispatch,              # submit + gather wall time, summed over iterations
        "first_dispatch_wall_seconds": first_dispatch,  # iteration 1 only
        "merge_seconds": merge,                         # concat + convergence test (serial part)
        "worker_compute_seconds_sum": compute_sum,      # kernel time measured inside workers
    })
    overhead: Dict[str, Dict[str, float]] = {
        "measured": measured,
        "estimated": {
            "first_dispatch_non_compute_seconds": first_non_compute,
            "steady_state_non_compute_seconds": steady_non_compute,   # iterations 2..k
        },
    }
    if measure_overhead:  # outside the timed region
        init_size, init_secs = pickle_cost((csr.offsets, csr.neighbors), repeats=1)
        contrib_size, contrib_secs = pickle_cost(sample_contrib, repeats=1)
        res_size, res_secs = pickle_cost(last_results[0], repeats=1)
        measured.update({
            "init_payload_bytes": init_size, "init_pickle_seconds": init_secs,
            "contrib_payload_bytes": contrib_size, "contrib_pickle_seconds": contrib_secs,
            "result_payload_bytes": res_size, "result_pickle_seconds": res_secs,
        })

    return PageRankResult(
        scores=result_scores, num_nodes=n, damping=damping, max_iterations=max_iterations,
        tolerance=tolerance, iterations_run=iterations_run, converged=converged,
        final_diff=final_diff, mode="dask", num_processes=workers, execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0], num_chunks=len(ranges), overhead=overhead,
        task_records=task_log,
    )