"""
traversal.py
============

Member 2's Graph Traversal Engine: Breadth-First Search (BFS) and Shortest Path
in Sequential, Multiprocessing, and Dask (distributed) execution modes.

Conventions
-----------
* ``sources`` (or ``pairs``) are deduplicated while preserving first-seen order,
  so ``num_sources == len(distances_by_source) == len(visited_counts)`` and
  ``num_pairs == len(paths) == len(distances)`` always hold across all modes.
* ``mode`` is one of ``"sequential"``, ``"multiprocessing"``, or
  ``"distributed"`` (matching ``performance.adapters`` and ``ExperimentManager``).
* Parallel/distributed results populate ``result.overhead["measured"]`` and
  ``result.overhead["estimated"]`` (including worker compute times,
  communication overhead, worker utilization, and cold vs. exec-only times).
"""

from __future__ import annotations

import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from ._parallel_utils import (
    make_ranges,
    make_task_records,
    pickle_cost,
    pool_scope,
    require_graph,
    require_positive_int,
    task_seconds,
    validate_parallel_params,
)
from .data_loading import GraphData

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_WORKER_GRAPH: Optional[GraphData] = None


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #

@dataclass
class BFSResult:
    """Output of multi-source BFS across sequential, multiprocessing, or distributed modes."""

    distances_by_source: Dict[Any, Dict[Any, int]]
    visited_counts: Dict[Any, int]
    num_nodes: int
    num_sources: int
    mode: str  # "sequential" | "multiprocessing" | "distributed"
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None
    num_chunks: int = 1
    overhead: Dict[str, Any] = field(default_factory=dict)
    # One entry per executed task: {"worker": "pid-N", "seconds": s} (parallel modes; empty for sequential)
    task_records: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ShortestPathResult:
    """Output of multi-pair shortest path across sequential, multiprocessing, or distributed modes."""

    paths: Dict[Tuple[Any, Any], List[Any]]
    distances: Dict[Tuple[Any, Any], int]
    num_nodes: int
    num_pairs: int
    mode: str  # "sequential" | "multiprocessing" | "distributed"
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None
    num_chunks: int = 1
    overhead: Dict[str, Any] = field(default_factory=dict)
    # One entry per executed task: {"worker": "pid-N", "seconds": s} (parallel modes; empty for sequential)
    task_records: List[Dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Internal validation, deduplication, and overhead helpers
# --------------------------------------------------------------------------- #

def _prepare_sources(graph: GraphData, sources: Optional[Iterable[Any]]) -> List[Any]:
    """Return deduplicated sources (preserving first-seen order), defaulting to all nodes."""
    if sources is None:
        return list(graph.node_ids)
    return list(dict.fromkeys(sources))


def _prepare_pairs(pairs: Iterable[Tuple[Any, Any]]) -> List[Tuple[Any, Any]]:
    """Normalize and deduplicate (source, target) pairs while preserving first-seen order."""
    return list(dict.fromkeys((src, dst) for src, dst in pairs))


def _build_overhead(
    measured: Dict[str, float],
    task_times: List[float],
    workers: int,
    elapsed: float,
    graph: GraphData,
    chunks: List[Any],
    results: List[Any],
    measure_overhead: bool,
    is_dask: bool,
) -> Dict[str, Dict[str, float]]:
    """Populate measured worker timings, estimated utilization/overhead, and optional payload sizes."""
    sum_t = sum(task_times)
    max_t = max(task_times)
    measured["worker_compute_seconds_sum"] = sum_t
    measured["worker_compute_seconds_max_task"] = max_t
    measured["worker_compute_seconds_min_task"] = min(task_times)
    measured["worker_compute_seconds_avg_task"] = sum_t / len(task_times)

    critical = max(max_t, sum_t / workers)
    dispatch_wall = measured["dispatch_wall_seconds"]
    dispatch_non_compute = max(0.0, dispatch_wall - critical)

    if is_dask:
        scatter_s = measured.get("scatter_graph_seconds", 0.0)
        comm_overhead = scatter_s + dispatch_non_compute
        active_wall = scatter_s + dispatch_wall
        cluster_lifecycle = (
            measured.get("cluster_create_seconds", 0.0)
            + measured.get("cluster_close_seconds", 0.0)
        )
        total_wall = cluster_lifecycle + elapsed
        exec_only = elapsed
    else:
        comm_overhead = dispatch_non_compute
        active_wall = dispatch_wall
        pool_lifecycle = (
            measured.get("pool_create_seconds", 0.0)
            + measured.get("pool_shutdown_seconds", 0.0)
        )
        total_wall = elapsed
        exec_only = max(0.0, elapsed - pool_lifecycle)

    worker_utilization = min(1.0, sum_t / (workers * active_wall)) if active_wall > 0 else 0.0

    estimated = {
        "first_dispatch_non_compute_seconds": dispatch_non_compute,
        "communication_overhead_seconds": comm_overhead,
        "worker_utilization": worker_utilization,
        "total_wall_seconds": total_wall,
        "exec_only_seconds": exec_only,
    }

    if measure_overhead:
        g_size, g_secs = pickle_cost(graph, repeats=1)
        t_size, t_secs = pickle_cost(chunks, repeats=1)
        r_size, r_secs = pickle_cost(results, repeats=1)
        measured["graph_payload_bytes"] = float(g_size)
        measured["graph_pickle_seconds"] = g_secs
        measured["task_payload_bytes_total"] = float(t_size)
        measured["task_pickle_seconds_total"] = t_secs
        measured["result_payload_bytes_total"] = float(r_size)
        measured["result_pickle_seconds_total"] = r_secs

    return {"measured": measured, "estimated": estimated}


# --------------------------------------------------------------------------- #
# Lazy Dask infrastructure helpers (self-contained; decoupled from Member 3)
# --------------------------------------------------------------------------- #

def _load_infrastructure():
    """Lazily import Member 5's ``distributed_infrastructure`` package."""
    try:
        import distributed_infrastructure as infra
        return infra
    except ImportError as first_error:
        root = str(_PROJECT_ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)
            try:
                import distributed_infrastructure as infra
                return infra
            except ImportError as second_error:
                first_error = second_error
        raise ImportError(
            "The Dask modes need Member 5's `distributed_infrastructure` package (project root) "
            "and its dependencies. Install them with `pip install -r requirements.txt`. "
            f"Original error: {first_error}"
        ) from first_error


@contextmanager
def _client_scope(infra, client, n_workers: int, stats: Dict[str, float]) -> Iterator[Any]:
    """Use the caller's Dask client, or create and close one with ``distributed_infrastructure``."""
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
    size = chunk_size if chunk_size is not None else -(-n // workers)
    return infra.chunk_ranges(n, size)


# --------------------------------------------------------------------------- #
# Core single-source / single-pair kernels
# --------------------------------------------------------------------------- #

def bfs_single_source(graph: GraphData, source: Any) -> Dict[Any, int]:
    """Compute unweighted shortest-path hop distances from ``source`` to all reachable nodes."""
    require_graph(graph)
    if not graph.has_node(source):
        raise KeyError(f"Unknown source node: {source!r}")
    distances = {source: 0}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        next_dist = distances[current] + 1
        for neighbour in graph.adjacency[current]:
            if neighbour not in distances:
                distances[neighbour] = next_dist
                queue.append(neighbour)
    return distances


def shortest_path_single_pair(graph: GraphData, source: Any, target: Any) -> List[Any]:
    """Return a shortest unweighted path from ``source`` to ``target``, or ``[]`` if unreachable."""
    require_graph(graph)
    if not graph.has_node(source):
        raise KeyError(f"Unknown source node: {source!r}")
    if not graph.has_node(target):
        raise KeyError(f"Unknown target node: {target!r}")
    if source == target:
        return [source]
    parent = {source: None}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for neighbor in graph.adjacency[current]:
            if neighbor not in parent:
                parent[neighbor] = current
                if neighbor == target:
                    queue.clear()
                    break
                queue.append(neighbor)
    if target not in parent:
        return []
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return path


# --------------------------------------------------------------------------- #
# Sequential modes
# --------------------------------------------------------------------------- #

def bfs_sequential(graph: GraphData, sources: Optional[Iterable[Any]] = None) -> BFSResult:
    """Run BFS from each unique source in ``sources`` (or all nodes if ``None``) sequentially."""
    require_graph(graph)
    unique_sources = _prepare_sources(graph, sources)
    start = time.perf_counter()
    distances_by_source: Dict[Any, Dict[Any, int]] = {}
    visited_counts: Dict[Any, int] = {}
    for src in unique_sources:
        dist = bfs_single_source(graph, src)
        distances_by_source[src] = dist
        visited_counts[src] = len(dist)
    elapsed = time.perf_counter() - start
    return BFSResult(
        distances_by_source=distances_by_source,
        visited_counts=visited_counts,
        num_nodes=graph.num_nodes,
        num_sources=len(unique_sources),
        mode="sequential",
        num_processes=1,
        execution_time_seconds=elapsed,
    )


def shortest_path_sequential(graph: GraphData, pairs: Iterable[Tuple[Any, Any]]) -> ShortestPathResult:
    """Compute shortest paths for each unique ``(source, target)`` pair sequentially."""
    require_graph(graph)
    unique_pairs = _prepare_pairs(pairs)
    start = time.perf_counter()
    paths: Dict[Tuple[Any, Any], List[Any]] = {}
    distances: Dict[Tuple[Any, Any], int] = {}
    for src, dst in unique_pairs:
        path = shortest_path_single_pair(graph, src, dst)
        paths[(src, dst)] = path
        distances[(src, dst)] = len(path) - 1 if path else -1
    elapsed = time.perf_counter() - start
    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=len(unique_pairs),
        mode="sequential",
        num_processes=1,
        execution_time_seconds=elapsed,
    )


# --------------------------------------------------------------------------- #
# Worker entry points (module-level so they pickle cleanly under spawn/Dask)
# --------------------------------------------------------------------------- #

def _init_worker(graph: GraphData) -> None:
    global _WORKER_GRAPH
    _WORKER_GRAPH = graph


def _bfs_chunk_task(chunk_sources: List[Any]) -> Tuple[Dict[Any, Dict[Any, int]], Dict[Any, int], float]:
    t = time.perf_counter()
    out_dist = {}
    out_counts = {}
    for src in chunk_sources:
        dist = bfs_single_source(_WORKER_GRAPH, src)
        out_dist[src] = dist
        out_counts[src] = len(dist)
    return out_dist, out_counts, task_seconds(t)


def _sp_chunk_task(chunk_pairs: List[Tuple[Any, Any]]) -> Tuple[Dict[Tuple[Any, Any], List[Any]], Dict[Tuple[Any, Any], int], float]:
    t = time.perf_counter()
    out_paths = {}
    out_dists = {}
    for src, dst in chunk_pairs:
        path = shortest_path_single_pair(_WORKER_GRAPH, src, dst)
        out_paths[(src, dst)] = path
        out_dists[(src, dst)] = len(path) - 1 if path else -1
    return out_paths, out_dists, task_seconds(t)


def _dask_bfs_chunk(graph: GraphData, chunk_sources: List[Any]) -> Tuple[Dict[Any, Dict[Any, int]], Dict[Any, int], float]:
    t = time.perf_counter()
    out_dist = {}
    out_counts = {}
    for src in chunk_sources:
        dist = bfs_single_source(graph, src)
        out_dist[src] = dist
        out_counts[src] = len(dist)
    return out_dist, out_counts, task_seconds(t)


def _dask_sp_chunk(graph: GraphData, chunk_pairs: List[Tuple[Any, Any]]) -> Tuple[Dict[Tuple[Any, Any], List[Any]], Dict[Tuple[Any, Any], int], float]:
    t = time.perf_counter()
    out_paths = {}
    out_dists = {}
    for src, dst in chunk_pairs:
        path = shortest_path_single_pair(graph, src, dst)
        out_paths[(src, dst)] = path
        out_dists[(src, dst)] = len(path) - 1 if path else -1
    return out_paths, out_dists, task_seconds(t)


# --------------------------------------------------------------------------- #
# Multiprocessing modes
# --------------------------------------------------------------------------- #

def bfs_multiprocessing(
    graph: GraphData,
    sources: Optional[Iterable[Any]] = None,
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
    pool: Any = None,
) -> BFSResult:
    """
    Run multi-source BFS using a ``spawn`` multiprocessing pool.

    ``sources`` are deduplicated preserving order. If a pre-warmed ``pool`` is
    supplied by the caller, it must have been initialized with
    ``initializer=_init_worker, initargs=(graph,)``; it is not closed on return.
    """
    require_graph(graph)
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)

    start = time.perf_counter()
    unique_sources = _prepare_sources(graph, sources)
    n_sources = len(unique_sources)
    ranges = make_ranges(n_sources, num_processes, chunk_size)
    if not ranges:
        return BFSResult(
            distances_by_source={},
            visited_counts={},
            num_nodes=graph.num_nodes,
            num_sources=0,
            mode="multiprocessing",
            num_processes=num_processes,
            execution_time_seconds=time.perf_counter() - start,
            chunk_size=chunk_size,
            num_chunks=0,
        )

    chunks = [unique_sources[s:e] for s, e in ranges]
    measured: Dict[str, float] = {"parent_prep_seconds": time.perf_counter() - start}
    workers = min(num_processes, len(chunks))

    with pool_scope(workers, initializer=_init_worker, initargs=(graph,), stats=measured, pool=pool) as active_pool:
        t = time.perf_counter()
        results = active_pool.map(_bfs_chunk_task, chunks, chunksize=1)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

    t_merge = time.perf_counter()
    distances_by_source: Dict[Any, Dict[Any, int]] = {}
    visited_counts: Dict[Any, int] = {}
    for chunk_dist, chunk_counts, _ in results:
        distances_by_source.update(chunk_dist)
        visited_counts.update(chunk_counts)
    measured["merge_seconds"] = time.perf_counter() - t_merge

    elapsed = time.perf_counter() - start
    task_times = [r[2] for r in results]
    overhead = _build_overhead(
        measured=measured,
        task_times=task_times,
        workers=workers,
        elapsed=elapsed,
        graph=graph,
        chunks=chunks,
        results=results,
        measure_overhead=measure_overhead,
        is_dask=False,
    )

    return BFSResult(
        distances_by_source=distances_by_source,
        visited_counts=visited_counts,
        num_nodes=graph.num_nodes,
        num_sources=n_sources,
        mode="multiprocessing",
        num_processes=num_processes,
        execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else (ranges[0][1] - ranges[0][0]),
        num_chunks=len(ranges),
        overhead=overhead,
        task_records=make_task_records(task_times),
    )


def shortest_path_multiprocessing(
    graph: GraphData,
    pairs: Iterable[Tuple[Any, Any]],
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
    pool: Any = None,
) -> ShortestPathResult:
    """
    Run multi-pair shortest path using a ``spawn`` multiprocessing pool.

    ``pairs`` are deduplicated preserving order. If a pre-warmed ``pool`` is
    supplied by the caller, it must have been initialized with
    ``initializer=_init_worker, initargs=(graph,)``; it is not closed on return.
    """
    require_graph(graph)
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)

    start = time.perf_counter()
    unique_pairs = _prepare_pairs(pairs)
    n_pairs = len(unique_pairs)
    ranges = make_ranges(n_pairs, num_processes, chunk_size)
    if not ranges:
        return ShortestPathResult(
            paths={},
            distances={},
            num_nodes=graph.num_nodes,
            num_pairs=0,
            mode="multiprocessing",
            num_processes=num_processes,
            execution_time_seconds=time.perf_counter() - start,
            chunk_size=chunk_size,
            num_chunks=0,
        )

    chunks = [unique_pairs[s:e] for s, e in ranges]
    measured: Dict[str, float] = {"parent_prep_seconds": time.perf_counter() - start}
    workers = min(num_processes, len(chunks))

    with pool_scope(workers, initializer=_init_worker, initargs=(graph,), stats=measured, pool=pool) as active_pool:
        t = time.perf_counter()
        results = active_pool.map(_sp_chunk_task, chunks, chunksize=1)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

    t_merge = time.perf_counter()
    paths: Dict[Tuple[Any, Any], List[Any]] = {}
    distances: Dict[Tuple[Any, Any], int] = {}
    for chunk_paths, chunk_dists, _ in results:
        paths.update(chunk_paths)
        distances.update(chunk_dists)
    measured["merge_seconds"] = time.perf_counter() - t_merge

    elapsed = time.perf_counter() - start
    task_times = [r[2] for r in results]
    overhead = _build_overhead(
        measured=measured,
        task_times=task_times,
        workers=workers,
        elapsed=elapsed,
        graph=graph,
        chunks=chunks,
        results=results,
        measure_overhead=measure_overhead,
        is_dask=False,
    )

    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=n_pairs,
        mode="multiprocessing",
        num_processes=num_processes,
        execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else (ranges[0][1] - ranges[0][0]),
        num_chunks=len(ranges),
        overhead=overhead,
        task_records=make_task_records(task_times),
    )


# --------------------------------------------------------------------------- #
# Dask (distributed) modes
# --------------------------------------------------------------------------- #

def bfs_dask(
    graph: GraphData,
    sources: Optional[Iterable[Any]] = None,
    client: Any = None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
) -> BFSResult:
    """
    Run multi-source BFS on a Dask cluster (mode ``"distributed"``).

    ``sources`` are deduplicated preserving order. The graph is broadcast once
    per call via ``client.scatter(..., broadcast=True)``.
    """
    require_graph(graph)
    _validate_dask_params(n_workers, chunk_size)
    unique_sources = _prepare_sources(graph, sources)
    n_sources = len(unique_sources)
    if n_sources == 0:
        return BFSResult(
            distances_by_source={},
            visited_counts={},
            num_nodes=graph.num_nodes,
            num_sources=0,
            mode="distributed",
            num_processes=n_workers,
            execution_time_seconds=0.0,
            chunk_size=chunk_size,
            num_chunks=0,
        )

    infra = _load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        ranges = _chunk_ranges(infra, n_sources, workers, chunk_size)
        chunks = [unique_sources[s:e] for s, e in ranges]
        measured["parent_prep_seconds"] = time.perf_counter() - start

        t = time.perf_counter()
        (graph_f,) = active.scatter([graph], broadcast=True, hash=False)
        measured["scatter_graph_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        futures = [
            infra.submit_task(active, _dask_bfs_chunk, graph_f, chunk)
            for chunk in chunks
        ]
        results = infra.gather_results(active, futures)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t
        del futures, graph_f

        t_merge = time.perf_counter()
        distances_by_source: Dict[Any, Dict[Any, int]] = {}
        visited_counts: Dict[Any, int] = {}
        for chunk_dist, chunk_counts, _ in results:
            distances_by_source.update(chunk_dist)
            visited_counts.update(chunk_counts)
        measured["merge_seconds"] = time.perf_counter() - t_merge

        elapsed = time.perf_counter() - start

    task_times = [r[2] for r in results]
    active_workers = min(workers, len(ranges))
    overhead = _build_overhead(
        measured=measured,
        task_times=task_times,
        workers=active_workers,
        elapsed=elapsed,
        graph=graph,
        chunks=chunks,
        results=results,
        measure_overhead=measure_overhead,
        is_dask=True,
    )

    return BFSResult(
        distances_by_source=distances_by_source,
        visited_counts=visited_counts,
        num_nodes=graph.num_nodes,
        num_sources=n_sources,
        mode="distributed",
        num_processes=workers,
        execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges),
        overhead=overhead,
        task_records=make_task_records(task_times),
    )


def shortest_path_dask(
    graph: GraphData,
    pairs: Iterable[Tuple[Any, Any]],
    client: Any = None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
) -> ShortestPathResult:
    """
    Run multi-pair shortest path on a Dask cluster (mode ``"distributed"``).

    ``pairs`` are deduplicated preserving order. The graph is broadcast once
    per call via ``client.scatter(..., broadcast=True)``.
    """
    require_graph(graph)
    _validate_dask_params(n_workers, chunk_size)
    unique_pairs = _prepare_pairs(pairs)
    n_pairs = len(unique_pairs)
    if n_pairs == 0:
        return ShortestPathResult(
            paths={},
            distances={},
            num_nodes=graph.num_nodes,
            num_pairs=0,
            mode="distributed",
            num_processes=n_workers,
            execution_time_seconds=0.0,
            chunk_size=chunk_size,
            num_chunks=0,
        )

    infra = _load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        ranges = _chunk_ranges(infra, n_pairs, workers, chunk_size)
        chunks = [unique_pairs[s:e] for s, e in ranges]
        measured["parent_prep_seconds"] = time.perf_counter() - start

        t = time.perf_counter()
        (graph_f,) = active.scatter([graph], broadcast=True, hash=False)
        measured["scatter_graph_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        futures = [
            infra.submit_task(active, _dask_sp_chunk, graph_f, chunk)
            for chunk in chunks
        ]
        results = infra.gather_results(active, futures)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t
        del futures, graph_f

        t_merge = time.perf_counter()
        paths: Dict[Tuple[Any, Any], List[Any]] = {}
        distances: Dict[Tuple[Any, Any], int] = {}
        for chunk_paths, chunk_dists, _ in results:
            paths.update(chunk_paths)
            distances.update(chunk_dists)
        measured["merge_seconds"] = time.perf_counter() - t_merge

        elapsed = time.perf_counter() - start

    task_times = [r[2] for r in results]
    active_workers = min(workers, len(ranges))
    overhead = _build_overhead(
        measured=measured,
        task_times=task_times,
        workers=active_workers,
        elapsed=elapsed,
        graph=graph,
        chunks=chunks,
        results=results,
        measure_overhead=measure_overhead,
        is_dask=True,
    )

    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=n_pairs,
        mode="distributed",
        num_processes=workers,
        execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges),
        overhead=overhead,
        task_records=make_task_records(task_times),
    )
