"""
degree_centrality.py
====================

Manual Degree Centrality (no NetworkX / graph library).

Graph convention: UNDIRECTED, unweighted (``relationship_strength`` is
ignored). One degree per node = number of distinct neighbours.

Formula (standard normalised undirected degree centrality)::

    DC(v) = degree(v) / (N - 1)

* isolated node            -> degree 0 -> DC = 0.0
* disconnected graph       -> formula unchanged (degree is a local property)
* N == 0 (empty graph)     -> empty result
* N == 1 (single node)     -> N - 1 == 0, so DC is defined as 0.0 (there is no
  other node to be connected to) instead of dividing by zero
Every value lies in [0, 1] because a simple graph (no self-loops, no
duplicate edges - guaranteed by data_loading) has degree <= N - 1.

Multiprocessing design
----------------------
Degree Centrality is embarrassingly parallel: each node's degree depends only
on its own adjacency list. The node list is split into contiguous chunks;
each task carries ONLY its chunk's adjacency lists (so every adjacency entry
is serialised and sent exactly once, never once per worker), the worker
returns the chunk's degrees, and the parent merges them by chunk offset.
There is no shared state, so no synchronisation beyond "wait for all chunks".

Honest caveat: the computation is O(N) and takes milliseconds, so on typical
graphs pickling/process-start overhead dominates and the multiprocessing
version is expected to be SLOWER than sequential. See the README/benchmark.
"""

from __future__ import annotations

import time
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ._parallel_utils import (
    make_ranges,
    make_task_records,
    pool_scope,
    pickle_cost,
    require_graph,
    task_seconds,
    validate_parallel_params,
)
from .data_loading import GraphData, NodeId


@dataclass
class DegreeCentralityResult:
    degree: Dict[NodeId, int]
    centrality: Dict[NodeId, float]
    num_nodes: int
    mode: str  # "sequential" | "multiprocessing"
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None   # effective chunk size (multiprocessing only)
    num_chunks: int = 1
    # Multiprocessing cost breakdown, grouped by how trustworthy each number is:
    #   "measured"  - wall-clock timers read directly during the run
    #   "estimated" - derived from measured values with a stated assumption
    overhead: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # One entry per executed task: {"worker": "pid-N", "seconds": s} (parallel modes; empty for sequential)
    task_records: List[Dict[str, Any]] = field(default_factory=list)

    def top(self, k: int = 10) -> List[Tuple[NodeId, float]]:
        """Top-k nodes by degree centrality as (node_id, centrality)."""
        return sorted(self.centrality.items(), key=lambda kv: kv[1], reverse=True)[:k]


def _normalization_denominator(num_nodes: int) -> int:
    return num_nodes - 1 if num_nodes > 1 else 0


def _centrality_from_degrees(degree: Dict[NodeId, int], n: int) -> Dict[NodeId, float]:
    denom = _normalization_denominator(n)
    return {node: (d / denom) if denom > 0 else 0.0 for node, d in degree.items()}


# --------------------------------------------------------------------------- #
# Sequential
# --------------------------------------------------------------------------- #

def degree_centrality_sequential(graph: GraphData) -> DegreeCentralityResult:
    """Degree centrality for every node, in a single process."""
    require_graph(graph)
    start = time.perf_counter()
    n = graph.num_nodes
    degree = {node: len(graph.adjacency[node]) for node in graph.node_ids}
    centrality = _centrality_from_degrees(degree, n)
    return DegreeCentralityResult(
        degree=degree, centrality=centrality, num_nodes=n, mode="sequential",
        num_processes=1, execution_time_seconds=time.perf_counter() - start,
    )


# --------------------------------------------------------------------------- #
# Multiprocessing
# --------------------------------------------------------------------------- #

def _degree_task(task: Tuple[int, List[List[NodeId]]]) -> Tuple[int, "array[int]", float]:
    """Worker: degrees of one chunk. Module-level so it pickles under spawn."""
    start_index, adjacency_lists = task
    t = time.perf_counter()
    degrees = array("q", map(len, adjacency_lists))
    return start_index, degrees, task_seconds(t)


def degree_centrality_multiprocessing(
    graph: GraphData,
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
    pool=None,
) -> DegreeCentralityResult:
    """
    Degree centrality using a ``spawn`` multiprocessing Pool.

    Parameters
    ----------
    num_processes : positive int, number of worker processes.
    chunk_size    : positive int or None. Number of nodes per task. ``None``
                    -> one near-equal chunk per process.
    measure_overhead : also serialise the real task/result payloads once
                    (outside the timed region) to report their size and
                    pickling time in ``result.overhead``.

    pool          : optional existing ``multiprocessing`` Pool owned by the CALLER (Warm Run).
                    It is used as-is and never closed here, and ``execution_time_seconds``
                    then excludes pool creation/shutdown. ``None`` (default) -> this function
                    creates and closes its own pool and the time includes both (legacy behaviour).

    Invalid parameters raise ``TypeError``/``ValueError`` (never silently
    corrected). Call from inside ``if __name__ == "__main__":`` on Windows.
    """
    require_graph(graph)
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)
    start = time.perf_counter()

    n = graph.num_nodes
    ranges = make_ranges(n, num_processes, chunk_size)
    if not ranges:  # empty graph: nothing to distribute, no pool needed
        return DegreeCentralityResult(
            degree={}, centrality={}, num_nodes=0, mode="multiprocessing",
            num_processes=num_processes, execution_time_seconds=time.perf_counter() - start,
            chunk_size=chunk_size, num_chunks=0,
        )

    measured: Dict[str, float] = {}
    nodes = graph.node_ids
    adjacency = graph.adjacency

    t = time.perf_counter()
    tasks = [(s, [adjacency[node] for node in nodes[s:e]]) for s, e in ranges]
    measured["parent_prep_seconds"] = time.perf_counter() - t

    workers = min(num_processes, len(ranges))
    degrees = array("q", bytes(8 * n))
    with pool_scope(workers, stats=measured, pool=pool) as active_pool:
        t = time.perf_counter()
        results = active_pool.map(_degree_task, tasks, chunksize=1)  # blocks until ALL chunks are done
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

    t = time.perf_counter()
    for s, chunk_degrees, _ in results:  # merge by chunk offset (order-independent)
        degrees[s:s + len(chunk_degrees)] = chunk_degrees
    degree = dict(zip(nodes, degrees))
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
            # The single dispatch's wall time minus the best possible compute time on `workers`
            # workers. Includes worker boot wait (spawn is asynchronous), pickling, pipe transfer,
            # unpickling, scheduling and load imbalance.
            "first_dispatch_non_compute_seconds": max(0.0, measured["dispatch_wall_seconds"] - critical),
        },
    }
    if measure_overhead:  # outside the timed region
        size, secs = pickle_cost(tasks, repeats=1)
        rsize, rsecs = pickle_cost([(s, d, c) for s, d, c in results], repeats=1)
        measured["task_payload_bytes_total"] = size
        measured["task_pickle_seconds_total"] = secs
        measured["result_payload_bytes_total"] = rsize
        measured["result_pickle_seconds_total"] = rsecs

    return DegreeCentralityResult(
        degree=degree, centrality=centrality, num_nodes=n, mode="multiprocessing",
        num_processes=num_processes, execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges), overhead=overhead, task_records=make_task_records(task_times),
    )
