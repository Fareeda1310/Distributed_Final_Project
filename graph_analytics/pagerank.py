"""
pagerank.py
===========

Manual standard (unweighted) PageRank - no NetworkX / graph library.

Graph convention: UNDIRECTED. Every undirected edge {u, v} is two reciprocal
transitions (u -> v and v -> u). A random surfer at u follows one of u's
``degree(u)`` edges uniformly, so u passes ``PR(u) / degree(u)`` to each
neighbour. ``relationship_strength`` is NOT used.

Formula, for damping ``d`` and ``N`` nodes::

    PR_new(v) = (1 - d)/N  +  d * ( D/N  +  sum_{u in neighbours(v)} PR_old(u)/degree(u) )

where ``D = sum of PR_old(u) over dangling nodes``. Scores start at 1/N and
are iterated until the L1 change ``sum_v |PR_new(v) - PR_old(v)|`` is
``< tolerance`` (converged) or ``max_iterations`` is reached.

Dangling nodes
--------------
A dangling node has no outgoing edge. In an undirected graph out-degree equals
degree, so dangling == isolated (degree 0). Its mass would otherwise vanish, so
each iteration the total dangling mass D is spread uniformly over ALL N nodes
(the ``D/N`` term). Total score therefore stays 1 (up to float rounding).

Edge cases: empty graph -> empty result (converged, 0 iterations); single
node -> score 1.0; disconnected graphs / several components work unchanged
(teleportation + dangling redistribution couple the components).

Implementation
--------------
Both modes use the SAME numeric kernel (:func:`_rank_range`) on a compact
index-based CSR copy of the graph (``GraphData.to_csr()``), so the
sequential/multiprocessing comparison measures parallelism rather than
different data structures, and results are bit-for-bit identical (each node's
neighbour sum is always accumulated in the same order).

Per iteration the parent computes the contribution vector
``contrib[u] = PR_old(u) / degree(u)`` (zero for dangling nodes) and the
constant ``base`` term; a worker then only needs to sum ``contrib`` over its
nodes' neighbours.

Multiprocessing design and synchronisation
------------------------------------------
* One ``spawn`` Pool lives for the whole run. The graph (two compact typed
  arrays) is sent to each worker ONCE via the pool initializer.
* Per iteration the parent sends each task ``(start, end, contrib, base, d)``.
  ``contrib`` is a typed ``array('d')`` that pickles as raw bytes (8 bytes per
  node), instead of the previous design that pickled a ``{node: float}`` dict
  into every task. Workers only READ it and return a ``array('d')`` for their
  own index range - no shared mutable state, so no races.
* ``pool.map`` blocks until every chunk of iteration t has returned; the
  parent merges the chunks into the new score vector, tests convergence, and
  only then builds iteration t+1's ``contrib``. Hence every worker in an
  iteration sees the same previous-iteration scores, and iteration t+1 cannot
  start before iteration t is fully aggregated.
* Remaining cost: the contribution vector is still pickled once per task per
  iteration (tasks x 8N bytes). Shared memory could remove that, but adds
  lifetime/cleanup complexity that is not justified at this graph size, so
  it is deliberately not used. The cost is measured and reported.
"""

from __future__ import annotations

import time
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ._parallel_utils import (
    make_ranges,
    managed_pool,
    pickle_cost,
    require_finite_number,
    require_positive_int,
    validate_parallel_params,
)
from .data_loading import GraphData, NodeId


@dataclass
class PageRankResult:
    scores: Dict[NodeId, float]
    num_nodes: int
    damping: float
    max_iterations: int
    tolerance: float
    iterations_run: int
    converged: bool
    final_diff: float
    mode: str  # "sequential" | "multiprocessing"
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None   # effective chunk size (multiprocessing only)
    num_chunks: int = 1
    # See DegreeCentralityResult.overhead: groups "measured" / "estimated".
    overhead: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def scores_sum(self) -> float:
        return sum(self.scores.values())

    def top(self, k: int = 10) -> List[Tuple[NodeId, float]]:
        return sorted(self.scores.items(), key=lambda kv: kv[1], reverse=True)[:k]

    def validate(self, sum_tolerance: float = 1e-6) -> Dict[str, bool]:
        """Sanity checks: all scores finite and >= 0, and total ~ 1 (non-empty graph)."""
        finite_and_nonneg = all(s == s and abs(s) != float("inf") and s >= 0.0
                                for s in self.scores.values())
        sums_to_one = abs(self.scores_sum - 1.0) < sum_tolerance if self.num_nodes > 0 else True
        return {"finite_and_nonnegative": finite_and_nonneg, "sums_to_approximately_one": sums_to_one}


# --------------------------------------------------------------------------- #
# Parameter validation
# --------------------------------------------------------------------------- #

def _validate_pagerank_params(damping, max_iterations, tolerance) -> Tuple[float, int, float]:
    damping = require_finite_number("damping", damping)
    if not 0.0 <= damping < 1.0:
        raise ValueError(f"damping must satisfy 0 <= damping < 1, got {damping}")
    max_iterations = require_positive_int("max_iterations", max_iterations)
    tolerance = require_finite_number("tolerance", tolerance)
    if tolerance <= 0.0:
        raise ValueError(f"tolerance must be a finite positive number, got {tolerance}")
    return damping, max_iterations, tolerance


# --------------------------------------------------------------------------- #
# Shared numeric kernel (used by BOTH modes)
# --------------------------------------------------------------------------- #

def _rank_range(start: int, end: int, offsets, neighbors, contrib, base: float, damping: float) -> "array[float]":
    """New scores for node indices ``[start, end)``: ``base + d * sum(contrib[nbrs])``."""
    out = array("d")
    append = out.append
    for v in range(start, end):
        incoming = 0.0
        for u in neighbors[offsets[v]:offsets[v + 1]]:
            incoming += contrib[u]
        append(base + damping * incoming)
    return out


def _prepare_iteration(scores, inv_degree, dangling, n: int, damping: float):
    """``contrib`` vector and constant ``base`` term from the previous scores."""
    dangling_mass = sum(scores[i] for i in dangling)
    base = (1.0 - damping) / n + damping * dangling_mass / n
    contrib = array("d", map(float.__mul__, scores, inv_degree))
    return contrib, base


def _setup(graph: GraphData):
    csr = graph.to_csr()
    n = csr.num_nodes
    off = csr.offsets
    degrees = [off[i + 1] - off[i] for i in range(n)]
    inv_degree = array("d", (1.0 / d if d else 0.0 for d in degrees))
    dangling = [i for i, d in enumerate(degrees) if d == 0]
    return csr, inv_degree, dangling


def _empty_result(mode: str, damping, max_iterations, tolerance, num_processes, start) -> PageRankResult:
    return PageRankResult(
        scores={}, num_nodes=0, damping=damping, max_iterations=max_iterations, tolerance=tolerance,
        iterations_run=0, converged=True, final_diff=0.0, mode=mode, num_processes=num_processes,
        execution_time_seconds=time.perf_counter() - start, num_chunks=0,
    )


# --------------------------------------------------------------------------- #
# Sequential
# --------------------------------------------------------------------------- #

def pagerank_sequential(
    graph: GraphData,
    damping: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> PageRankResult:
    """Standard PageRank in a single process."""
    damping, max_iterations, tolerance = _validate_pagerank_params(damping, max_iterations, tolerance)
    start = time.perf_counter()
    n = graph.num_nodes
    if n == 0:
        return _empty_result("sequential", damping, max_iterations, tolerance, 1, start)

    csr, inv_degree, dangling = _setup(graph)
    scores = array("d", [1.0 / n]) * n
    iterations_run, converged, final_diff = 0, False, float("inf")

    for iteration in range(1, max_iterations + 1):
        contrib, base = _prepare_iteration(scores, inv_degree, dangling, n, damping)
        new_scores = _rank_range(0, n, csr.offsets, csr.neighbors, contrib, base, damping)
        final_diff = sum(abs(a - b) for a, b in zip(new_scores, scores))
        scores = new_scores
        iterations_run = iteration
        if final_diff < tolerance:
            converged = True
            break

    return PageRankResult(
        scores=dict(zip(csr.node_ids, scores)), num_nodes=n, damping=damping,
        max_iterations=max_iterations, tolerance=tolerance, iterations_run=iterations_run,
        converged=converged, final_diff=final_diff, mode="sequential", num_processes=1,
        execution_time_seconds=time.perf_counter() - start,
    )


# --------------------------------------------------------------------------- #
# Multiprocessing
# --------------------------------------------------------------------------- #

_W_OFFSETS = None    # per-worker globals, set once by the pool initializer
_W_NEIGHBORS = None


def _init_worker(offsets, neighbors) -> None:
    global _W_OFFSETS, _W_NEIGHBORS
    _W_OFFSETS, _W_NEIGHBORS = offsets, neighbors


def _pagerank_task(task):
    """Worker: new scores for one index range, from the given (read-only) contrib vector."""
    start, end, contrib, base, damping = task
    t = time.perf_counter()
    out = _rank_range(start, end, _W_OFFSETS, _W_NEIGHBORS, contrib, base, damping)
    return start, out, time.perf_counter() - t


def pagerank_multiprocessing(
    graph: GraphData,
    damping: float = 0.85,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
    measure_overhead: bool = False,
) -> PageRankResult:
    """
    Standard PageRank with a per-iteration synchronised ``spawn`` Pool
    (design and synchronisation argument in the module docstring).

    ``num_processes``: positive int. ``chunk_size``: positive int or None
    (None -> one near-equal chunk of nodes per process). ``measure_overhead``
    additionally pickles one real iteration payload (outside the timed region)
    to report payload size / pickling time. Invalid parameters raise
    ``TypeError``/``ValueError``. Call from inside ``if __name__ == "__main__":``
    on Windows.
    """
    damping, max_iterations, tolerance = _validate_pagerank_params(damping, max_iterations, tolerance)
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)
    start = time.perf_counter()
    n = graph.num_nodes
    if n == 0:
        return _empty_result("multiprocessing", damping, max_iterations, tolerance, num_processes, start)

    measured: Dict[str, float] = {}
    t = time.perf_counter()
    csr, inv_degree, dangling = _setup(graph)
    measured["csr_build_seconds"] = time.perf_counter() - t

    ranges = make_ranges(n, num_processes, chunk_size)
    workers = min(num_processes, len(ranges))
    scores = array("d", [1.0 / n]) * n
    iterations_run, converged, final_diff = 0, False, float("inf")

    prep = dispatch = merge = compute_sum = 0.0
    first_dispatch = first_non_compute = steady_non_compute = 0.0
    last_tasks: List[Any] = []
    last_results: List[Any] = []

    with managed_pool(workers, _init_worker, (csr.offsets, csr.neighbors), stats=measured) as pool:
        for iteration in range(1, max_iterations + 1):
            t0 = time.perf_counter()
            contrib, base = _prepare_iteration(scores, inv_degree, dangling, n, damping)
            tasks = [(s, e, contrib, base, damping) for s, e in ranges]
            t1 = time.perf_counter()

            # Barrier: returns only when EVERY chunk of this iteration is done.
            results = pool.map(_pagerank_task, tasks, chunksize=1)
            t2 = time.perf_counter()

            new_scores = array("d", bytes(8 * n))
            for s, out, _ in results:
                new_scores[s:s + len(out)] = out
            final_diff = sum(abs(a - b) for a, b in zip(new_scores, scores))
            scores = new_scores
            t3 = time.perf_counter()

            task_times = [r[2] for r in results]
            critical = max(max(task_times), sum(task_times) / workers)
            prep += t1 - t0
            dispatch += t2 - t1
            merge += t3 - t2
            compute_sum += sum(task_times)
            non_compute = max(0.0, (t2 - t1) - critical)
            if iteration == 1:   # also waits for the workers to finish booting (spawn is asynchronous)
                first_dispatch, first_non_compute = t2 - t1, non_compute
            else:
                steady_non_compute += non_compute
            last_tasks, last_results = tasks, results

            iterations_run = iteration
            if final_diff < tolerance:
                converged = True
                break

    elapsed = time.perf_counter() - start
    result_scores = dict(zip(csr.node_ids, scores))

    measured.update({
        "parent_prep_seconds": prep,                    # contrib vector + task building (serial part)
        "dispatch_wall_seconds": dispatch,              # sum of pool.map wall times
        "first_dispatch_wall_seconds": first_dispatch,  # iteration 1 only (includes worker boot wait)
        "merge_seconds": merge,                         # merge chunks + convergence test (serial part)
        "worker_compute_seconds_sum": compute_sum,      # kernel time measured inside workers
    })
    overhead: Dict[str, Dict[str, float]] = {
        "measured": measured,
        "estimated": {
            # Per iteration: pool.map wall time minus the best-case compute time on `workers`
            # workers (max(slowest task, total/workers)). The remainder is pickling, pipe transfer,
            # unpickling, scheduling and load imbalance - an UPPER bound on communication.
            # Iteration 1 is reported separately because it also waits for worker processes to
            # finish booting (interpreter start, imports, initializer).
            "first_dispatch_non_compute_seconds": first_non_compute,
            "steady_state_non_compute_seconds": steady_non_compute,   # iterations 2..k
        },
    }
    if measure_overhead:  # outside the timed region; one real iteration's payloads
        init_size, init_secs = pickle_cost((csr.offsets, csr.neighbors), repeats=1)
        task_size, task_secs = pickle_cost(last_tasks[0], repeats=1)
        res_size, res_secs = pickle_cost(last_results[0], repeats=1)
        measured.update({
            "init_payload_bytes_per_worker": init_size,
            "init_pickle_seconds_per_worker": init_secs,
            "task_payload_bytes": task_size,
            "task_pickle_seconds": task_secs,
            "result_payload_bytes": res_size,
            "result_pickle_seconds": res_secs,
        })
        # ESTIMATE: parent-side pickling only, extrapolated from the single sample above.
        overhead["estimated"]["serialization_seconds_total"] = (
            init_secs * workers
            + iterations_run * len(ranges) * (task_secs + res_secs)
        )

    return PageRankResult(
        scores=result_scores, num_nodes=n, damping=damping, max_iterations=max_iterations,
        tolerance=tolerance, iterations_run=iterations_run, converged=converged,
        final_diff=final_diff, mode="multiprocessing", num_processes=num_processes,
        execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges), overhead=overhead,
    )
