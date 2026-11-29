"""
benchmark.py
============

Sequential vs Multiprocessing vs Dask benchmark for Degree Centrality and PageRank.

Run from the project root (see graph_analytics/README.md for more examples)::

    python -m graph_analytics.benchmarks.benchmark
    python -m graph_analytics.benchmarks.benchmark --sizes 5000 10000 20000 --processes 1 2 4 --chunk-sizes auto 2500
    python -m graph_analytics.benchmarks.benchmark --no-dask          # Sequential vs Multiprocessing only

Per configuration it reports: nodes, edges, processes, chunk size, sequential
time, multiprocessing time, speedup (= T_seq / T_par), parallel efficiency
(= speedup / processes), max absolute output difference and a PASS/FAIL
correctness status. Times are the MEDIAN of ``--repeats`` runs; every
multiprocessing run includes pool start-up and shutdown (an end-to-end cost).

Dask (on by default; ``--no-dask`` skips it): for every process count P a local
Dask cluster with P workers is created with Member 5's ``create_cluster`` and
reused for all runs; the same columns are added with a ``dask_`` prefix
(``dask_time_s``, ``dask_speedup``, ``dask_efficiency``, ``dask_max_abs_diff``,
``dask_correct``). Dask times are measured on an ALREADY RUNNING cluster (after
an untimed warm-up that makes the workers import the package), so they do NOT
include cluster start-up/shutdown - unlike the multiprocessing times, which
include pool start-up. The one-off cluster cost is reported separately in the
"DASK CLUSTER START-UP" table; add it to the Dask time for an end-to-end
comparison with multiprocessing. ``--dask-workers`` overrides the worker counts
(default: same as ``--processes``).

Graph sizes / densities come from the real dataset only:
* ``--sizes``          induced subgraph on the first N nodes (+ the edges among them)
* ``--edge-fractions`` deterministic (seeded) random subset of the edges; this
                       lowers density and may create isolated/dangling nodes.

Honesty about overhead - every overhead number is tagged:
  [M] measured   : a timer read directly during the run
  [E] estimated  : computed from measured values with a stated assumption
  [D] derived    : arithmetic on whole-run times (e.g. T_par - T_seq/P)
Total wall time is never reported as "communication time".
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import _parallel_utils as pu
from ..data_loading import GraphData, build_graph_from_edges, load_graph
from ..degree_centrality import degree_centrality_multiprocessing, degree_centrality_sequential
from ..dask_analytics import degree_centrality_dask, load_infrastructure, pagerank_dask
from ..pagerank import (
    _init_worker as _pagerank_init_worker,
    pagerank_multiprocessing,
    pagerank_sequential,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "data" / "financial_analytics_dataset"

DC_TOLERANCE = 1e-12   # max |sequential - multiprocessing| allowed for PASS
PR_TOLERANCE = 1e-9


# --------------------------------------------------------------------------- #
# Graph variants
# --------------------------------------------------------------------------- #

def edge_list(graph: GraphData) -> List[Tuple[Any, Any, float]]:
    """Unique undirected edges as (u, v, weight) in deterministic order."""
    index = {n: i for i, n in enumerate(graph.node_ids)}
    return [(u, v, graph.edge_weights[frozenset((u, v))])
            for u in graph.node_ids for v in graph.adjacency[u] if index[u] < index[v]]


def induced_subgraph(graph: GraphData, num_nodes: int) -> GraphData:
    """First ``num_nodes`` nodes (nodes-file order) and the edges among them."""
    if num_nodes >= graph.num_nodes:
        return graph
    keep = graph.node_ids[:num_nodes]
    kept = set(keep)
    return build_graph_from_edges(keep, [e for e in edge_list(graph) if e[0] in kept and e[1] in kept])


def subsample_edges(graph: GraphData, fraction: float, seed: int = 42) -> GraphData:
    """Keep a seeded random ``fraction`` of the edges (all nodes kept)."""
    if fraction >= 1.0:
        return graph
    import random
    edges = edge_list(graph)
    chosen = random.Random(seed).sample(edges, int(round(len(edges) * fraction)))
    return build_graph_from_edges(graph.node_ids, chosen)


# --------------------------------------------------------------------------- #
# Core measurement
# --------------------------------------------------------------------------- #

def _distinct_chunk_sizes(n: int, p: int, chunk_sizes: Sequence[Optional[int]]) -> List[Optional[int]]:
    """Drop configurations whose EFFECTIVE chunk size repeats (e.g. 'auto' == 2500 for n=5000, P=2)."""
    seen, out = set(), []
    for c in chunk_sizes:
        effective = c if c is not None else -(-max(n, 1) // p)
        if min(effective, max(n, 1)) not in seen:
            seen.add(min(effective, max(n, 1)))
            out.append(c)
    return out


def _median_time(fn, repeats: int):
    times, last = [], None
    for _ in range(repeats):
        last = fn()
        times.append(last.execution_time_seconds)
    return statistics.median(times), last


def _row_common(algorithm: str, label: str, graph: GraphData, processes: int, result, t_seq: float, t_par: float,
                max_diff: float, tolerance: float, extra_ok: bool = True) -> Dict[str, Any]:
    speedup = t_seq / t_par if t_par > 0 else float("nan")
    return {
        "algorithm": algorithm, "graph": label,
        "nodes": graph.num_nodes, "edges": graph.num_edges,
        "processes": processes, "chunk_size": result.chunk_size, "chunks": result.num_chunks,
        "seq_time_s": t_seq, "mp_time_s": t_par,
        "speedup": speedup, "efficiency": speedup / processes,
        "max_abs_diff": max_diff,
        "correct": "PASS" if (max_diff <= tolerance and extra_ok) else "FAIL",
    }


def _overhead_row(algorithm: str, label: str, processes: int, chunk_size, result, t_seq: float, t_par: float) -> Dict[str, Any]:
    m = result.overhead.get("measured", {})
    e = result.overhead.get("estimated", {})
    serial = m.get("parent_prep_seconds", 0.0) + m.get("merge_seconds", 0.0)
    task_bytes = m.get("task_payload_bytes", m.get("task_payload_bytes_total"))
    return {
        "algorithm": algorithm, "graph": label, "processes": processes, "chunk_size": result.chunk_size,
        "pool_create_s[M]": m.get("pool_create_seconds"),
        "pool_shutdown_s[M]": m.get("pool_shutdown_seconds"),
        "dispatch_wall_s[M]": m.get("dispatch_wall_seconds"),
        "worker_compute_sum_s[M]": m.get("worker_compute_seconds_sum"),
        "parent_serial_s[M]": serial,
        "task_payload_bytes[M]": task_bytes,
        "first_dispatch_non_compute_s[E]": e.get("first_dispatch_non_compute_seconds"),
        "steady_non_compute_s[E]": e.get("steady_state_non_compute_seconds"),
        "pickle_total_s[E]": e.get("serialization_seconds_total", m.get("task_pickle_seconds_total")),
        "overhead_vs_ideal_s[D]": t_par - t_seq / processes,
    }


# --------------------------------------------------------------------------- #
# Dask helpers (Member 5's infrastructure is imported lazily, only when Dask is used)
# --------------------------------------------------------------------------- #

_WARMED_CLIENTS: set = set()


def _warm_up_dask(client, graph: GraphData) -> None:
    """Untimed: make every worker import ``graph_analytics`` once, so the first timed run is not an outlier."""
    key = getattr(client, "id", None) or id(client)   # Client.id is unique per client; id() is a fallback
    if key in _WARMED_CLIENTS:
        return
    tiny = induced_subgraph(graph, min(graph.num_nodes, 50))
    degree_centrality_dask(tiny, client=client, chunk_size=max(1, tiny.num_nodes // 8))
    pagerank_dask(tiny, client=client, max_iterations=2, chunk_size=max(1, tiny.num_nodes // 8))
    _WARMED_CLIENTS.add(key)


def _dask_fields(infra, workers: int, t_seq: float, t_dask: float, diff: float, tolerance: float,
                 extra_ok: bool = True) -> Dict[str, Any]:
    """Columns added to a comparison row for the Dask run (speedup/efficiency from Member 5's utils)."""
    return {
        "dask_workers": workers,
        "dask_time_s": t_dask,
        "dask_speedup": infra.speedup(t_seq, t_dask),
        "dask_efficiency": infra.efficiency(t_seq, t_dask, workers),
        "dask_max_abs_diff": diff,
        "dask_correct": "PASS" if (diff <= tolerance and extra_ok) else "FAIL",
    }


def _dask_overhead_row(algorithm: str, label: str, workers: int, result, t_seq: float, t_dask: float) -> Dict[str, Any]:
    m = result.overhead.get("measured", {})
    e = result.overhead.get("estimated", {})
    return {
        "algorithm": algorithm, "graph": label, "dask_workers": workers, "chunk_size": result.chunk_size,
        "scatter_s[M]": m.get("scatter_graph_seconds", 0.0) + m.get("scatter_contrib_seconds", 0.0) or None,
        "dispatch_wall_s[M]": m.get("dispatch_wall_seconds"),
        "worker_compute_sum_s[M]": m.get("worker_compute_seconds_sum"),
        "parent_serial_s[M]": m.get("parent_prep_seconds", 0.0) + m.get("merge_seconds", 0.0),
        "payload_bytes[M]": m.get("task_payload_bytes_total", m.get("contrib_payload_bytes")),
        "first_dispatch_non_compute_s[E]": e.get("first_dispatch_non_compute_seconds"),
        "steady_non_compute_s[E]": e.get("steady_state_non_compute_seconds"),
        "overhead_vs_ideal_s[D]": t_dask - t_seq / workers,
    }


def benchmark_degree_centrality(graph: GraphData, process_counts: Sequence[int] = (2, 4),
                                chunk_sizes: Sequence[Optional[int]] = (None,), repeats: int = 3,
                                label: str = "graph", dask_clients: Optional[Dict[int, Any]] = None,
                                dask_overhead_out: Optional[List[Dict[str, Any]]] = None
                                ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns ``(comparison_rows, overhead_rows)``.

    ``dask_clients`` maps a process count P to an active Dask client with P workers; for every P
    present, the Dask run is added to the row (``dask_*`` columns). Dask overhead rows are appended
    to ``dask_overhead_out`` when given. Existing columns are unchanged.
    """
    infra = load_infrastructure() if dask_clients else None
    t_seq, seq = _median_time(lambda: degree_centrality_sequential(graph), repeats)
    rows, over = [], []
    for p in process_counts:
        for c in _distinct_chunk_sizes(graph.num_nodes, p, chunk_sizes):
            t_par, par = _median_time(lambda: degree_centrality_multiprocessing(graph, p, c), repeats)
            diff = max((abs(seq.centrality[n] - par.centrality[n]) for n in graph.node_ids), default=0.0)
            rows.append(_row_common("degree_centrality", label, graph, p, par, t_seq, t_par, diff,
                                    DC_TOLERANCE, extra_ok=(seq.degree == par.degree)))
            if dask_clients and p in dask_clients:
                client = dask_clients[p]
                _warm_up_dask(client, graph)
                t_dask, dsk = _median_time(lambda: degree_centrality_dask(graph, client=client, chunk_size=c), repeats)
                ddiff = max((abs(seq.centrality[n] - dsk.centrality[n]) for n in graph.node_ids), default=0.0)
                rows[-1].update(_dask_fields(infra, p, t_seq, t_dask, ddiff, DC_TOLERANCE,
                                             extra_ok=(seq.degree == dsk.degree)))
                if dask_overhead_out is not None:
                    probe_d = degree_centrality_dask(graph, client=client, chunk_size=c, measure_overhead=True)
                    dask_overhead_out.append(_dask_overhead_row("degree_centrality", label, p, probe_d, t_seq, t_dask))
            probe = degree_centrality_multiprocessing(graph, p, c, measure_overhead=True)  # not timed
            over.append(_overhead_row("degree_centrality", label, p, c, probe, t_seq, t_par))
    return rows, over


def benchmark_pagerank(graph: GraphData, process_counts: Sequence[int] = (2, 4),
                       chunk_sizes: Sequence[Optional[int]] = (None,), repeats: int = 3,
                       damping: float = 0.85, max_iterations: int = 100, tolerance: float = 1e-6,
                       label: str = "graph", dask_clients: Optional[Dict[int, Any]] = None,
                       dask_overhead_out: Optional[List[Dict[str, Any]]] = None
                       ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Returns ``(comparison_rows, overhead_rows)``; Dask arguments as in :func:`benchmark_degree_centrality`."""
    infra = load_infrastructure() if dask_clients else None
    kw = dict(damping=damping, max_iterations=max_iterations, tolerance=tolerance)
    t_seq, seq = _median_time(lambda: pagerank_sequential(graph, **kw), repeats)
    rows, over = [], []
    for p in process_counts:
        for c in _distinct_chunk_sizes(graph.num_nodes, p, chunk_sizes):
            t_par, par = _median_time(lambda: pagerank_multiprocessing(graph, num_processes=p, chunk_size=c, **kw), repeats)
            diff = max((abs(seq.scores[n] - par.scores[n]) for n in graph.node_ids), default=0.0)
            row = _row_common("pagerank", label, graph, p, par, t_seq, t_par, diff, PR_TOLERANCE,
                              extra_ok=(seq.iterations_run == par.iterations_run))
            row["iterations"] = par.iterations_run
            rows.append(row)
            if dask_clients and p in dask_clients:
                client = dask_clients[p]
                _warm_up_dask(client, graph)
                t_dask, dsk = _median_time(lambda: pagerank_dask(graph, client=client, chunk_size=c, **kw), repeats)
                ddiff = max((abs(seq.scores[n] - dsk.scores[n]) for n in graph.node_ids), default=0.0)
                row.update(_dask_fields(infra, p, t_seq, t_dask, ddiff, PR_TOLERANCE,
                                        extra_ok=(seq.iterations_run == dsk.iterations_run)))
                if dask_overhead_out is not None:
                    probe_d = pagerank_dask(graph, client=client, chunk_size=c, measure_overhead=True, **kw)
                    dask_overhead_out.append(_dask_overhead_row("pagerank", label, p, probe_d, t_seq, t_dask))
            probe = pagerank_multiprocessing(graph, num_processes=p, chunk_size=c, measure_overhead=True, **kw)
            over.append(_overhead_row("pagerank", label, p, c, probe, t_seq, t_par))
    return rows, over


# --------------------------------------------------------------------------- #
# Communication / serialization study
# --------------------------------------------------------------------------- #

def serialization_study(graph: GraphData, processes: int = 2) -> List[Dict[str, Any]]:
    """
    Compares what the multiprocessing PageRank sends to workers with the
    earlier dict-based design. ALL numbers are [M] measured with
    ``pickle.dumps`` in the parent (size + CPU time). They exclude pipe
    transfer, unpickling and scheduling, so they are lower bounds.
    """
    import random
    from array import array
    n = graph.num_nodes
    rng = random.Random(0)
    values = [rng.random() / max(n, 1) for _ in range(n)]   # distinct floats, like real PageRank scores
    csr = graph.to_csr()
    scores_dict = dict(zip(graph.node_ids, values))
    contrib = array("d", values)
    degree_dict = {v: graph.degree(v) for v in graph.node_ids}
    items = [
        ("init: adjacency dict + degree dict (old design)", "once per worker", (graph.adjacency, degree_dict), processes),
        ("init: CSR arrays (current design)", "once per worker", (csr.offsets, csr.neighbors), processes),
        ("task: scores dict {node: float} (old design)", "per task, per iteration", scores_dict, processes),
        ("task: contrib array('d') (current design)", "per task, per iteration", contrib, processes),
        ("result: array('d') for 1/P of the nodes", "per task, per iteration", contrib[: max(1, n // processes)], processes),
    ]
    out = []
    for name, when, obj, copies in items:
        size, secs = pu.pickle_cost(obj)
        out.append({"payload": name, "sent": when, "bytes[M]": size, "pickle_s[M]": secs,
                    "copies(P tasks)": copies, "bytes_total[D]": size * copies})
    return out


def pool_lifecycle_cost(graph: GraphData, processes: int, repeats: int = 3) -> Dict[str, float]:
    """
    [M] Wall time of: create a spawn Pool of ``processes`` workers with the
    PageRank initializer payload (graph sent once per worker), run one trivial
    no-compute task per worker, close and join. This is the fixed cost every
    multiprocessing run pays before/after any real work.
    """
    csr = graph.to_csr()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        with pu.managed_pool(processes, _pagerank_init_worker, (csr.offsets, csr.neighbors)) as pool:
            pool.map(pu.noop, range(processes), chunksize=1)
        times.append(time.perf_counter() - t)
    return {"processes": processes, "pool_lifecycle_median_s[M]": statistics.median(times),
            "pool_lifecycle_min_s[M]": min(times)}


# --------------------------------------------------------------------------- #
# Printing
# --------------------------------------------------------------------------- #

def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
    return str(v)


def print_table(rows: List[Dict[str, Any]], title: str = "") -> None:
    if title:
        print(f"\n{title}")
    if not rows:
        print("(no rows)")
        return
    cols = list(dict.fromkeys(c for r in rows for c in r))
    cells = [[_fmt(r.get(c)) for c in cols] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    header = " | ".join(c.ljust(w) for c, w in zip(cols, widths))
    print(header)
    print("-" * len(header))
    for row in cells:
        print(" | ".join(v.ljust(w) for v, w in zip(row, widths)))


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    import csv
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _chunk_arg(text: str) -> Optional[int]:
    if text.lower() in ("auto", "none"):
        return None
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("chunk size must be a positive integer or 'auto'")
    return value


def _pos_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _fraction(text: str) -> float:
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError("edge fraction must be in (0, 1]")
    return value


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark Sequential vs Multiprocessing vs Dask (Degree Centrality, PageRank).")
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR),
                    help="folder with network_nodes.csv and network_edges.csv (default: data/financial_analytics_dataset)")
    ap.add_argument("--algorithms", nargs="+", choices=["degree", "pagerank"], default=["degree", "pagerank"])
    ap.add_argument("--sizes", nargs="+", type=_pos_int, default=None,
                    help="node counts for induced subgraphs (default: full graph only)")
    ap.add_argument("--edge-fractions", nargs="+", type=_fraction, default=[1.0],
                    help="fraction of edges to keep, e.g. 0.25 0.5 1.0 (default: 1.0)")
    ap.add_argument("--processes", nargs="+", type=_pos_int, default=[2, 4])
    ap.add_argument("--chunk-sizes", nargs="+", type=_chunk_arg, default=[None],
                    help="nodes per task; 'auto' = one chunk per process (default: auto)")
    ap.add_argument("--repeats", type=_pos_int, default=3, help="runs per configuration; median is reported")
    ap.add_argument("--seed", type=int, default=42, help="seed for edge subsampling")
    ap.add_argument("--no-dask", action="store_true", help="skip the Dask runs (Sequential vs Multiprocessing only)")
    ap.add_argument("--dask-workers", nargs="+", type=_pos_int, default=None,
                    help="Dask worker counts (default: same as --processes)")
    ap.add_argument("--skip-overhead", action="store_true", help="skip the overhead / serialization tables")
    ap.add_argument("--csv", default=None, help="also write the comparison table to this CSV file")
    args = ap.parse_args(argv)

    nodes_path = os.path.join(args.dataset_dir, "network_nodes.csv")
    edges_path = os.path.join(args.dataset_dir, "network_edges.csv")
    full, report = load_graph(nodes_path, edges_path)

    print("=" * 78)
    print("Graph Analytics benchmark - Sequential vs Multiprocessing vs Dask" if not args.no_dask
          else "Graph Analytics benchmark - Sequential vs Multiprocessing")
    print("=" * 78)
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    print(f"CPU cores visible (os.cpu_count): {os.cpu_count()}   start method: spawn")
    print(f"Dataset: {args.dataset_dir}")
    print(f"Loaded: {full.num_nodes} nodes, {full.num_edges} undirected edges "
          f"({report.edges_loaded} accepted of {report.edges_total_rows} rows)")
    print(f"Repeats per configuration: {args.repeats} (median reported)")
    if (os.cpu_count() or 1) < max(args.processes):
        print(f"NOTE: requested up to {max(args.processes)} processes but only {os.cpu_count()} core(s) are "
              f"visible, so no real parallel speedup is possible on this machine.")

    graphs: List[Tuple[str, GraphData]] = []
    for size in (args.sizes or [full.num_nodes]):
        base = induced_subgraph(full, size)
        for frac in args.edge_fractions:
            g = subsample_edges(base, frac, args.seed)
            graphs.append((f"n={g.num_nodes},edges={'all' if frac >= 1 else f'{frac:g}'}", g))

    comparison: List[Dict[str, Any]] = []
    overhead: List[Dict[str, Any]] = []
    dask_overhead: List[Dict[str, Any]] = []
    cluster_rows: List[Dict[str, Any]] = []
    clusters: List[Tuple[Any, Any]] = []   # (cluster, client) pairs to close at the end
    dask_clients: Dict[int, Any] = {}
    infra = None
    if not args.no_dask:
        try:
            infra = load_infrastructure()
        except ImportError as exc:
            print(f"\nNOTE: Dask benchmark skipped - {exc}")
    try:
        if infra is not None:
            for w in (args.dask_workers or args.processes):
                t = time.perf_counter()
                cluster, client = infra.create_cluster(n_workers=w)   # Member 5's cluster utilities
                create_s = time.perf_counter() - t
                clusters.append((cluster, client))
                dask_clients[w] = client
                cluster_rows.append({"dask_workers": w, "cluster_create_s[M]": create_s})
                print(f"Dask cluster with {w} worker(s) started in {create_s:.2f}s", flush=True)

        for label, g in graphs:
            print(f"\n>>> benchmarking {label}: {g.num_nodes} nodes, {g.num_edges} edges ...", flush=True)
            if "degree" in args.algorithms:
                r, o = benchmark_degree_centrality(g, args.processes, args.chunk_sizes, args.repeats, label,
                                                   dask_clients=dask_clients, dask_overhead_out=dask_overhead)
                comparison += r
                overhead += o
            if "pagerank" in args.algorithms:
                r, o = benchmark_pagerank(g, args.processes, args.chunk_sizes, args.repeats, label=label,
                                          dask_clients=dask_clients, dask_overhead_out=dask_overhead)
                comparison += r
                overhead += o
    finally:
        for (cluster, client), row in zip(clusters, cluster_rows):
            t = time.perf_counter()
            infra.close_cluster(cluster, client)
            row["cluster_close_s[M]"] = time.perf_counter() - t

    print_table(comparison, "RESULTS  (speedup = seq/mp; efficiency = speedup/processes; correct = PASS if outputs match; "
                            "dask_* = same metrics for Dask on a warm cluster)")
    faster = sum(1 for r in comparison if r["speedup"] > 1.0)
    failed = sum(1 for r in comparison if r["correct"] != "PASS")
    print(f"\nSummary: multiprocessing was faster than sequential in {faster} of {len(comparison)} configurations "
          f"(speedup < 1 means it was SLOWER). Correctness failures: {failed}.")
    dask_rows = [r for r in comparison if "dask_time_s" in r]
    if dask_rows:
        d_faster = sum(1 for r in dask_rows if r["dask_speedup"] > 1.0)
        d_vs_mp = sum(1 for r in dask_rows if r["dask_time_s"] < r["mp_time_s"])
        d_failed = sum(1 for r in dask_rows if r["dask_correct"] != "PASS")
        print(f"Summary: Dask was faster than sequential in {d_faster} of {len(dask_rows)} configurations and faster "
              f"than multiprocessing in {d_vs_mp} of {len(dask_rows)} (Dask times exclude cluster start-up). "
              f"Dask correctness failures: {d_failed}.")
        print_table(cluster_rows, "DASK CLUSTER START-UP (Member 5's create_cluster / close_cluster, paid once per cluster)")

    if not args.skip_overhead:
        print_table(overhead, "OVERHEAD BREAKDOWN   [M]=measured  [E]=estimated  [D]=derived  (not 'pure communication time')")
        print("\n  pool_create_s[M]         Pool() call: launches the workers and sends each its init payload. Under spawn the")
        print("                           payload goes through a pipe; if it exceeds the OS pipe buffer (~64 KB) the write")
        print("                           blocks until that child has booted, so worker boot time (sequential, ~linear in P)")
        print("                           lands here; for small/no payloads it lands in the first dispatch instead.")
        print("  pool_shutdown_s[M]       close()+join()")
        print("  dispatch_wall_s[M]       summed wall time of pool.map calls (compute + communication + waiting)")
        print("  worker_compute_sum_s[M]  summed kernel time measured INSIDE the workers")
        print("  parent_serial_s[M]       parent-side serial work (building tasks, merging, convergence test)")
        print("  first_dispatch_non_compute_s[E]  iteration-1 dispatch minus best-case compute: mostly one-time worker boot wait")
        print("  steady_non_compute_s[E]  same quantity summed over iterations 2..k: pickling, pipe transfer, unpickling,")
        print("                           scheduling, load imbalance (an UPPER bound on per-iteration communication;")
        print("                           '-' for Degree Centrality, which has a single dispatch)")
        print("  pickle_total_s[E]        parent-side pickle.dumps time extrapolated from one sampled payload (a lower bound)")
        print("  overhead_vs_ideal_s[D]   T_mp - T_seq/P : everything that keeps mp from ideal speedup")
        if dask_overhead:
            print_table(dask_overhead, "DASK OVERHEAD BREAKDOWN   [M]=measured  [E]=estimated  [D]=derived")
            print("\n  scatter_s[M]             graph + contribution vectors sent to every worker (PageRank; '-' for Degree)")
            print("  dispatch_wall_s[M]       summed wall time of submit + gather (compute + communication + scheduling)")
            print("  worker_compute_sum_s[M]  summed kernel time measured INSIDE the workers")
            print("  parent_serial_s[M]       parent-side serial work (building tasks / contrib vector, merging, convergence test)")
            print("  payload_bytes[M]         pickled size of the task payloads (Degree) or one contrib vector (PageRank)")
            print("  *_non_compute_s[E]       dispatch wall time minus best-case compute time: scheduler latency, serialisation,")
            print("                           transfer, load imbalance (iteration 1 / iterations 2..k)")
            print("  overhead_vs_ideal_s[D]   T_dask - T_seq/P")
        big = max(graphs, key=lambda x: x[1].num_edges)[1]
        print_table(serialization_study(big, max(args.processes)),
                    f"SERIALIZATION STUDY on {big.num_nodes} nodes / {big.num_edges} edges, "
                    f"P={max(args.processes)} (pickle.dumps only; lower bound on real transfer cost)")
        print_table([pool_lifecycle_cost(big, p) for p in args.processes],
                    "PROCESS START-UP COST (create spawn Pool + send graph once per worker + no-op tasks + shutdown)")

    if args.csv:
        write_csv(args.csv, comparison)
        print(f"\nComparison table written to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
