"""
traversal_benchmark.py
======================

Reproducible benchmark for Member 2's Graph Traversal Engine (BFS & Shortest Path)
across Sequential, Multiprocessing (cold & warm pool), and Dask (distributed) modes.

Run from the project root::

    python -m graph_analytics.benchmarks.traversal_benchmark
    python -m graph_analytics.benchmarks.traversal_benchmark --workers 2 --sp-pairs 5000
    python -m graph_analytics.benchmarks.traversal_benchmark --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from distributed_infrastructure import close_cluster, create_cluster
from performance import profile_call

from .._parallel_utils import managed_pool, require_positive_int
from ..graph_builder import generate_graph, graph_fingerprint
from ..traversal import (
    _init_worker,
    bfs_dask,
    bfs_multiprocessing,
    bfs_sequential,
    shortest_path_dask,
    shortest_path_multiprocessing,
    shortest_path_sequential,
)

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "traversal"
DEFAULT_MATRIX: Tuple[Tuple[int, float], ...] = (
    (500, 0.05),
    (500, 0.20),
    (2000, 0.02),
)
QUICK_MATRIX: Tuple[Tuple[int, float], ...] = (
    (200, 0.05),
    (500, 0.10),
)

COLUMNS = [
    "algorithm",
    "graph_label",
    "num_nodes",
    "num_edges",
    "density",
    "workload_count",
    "fingerprint",
    "mode",
    "workers",
    "exec_only_seconds",
    "init_seconds",
    "total_wall_seconds",
    "speedup_exec",
    "speedup_total",
    "efficiency_exec",
    "peak_memory_mb",
    "avg_cpu_percent",
    "scatter_graph_seconds",
    "worker_compute_seconds_sum",
    "communication_overhead_seconds",
    "worker_utilization",
    "graph_payload_bytes",
    "task_payload_bytes_total",
    "result_payload_bytes_total",
    "match_3way",
]


def _make_unique_pairs(node_ids: Sequence[Any], target_count: int, seed: int) -> List[Tuple[Any, Any]]:
    """Generate ``target_count`` deterministic unique (source, target) pairs."""
    n = len(node_ids)
    max_possible = n * n
    goal = min(target_count, max_possible)
    rng = random.Random(seed)
    seen = set()
    pairs: List[Tuple[Any, Any]] = []
    while len(pairs) < goal:
        pair = (rng.choice(node_ids), rng.choice(node_ids))
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def _build_row(
    algorithm: str,
    graph_label: str,
    num_nodes: int,
    num_edges: int,
    density: float,
    workload_count: int,
    fingerprint: str,
    mode: str,
    workers: int,
    seq_time: float,
    exec_only_s: float,
    init_s: float,
    total_wall_s: float,
    perf: Dict[str, Any],
    overhead: Dict[str, Any],
    match_3way: str,
) -> Dict[str, Any]:
    measured = overhead.get("measured", {})
    estimated = overhead.get("estimated", {})
    speedup_exec = (seq_time / exec_only_s) if exec_only_s > 0 else 0.0
    speedup_total = (seq_time / total_wall_s) if total_wall_s > 0 else 0.0
    efficiency_exec = (speedup_exec / workers) if workers > 0 else 0.0
    return {
        "algorithm": algorithm,
        "graph_label": graph_label,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "density": density,
        "workload_count": workload_count,
        "fingerprint": fingerprint,
        "mode": mode,
        "workers": workers,
        "exec_only_seconds": round(exec_only_s, 6),
        "init_seconds": round(init_s, 6),
        "total_wall_seconds": round(total_wall_s, 6),
        "speedup_exec": round(speedup_exec, 4),
        "speedup_total": round(speedup_total, 4),
        "efficiency_exec": round(efficiency_exec, 4),
        "peak_memory_mb": round(float(perf.get("peak_memory_mb") or 0.0), 2),
        "avg_cpu_percent": round(float(perf.get("avg_cpu_percent") or 0.0), 2),
        "scatter_graph_seconds": round(float(measured.get("scatter_graph_seconds", 0.0)), 6),
        "worker_compute_seconds_sum": round(float(measured.get("worker_compute_seconds_sum", 0.0)), 6),
        "communication_overhead_seconds": round(float(estimated.get("communication_overhead_seconds", 0.0)), 6),
        "worker_utilization": round(float(estimated.get("worker_utilization", 0.0)), 4),
        "graph_payload_bytes": int(measured.get("graph_payload_bytes", 0)),
        "task_payload_bytes_total": int(measured.get("task_payload_bytes_total", 0)),
        "result_payload_bytes_total": int(measured.get("result_payload_bytes_total", 0)),
        "match_3way": match_3way,
    }


def run_benchmark(
    workers: int = 2,
    seed: int = 42,
    bfs_sources: int = 100,
    sp_pairs: int = 5000,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    quick: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    require_positive_int("workers", workers)
    require_positive_int("bfs_sources", bfs_sources)
    require_positive_int("sp_pairs", sp_pairs)

    matrix = QUICK_MATRIX if quick else DEFAULT_MATRIX
    if quick:
        bfs_sources = min(bfs_sources, 30)
        sp_pairs = min(sp_pairs, 500)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pre-start one Dask cluster so distributed execution times exclude cluster startup,
    # while still measuring cluster_create + cluster_close to report total_wall_seconds.
    t0 = time.perf_counter()
    cluster, dask_client = create_cluster(n_workers=workers)
    cluster_create_s = time.perf_counter() - t0

    rows: List[Dict[str, Any]] = []
    graph_infos: List[Dict[str, Any]] = []
    warm_pool_timings: List[Dict[str, Any]] = []

    try:
        # Untimed warm-up so Dask workers import graph_analytics before measurements
        warmup_g = generate_graph(10, density=0.3, seed=seed)
        bfs_dask(warmup_g, [1, 2], client=dask_client)

        for num_nodes, density in matrix:
            graph = generate_graph(num_nodes, density=density, seed=seed)
            fp = graph_fingerprint(graph)
            label = f"{num_nodes}_d{density}"
            graph_infos.append(
                {
                    "graph_label": label,
                    "num_nodes": graph.num_nodes,
                    "num_edges": graph.num_edges,
                    "density": density,
                    "fingerprint": fp,
                }
            )

            sources = list(graph.node_ids[: min(bfs_sources, graph.num_nodes)])
            pairs = _make_unique_pairs(graph.node_ids, sp_pairs, seed=seed)

            pool_stats: Dict[str, float] = {}
            with managed_pool(
                workers,
                initializer=_init_worker,
                initargs=(graph,),
                stats=pool_stats,
            ) as warm_pool:
                # Warm up worker pool once before measuring warm runs
                bfs_multiprocessing(graph, sources[:min(2, len(sources))], num_processes=workers, pool=warm_pool)

                # -------------------- BFS -------------------- #
                r_seq, p_seq = profile_call(lambda: bfs_sequential(graph, sources))
                r_mpc, p_mpc = profile_call(
                    lambda: bfs_multiprocessing(graph, sources, num_processes=workers, measure_overhead=True)
                )
                r_mpw, p_mpw = profile_call(
                    lambda: bfs_multiprocessing(graph, sources, num_processes=workers, measure_overhead=True, pool=warm_pool)
                )
                r_dsk, p_dsk = profile_call(
                    lambda: bfs_dask(graph, sources, client=dask_client, measure_overhead=True)
                )

                bfs_match = (
                    r_seq.distances_by_source
                    == r_mpc.distances_by_source
                    == r_mpw.distances_by_source
                    == r_dsk.distances_by_source
                )
                bfs_status = "PASS" if bfs_match else "FAIL"
                seq_t = r_seq.execution_time_seconds

                rows.append(_build_row(
                    "bfs", label, graph.num_nodes, graph.num_edges, density, len(sources), fp,
                    "sequential", 1, seq_t, seq_t, 0.0, seq_t, p_seq, {}, bfs_status,
                ))
                mpc_init = (
                    r_mpc.overhead["measured"].get("pool_create_seconds", 0.0)
                    + r_mpc.overhead["measured"].get("pool_shutdown_seconds", 0.0)
                )
                rows.append(_build_row(
                    "bfs", label, graph.num_nodes, graph.num_edges, density, len(sources), fp,
                    "multiprocessing_cold", workers, seq_t,
                    r_mpc.overhead["estimated"]["exec_only_seconds"], mpc_init, r_mpc.execution_time_seconds,
                    p_mpc, r_mpc.overhead, bfs_status,
                ))
                rows.append(_build_row(
                    "bfs", label, graph.num_nodes, graph.num_edges, density, len(sources), fp,
                    "multiprocessing_warm", workers, seq_t,
                    r_mpw.execution_time_seconds, 0.0, r_mpw.execution_time_seconds,
                    p_mpw, r_mpw.overhead, bfs_status,
                ))
                rows.append(_build_row(
                    "bfs", label, graph.num_nodes, graph.num_edges, density, len(sources), fp,
                    "distributed", workers, seq_t,
                    r_dsk.execution_time_seconds, cluster_create_s, cluster_create_s + r_dsk.execution_time_seconds,
                    p_dsk, r_dsk.overhead, bfs_status,
                ))

                # ---------------- Shortest Path ---------------- #
                sp_seq, sp_p_seq = profile_call(lambda: shortest_path_sequential(graph, pairs))
                sp_mpc, sp_p_mpc = profile_call(
                    lambda: shortest_path_multiprocessing(graph, pairs, num_processes=workers, measure_overhead=True)
                )
                sp_mpw, sp_p_mpw = profile_call(
                    lambda: shortest_path_multiprocessing(graph, pairs, num_processes=workers, measure_overhead=True, pool=warm_pool)
                )
                sp_dsk, sp_p_dsk = profile_call(
                    lambda: shortest_path_dask(graph, pairs, client=dask_client, measure_overhead=True)
                )

                sp_match = (
                    sp_seq.distances == sp_mpc.distances == sp_mpw.distances == sp_dsk.distances
                    and sp_seq.paths == sp_mpc.paths == sp_mpw.paths == sp_dsk.paths
                )
                sp_status = "PASS" if sp_match else "FAIL"
                sp_seq_t = sp_seq.execution_time_seconds

                rows.append(_build_row(
                    "shortest_path", label, graph.num_nodes, graph.num_edges, density, len(pairs), fp,
                    "sequential", 1, sp_seq_t, sp_seq_t, 0.0, sp_seq_t, sp_p_seq, {}, sp_status,
                ))
                sp_mpc_init = (
                    sp_mpc.overhead["measured"].get("pool_create_seconds", 0.0)
                    + sp_mpc.overhead["measured"].get("pool_shutdown_seconds", 0.0)
                )
                rows.append(_build_row(
                    "shortest_path", label, graph.num_nodes, graph.num_edges, density, len(pairs), fp,
                    "multiprocessing_cold", workers, sp_seq_t,
                    sp_mpc.overhead["estimated"]["exec_only_seconds"], sp_mpc_init, sp_mpc.execution_time_seconds,
                    sp_p_mpc, sp_mpc.overhead, sp_status,
                ))
                rows.append(_build_row(
                    "shortest_path", label, graph.num_nodes, graph.num_edges, density, len(pairs), fp,
                    "multiprocessing_warm", workers, sp_seq_t,
                    sp_mpw.execution_time_seconds, 0.0, sp_mpw.execution_time_seconds,
                    sp_p_mpw, sp_mpw.overhead, sp_status,
                ))
                rows.append(_build_row(
                    "shortest_path", label, graph.num_nodes, graph.num_edges, density, len(pairs), fp,
                    "distributed", workers, sp_seq_t,
                    sp_dsk.execution_time_seconds, cluster_create_s, cluster_create_s + sp_dsk.execution_time_seconds,
                    sp_p_dsk, sp_dsk.overhead, sp_status,
                ))

            warm_pool_timings.append(
                {
                    "graph_label": label,
                    "pool_create_seconds": round(pool_stats.get("pool_create_seconds", 0.0), 6),
                    "pool_shutdown_seconds": round(pool_stats.get("pool_shutdown_seconds", 0.0), 6),
                }
            )
    finally:
        t_close = time.perf_counter()
        close_cluster(cluster, dask_client)
        cluster_close_s = time.perf_counter() - t_close

    # Add cluster_close_s to distributed rows' init_seconds and total_wall_seconds
    cluster_lifecycle_s = cluster_create_s + cluster_close_s
    for row in rows:
        if row["mode"] == "distributed":
            seq_rows = [
                r for r in rows
                if r["algorithm"] == row["algorithm"]
                and r["graph_label"] == row["graph_label"]
                and r["mode"] == "sequential"
            ]
            seq_t = seq_rows[0]["exec_only_seconds"]
            total_s = row["exec_only_seconds"] + cluster_lifecycle_s
            row["init_seconds"] = round(cluster_lifecycle_s, 6)
            row["total_wall_seconds"] = round(total_s, 6)
            row["speedup_total"] = round((seq_t / total_s) if total_s > 0 else 0.0, 4)

    csv_path = output_dir / "traversal_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "command": " ".join(sys.argv),
        "args": {
            "workers": workers,
            "seed": seed,
            "bfs_sources": bfs_sources,
            "sp_pairs": sp_pairs,
            "quick": quick,
        },
        "cluster_timings": {
            "cluster_create_seconds": round(cluster_create_s, 6),
            "cluster_close_seconds": round(cluster_close_s, 6),
            "cluster_lifecycle_seconds": round(cluster_lifecycle_s, 6),
        },
        "warm_pool_timings": warm_pool_timings,
        "graphs": graph_infos,
    }
    meta_path = output_dir / "traversal_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return rows, metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark BFS & Shortest Path across execution modes.")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker processes / Dask workers (default: 2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for graph and pair generation (default: 42)")
    parser.add_argument("--bfs-sources", type=int, default=100, help="Number of BFS source nodes (default: 100)")
    parser.add_argument("--sp-pairs", type=int, default=5000, help="Number of Shortest Path pairs (default: 5000)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for CSV & JSON")
    parser.add_argument("--quick", action="store_true", help="Run a smaller matrix for quick smoke verification")
    args = parser.parse_args(argv)

    rows, _ = run_benchmark(
        workers=args.workers,
        seed=args.seed,
        bfs_sources=args.bfs_sources,
        sp_pairs=args.sp_pairs,
        output_dir=args.output_dir,
        quick=args.quick,
    )
    all_pass = all(r["match_3way"] == "PASS" for r in rows)
    print(f"Wrote {len(rows)} rows to {args.output_dir / 'traversal_results.csv'} (3-way match: {'ALL PASS' if all_pass else 'FAIL'})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
