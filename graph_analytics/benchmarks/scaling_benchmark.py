"""
scaling_benchmark.py
====================

Scalability benchmark: Sequential vs Multiprocessing vs Dask for Degree Centrality and PageRank
on reproducible SYNTHETIC graphs of 20K ... 1M nodes. (``benchmark.py`` next to this file is the
older benchmark on the real 20K-node dataset; it is unchanged.)

Run from the project root (Windows: use a normal terminal, never inside Jupyter)::

    python -m graph_analytics.benchmarks.scaling_benchmark --sizes 20000 --workers 2 4 6 \\
        --output graph_analytics/benchmarks/results/scaling_20k
    python -m graph_analytics.benchmarks.scaling_benchmark --sizes 1000000 --workers 2 --repeats 1 --dry-run

Fairness rules
--------------
* ONE graph per size is generated (seeded ``generate_synthetic_graph``) and handed to every mode;
  its SHA-256 fingerprint is stored in every CSV row, so identical inputs are provable.
* Sequential is always run first and is the baseline and the correctness reference.
* Three time columns, defined identically for both parallel modes:

    ``init_s``   infrastructure cost that is not the algorithm:
                   multiprocessing = Pool create + shutdown (measured inside every run; a new pool
                                     is created per call, so this is paid every time);
                   dask            = cluster CREATE time (measured once per worker count; the
                                     cluster is reused for all runs, so it is paid once). The
                                     cluster CLOSE time is only known after the last run, so it is
                                     stored in the JSON file ('dask_clusters') instead of the CSV;
                                     add it for a strict cold-start total (typically ~1 s).
    ``exec_*``   the algorithm call with the infrastructure already up (CSR build, scatter/dispatch,
                 compute, merge). multiprocessing: call time minus pool create/shutdown.
                 dask: call time on the warm cluster (after an untimed warm-up).
    ``total_*``  init + exec = what one end-to-end run costs from a cold start.

  Caveat for multiprocessing: ``spawn`` boots workers asynchronously, so some worker start-up wait is
  counted in ``exec`` rather than ``init`` (the column ``boot_wait_est_s`` [E] bounds it). ``total_*`` is
  exact and is the like-for-like end-to-end comparison; multiprocessing's ``*_exec`` is slightly
  pessimistic (it still contains that wait) - read both together.

  ``speedup_exec`` / ``speedup_total`` are T_seq / T_mode using ``exec`` / ``total`` (sequential has
  init = 0). Medians over ``--repeats`` are reported, with min/max of ``exec`` for the spread.
  Graph generation time is reported separately and is in nobody's time.
* Every row records max |difference| against sequential and PASS/FAIL (PageRank also requires the
  same iteration count; Degree Centrality also requires identical integer degrees).
* Rows are appended to the CSV as soon as they are measured, so a crash / out-of-memory kill never
  loses finished work. An existing output file is never overwritten unless ``--overwrite``.

Safety
------
* ``--dry-run`` prints the plan and the memory estimate and exits (nothing is generated or run).
* A rough memory pre-flight skips a size if the estimate exceeds ~85% of the currently available RAM
  (``--force`` overrides). The estimate is a heuristic calibrated on one 100K-node measurement
  (~630 bytes/node for the graph at average degree 10) - it is not a guarantee.
* Worker counts >= the physical core count need ``--allow-saturation`` (the parent process and the
  OS also need CPU time, so a result at full saturation is not representative).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..dask_analytics import degree_centrality_dask, load_infrastructure, pagerank_dask
from ..degree_centrality import degree_centrality_multiprocessing, degree_centrality_sequential
from ..graph_builder import generate_synthetic_graph, graph_fingerprint
from ..pagerank import get_kernel, pagerank_multiprocessing, pagerank_sequential

DC_TOLERANCE = 1e-12   # max |sequential - parallel| allowed for PASS (degree centrality)
PR_TOLERANCE = 1e-9    # same for PageRank scores
RESULTS_DIR = Path(__file__).resolve().parent / "results"

COLUMNS = [
    "algorithm", "mode", "nodes", "edges", "avg_degree", "workers", "chunk_size", "chunks", "repeats",
    "init_s", "boot_wait_est_s", "exec_median_s", "exec_min_s", "exec_max_s", "total_median_s",
    "speedup_exec", "speedup_total", "efficiency_exec", "efficiency_total",
    "iterations", "converged", "max_abs_diff", "correct",
    "graph_gen_s", "structure", "seed", "fingerprint", "parent_rss_mb", "kernel",
]


# --------------------------------------------------------------------------- #
# System / safety helpers
# --------------------------------------------------------------------------- #

def _psutil():
    try:
        import psutil
        return psutil
    except ImportError:  # pragma: no cover
        return None


def system_info() -> Dict[str, Any]:
    ps = _psutil()
    info: Dict[str, Any] = {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "kernel": get_kernel(),
    }
    if ps is not None:
        info["physical_cpus"] = ps.cpu_count(logical=False)
        info["ram_total_gb"] = round(ps.virtual_memory().total / 2**30, 2)
        info["ram_available_gb"] = round(ps.virtual_memory().available / 2**30, 2)
    for mod in ("numpy", "dask", "distributed"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional
            info[mod] = None
    return info


def estimate_peak_gb(nodes: int, avg_degree: float, max_workers: int) -> float:
    """
    Rough peak-memory estimate in GB (HEURISTIC, see module docstring).

    parent: graph (~(150 + 48*avg_degree) bytes/node, = 630 at degree 10) x 2.5 for CSR copy,
            result dicts and the reference arrays;
    each worker process: ~300 MB interpreter/NumPy/Dask baseline + 2 x CSR arrays.
    """
    graph = nodes * (150 + 48 * avg_degree)
    csr = nodes * 8 + nodes * avg_degree * 4
    per_worker = 300 * 2**20 + 2 * csr
    return (2.5 * graph + max_workers * per_worker) / 2**30


def _rss_mb() -> Optional[float]:
    ps = _psutil()
    return round(ps.Process().memory_info().rss / 2**20, 1) if ps else None


# --------------------------------------------------------------------------- #
# One measurement
# --------------------------------------------------------------------------- #

def _values(algorithm: str, graph, result):
    """Output vector in node order (NumPy float64) so comparisons are O(N) and cheap."""
    import numpy as np
    d = result.centrality if algorithm == "degree" else result.scores
    return np.fromiter((d[n] for n in graph.node_ids), dtype=np.float64, count=graph.num_nodes)


def _degrees(graph, result):
    import numpy as np
    return np.fromiter((result.degree[n] for n in graph.node_ids), dtype=np.int64, count=graph.num_nodes)


def _make_call(algorithm: str, mode: str, graph, workers: int, chunk: Optional[int], client, pr_kw: Dict[str, Any]
               ) -> Callable[[], Any]:
    if algorithm == "degree":
        if mode == "sequential":
            return lambda: degree_centrality_sequential(graph)
        if mode == "multiprocessing":
            return lambda: degree_centrality_multiprocessing(graph, workers, chunk)
        return lambda: degree_centrality_dask(graph, client=client, chunk_size=chunk)
    if mode == "sequential":
        return lambda: pagerank_sequential(graph, **pr_kw)
    if mode == "multiprocessing":
        return lambda: pagerank_multiprocessing(graph, num_processes=workers, chunk_size=chunk, **pr_kw)
    return lambda: pagerank_dask(graph, client=client, chunk_size=chunk, **pr_kw)


def _init_of(mode: str, result, dask_init_s: float) -> float:
    """Infrastructure cost of ONE run (see module docstring)."""
    if mode == "multiprocessing":
        m = result.overhead.get("measured", {})
        return m.get("pool_create_seconds", 0.0) + m.get("pool_shutdown_seconds", 0.0)
    return dask_init_s if mode == "dask" else 0.0


def measure(algorithm: str, mode: str, graph, workers: int, chunk: Optional[int], repeats: int, client=None,
            dask_init_s: float = 0.0, pr_kw: Optional[Dict[str, Any]] = None):
    """Run ``repeats`` times. Returns ``(stats, last_result)``; ``stats`` has per-run exec/init lists."""
    call = _make_call(algorithm, mode, graph, workers, chunk, client, pr_kw or {})
    execs: List[float] = []
    inits: List[float] = []
    result = None
    for _ in range(repeats):
        result = None      # drop the previous result BEFORE the next run (memory)
        gc.collect()
        result = call()
        total = result.execution_time_seconds
        init = _init_of(mode, result, dask_init_s)
        # multiprocessing's call time already contains its pool create/shutdown -> remove it from exec;
        # dask's call time is on a warm cluster, so its init is added on top (it is not inside the call).
        if mode == "multiprocessing":
            execs.append(max(total - init, 0.0))
        else:
            execs.append(total)
        inits.append(init)
    return {"execs": execs, "inits": inits}, result


def _row(algorithm, mode, graph, workers, chunk, repeats, stats, result, base, meta, diff, ok) -> Dict[str, Any]:
    exec_med = statistics.median(stats["execs"])
    totals = [e + i for e, i in zip(stats["execs"], stats["inits"])]
    total_med = statistics.median(totals)
    seq_exec, seq_total = base
    p = max(workers, 1)
    row = {
        "algorithm": algorithm, "mode": mode, "nodes": graph.num_nodes, "edges": graph.num_edges,
        "avg_degree": round(2 * graph.num_edges / max(graph.num_nodes, 1), 3),
        "workers": workers, "chunk_size": getattr(result, "chunk_size", None),
        "chunks": getattr(result, "num_chunks", 1), "repeats": repeats,
        "init_s": statistics.median(stats["inits"]),
        # [E] multiprocessing only: spawn boots workers asynchronously, so part of the worker start-up
        # wait lands in the first dispatch (counted in exec, not init) - esp. Degree Centrality, which has
        # no initializer payload. This estimate (first dispatch minus best-case compute) bounds it.
        "boot_wait_est_s": (getattr(result, "overhead", {}).get("estimated", {})
                            .get("first_dispatch_non_compute_seconds") if mode == "multiprocessing" else None),
        "exec_median_s": exec_med,
        "exec_min_s": min(stats["execs"]), "exec_max_s": max(stats["execs"]), "total_median_s": total_med,
        "speedup_exec": seq_exec / exec_med if exec_med > 0 else float("nan"),
        "speedup_total": seq_total / total_med if total_med > 0 else float("nan"),
        "iterations": getattr(result, "iterations_run", ""), "converged": getattr(result, "converged", ""),
        "max_abs_diff": diff, "correct": "PASS" if ok else "FAIL",
        "graph_gen_s": meta["graph_gen_s"], "structure": meta["structure"], "seed": meta["seed"],
        "fingerprint": meta["fingerprint"], "parent_rss_mb": _rss_mb(), "kernel": get_kernel(),
    }
    row["efficiency_exec"] = row["speedup_exec"] / p
    row["efficiency_total"] = row["speedup_total"] / p
    return row


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

class CsvSink:
    """Append rows immediately (flush + fsync-free), writing the header once."""

    def __init__(self, path: Path):
        self.path = path
        self._fh = open(path, "w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=COLUMNS, extrasaction="ignore")
        self._w.writeheader()
        self._fh.flush()

    def write(self, row: Dict[str, Any]) -> None:
        self._w.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _fmt(v: Any) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.3e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
    return str(v)


def _print_row(r: Dict[str, Any]) -> None:
    print(f"  {r['algorithm']:<7} {r['mode']:<15} n={r['nodes']:<8} P={r['workers']:<2} "
          f"init={_fmt(r['init_s'])}s exec={_fmt(r['exec_median_s'])}s total={_fmt(r['total_median_s'])}s "
          f"speedup(exec/total)={_fmt(r['speedup_exec'])}/{_fmt(r['speedup_total'])} "
          f"diff={_fmt(r['max_abs_diff'])} {r['correct']}", flush=True)


# --------------------------------------------------------------------------- #
# Dask clusters (Member 5's create_cluster / close_cluster; their code is not modified)
# --------------------------------------------------------------------------- #

def _warm_up_dask(client) -> None:
    """Untimed: make every worker import ``graph_analytics`` and run both kernels once."""
    tiny = generate_synthetic_graph(64, avg_degree=4, seed=0)
    degree_centrality_dask(tiny, client=client, chunk_size=8)
    pagerank_dask(tiny, client=client, max_iterations=2, chunk_size=8)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _pos_int(text: str) -> int:
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return v


def _chunk_arg(text: str) -> Optional[int]:
    return None if text.lower() in ("auto", "none") else _pos_int(text)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("Fairness rules")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", type=_pos_int, default=[20000], help="node counts (default: 20000)")
    ap.add_argument("--avg-degree", type=float, default=10.0, help="average degree (default 10 = the real dataset's)")
    ap.add_argument("--structure", choices=["random", "power_law", "community"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--algorithms", nargs="+", choices=["degree", "pagerank"], default=["degree", "pagerank"])
    ap.add_argument("--modes", nargs="+", choices=["multiprocessing", "dask"], default=["multiprocessing", "dask"],
                    help="parallel modes to run (sequential always runs: it is the baseline)")
    ap.add_argument("--workers", nargs="+", type=_pos_int, default=[2, 4], help="process / Dask worker counts")
    ap.add_argument("--chunk-sizes", nargs="+", type=_chunk_arg, default=[None],
                    help="nodes per task; 'auto' = one chunk per worker (default)")
    ap.add_argument("--repeats", type=_pos_int, default=3, help="runs per configuration; medians reported")
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--max-iterations", type=_pos_int, default=100)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    ap.add_argument("--dask-memory-limit", default="1GB",
                    help="per-Dask-worker memory limit passed to create_cluster (Member 5's default: 1GB)")
    ap.add_argument("--output", default=None,
                    help="output path prefix; writes <prefix>.csv and <prefix>.json "
                         "(default: results/scaling_<timestamp>)")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing output file")
    ap.add_argument("--dry-run", action="store_true", help="print the plan + memory estimate and exit")
    ap.add_argument("--force", action="store_true", help="run a size even if the memory estimate is too high")
    ap.add_argument("--allow-saturation", action="store_true",
                    help="allow worker counts >= the physical core count")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    info = system_info()
    physical = info.get("physical_cpus") or (os.cpu_count() or 1)
    modes = list(args.modes)
    max_w = max(args.workers)

    print("=" * 78)
    print("Graph Analytics SCALING benchmark (synthetic graphs)")
    print("=" * 78)
    for k, v in info.items():
        print(f"  {k}: {v}")
    if max_w >= physical and not args.allow_saturation:
        print(f"\nERROR: --workers includes {max_w} but this machine has {physical} physical cores; the parent process "
              f"and the OS need CPU too. Use fewer workers or pass --allow-saturation.")
        return 2
    ps = _psutil()
    available = ps.virtual_memory().available / 2**30 if ps else None

    plan: List[Tuple[int, float, bool]] = []
    print("\nPlan:")
    for n in args.sizes:
        est = estimate_peak_gb(n, args.avg_degree, max_w)
        ok = available is None or est <= 0.85 * available or args.force
        plan.append((n, est, ok))
        print(f"  n={n:>9,}  est. peak ~{est:.2f} GB (available {available and round(available, 2)} GB)  "
              f"-> {'RUN' if ok else 'SKIP (use --force to override)'}")
    print(f"  algorithms={args.algorithms} modes=['sequential']+{modes} workers={args.workers} "
          f"chunks={args.chunk_sizes} repeats={args.repeats} structure={args.structure} seed={args.seed}")
    if args.dry_run:
        print("\n--dry-run: nothing generated or executed.")
        return 0

    prefix = Path(args.output) if args.output else RESULTS_DIR / f"scaling_{datetime.now():%Y%m%d_%H%M%S}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = prefix.with_suffix(".csv"), prefix.with_suffix(".json")
    for p in (csv_path, json_path):
        if p.exists() and not args.overwrite:
            print(f"\nERROR: {p} already exists (existing results are never overwritten; use --overwrite or --output).")
            return 2
    sink = CsvSink(csv_path)
    meta_log: Dict[str, Any] = {"system": info, "args": vars(args), "started": datetime.now().isoformat(),
                                "sizes": [], "dask_clusters": [], "skipped_sizes": []}
    pr_kw = dict(damping=args.damping, max_iterations=args.max_iterations, tolerance=args.tolerance)

    infra = None
    clusters: Dict[int, Tuple[Any, Any, float, float]] = {}   # workers -> (cluster, client, create_s, close_s)
    if "dask" in modes:
        try:
            infra = load_infrastructure()
        except ImportError as exc:
            print(f"\nNOTE: Dask skipped - {exc}")
            modes = [m for m in modes if m != "dask"]

    try:
        if infra is not None:
            for w in args.workers:
                t = time.perf_counter()
                cluster, client = infra.create_cluster(n_workers=w, memory_limit=args.dask_memory_limit)
                create_s = time.perf_counter() - t
                clusters[w] = (cluster, client, create_s, 0.0)
                _warm_up_dask(client)
                print(f"Dask cluster, {w} worker(s): created in {create_s:.2f}s (warm-up done, untimed)", flush=True)

        for n, est, ok in plan:
            if not ok:
                meta_log["skipped_sizes"].append({"nodes": n, "estimate_gb": est})
                continue
            print(f"\n>>> n={n:,}: generating graph ...", flush=True)
            t = time.perf_counter()
            graph = generate_synthetic_graph(n, avg_degree=args.avg_degree, seed=args.seed, structure=args.structure)
            gen_s = time.perf_counter() - t
            fp = graph_fingerprint(graph)
            meta = {"graph_gen_s": gen_s, "structure": args.structure, "seed": args.seed, "fingerprint": fp}
            meta_log["sizes"].append({"nodes": n, "edges": graph.num_edges, "graph_gen_s": gen_s, "fingerprint": fp})
            print(f"    {graph.num_nodes:,} nodes, {graph.num_edges:,} edges, generated in {gen_s:.2f}s, "
                  f"fingerprint {fp[:16]}...", flush=True)

            for algorithm in args.algorithms:
                tol = DC_TOLERANCE if algorithm == "degree" else PR_TOLERANCE
                stats, seq = measure(algorithm, "sequential", graph, 1, None, args.repeats, pr_kw=pr_kw)
                ref_vals = _values(algorithm, graph, seq)
                ref_deg = _degrees(graph, seq) if algorithm == "degree" else None
                ref_iters = getattr(seq, "iterations_run", None)
                base = (statistics.median(stats["execs"]), statistics.median(stats["execs"]))
                row = _row(algorithm, "sequential", graph, 1, None, args.repeats, stats, seq, base, meta, 0.0, True)
                sink.write(row)
                _print_row(row)
                del seq

                import numpy as np
                for mode in modes:
                    for w in args.workers:
                        for chunk in args.chunk_sizes:
                            client = clusters[w][1] if mode == "dask" else None
                            dask_init = (clusters[w][2] + 0.0) if mode == "dask" else 0.0
                            stats, res = measure(algorithm, mode, graph, w, chunk, args.repeats, client=client,
                                                 dask_init_s=dask_init, pr_kw=pr_kw)
                            vals = _values(algorithm, graph, res)
                            diff = float(np.max(np.abs(vals - ref_vals))) if len(vals) else 0.0
                            ok_run = diff <= tol
                            if algorithm == "degree":
                                ok_run = ok_run and bool(np.array_equal(_degrees(graph, res), ref_deg))
                            else:
                                ok_run = ok_run and res.iterations_run == ref_iters
                            row = _row(algorithm, mode, graph, w, chunk, args.repeats, stats, res, base, meta, diff, ok_run)
                            sink.write(row)
                            _print_row(row)
                            del res, vals
                del ref_vals
            del graph
            gc.collect()
    finally:
        for w, (cluster, client, create_s, _) in clusters.items():
            t = time.perf_counter()
            try:
                infra.close_cluster(cluster, client)
            except Exception as exc:  # noqa: BLE001 - never lose results because of a shutdown error
                print(f"WARNING: closing the {w}-worker Dask cluster failed: {exc}")
            meta_log["dask_clusters"].append({"workers": w, "create_s": create_s,
                                              "close_s": time.perf_counter() - t})
        sink.close()
        meta_log["finished"] = datetime.now().isoformat()
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(meta_log, fh, indent=2, default=str)

    print(f"\nResults: {csv_path}\nMetadata: {json_path}")
    print("NOTE: dask init_s in the CSV is the cluster CREATE time; the one-off CLOSE time is in the JSON "
          "('dask_clusters') because the cluster is closed after all runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
