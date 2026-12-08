"""
Runners: one small function per engine. Each takes the experiment config and
returns a dict:

    {"record": <run record (performance.make_record)>,
     "status": "completed" | "partial" | "failed" | "cancelled",
     "fault_events": [...],
     "summary": {...},          # optional: compact, JSON-friendly result of the algorithm
     "error": "..."}            # optional: why the run failed (when status is "failed")

``summary`` is saved with the experiment (never raw datasets or per-item arrays).

To connect a new engine write one function like ``run_monte_carlo``
and call ``register_engine("name", my_function)``.
"""

import hashlib
import json
import logging
import os
import random
import sys


def _ensure_fault_tolerance_importable():
    """The package lives in the folder ``fault tolerance/`` (a space in its name), which is not a valid import
    path by itself. Put that folder on ``sys.path`` so ``import fault_tolerance`` works from every entry point
    (GUI, tests, scripts). Idempotent; does nothing when the folder does not exist."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    folder = os.path.join(root, "fault tolerance")
    if os.path.isdir(os.path.join(folder, "fault_tolerance")) and folder not in sys.path:
        sys.path.insert(0, folder)

logger = logging.getLogger("experiment_manager")


def _safe_summary(build, *args):
    """A summary is extra information: failing to build it must never fail the experiment."""
    try:
        return build(*args)
    except Exception as exc:        # noqa: BLE001
        logger.warning("could not build the result summary: %s: %s", type(exc).__name__, exc)
        return {"summary_error": f"{type(exc).__name__}: {exc}"}


class EngineNotAvailable(RuntimeError):
    """The engine is not implemented / not importable yet."""


# ------------------------------------------------------------------ Monte Carlo (Member 4)
def run_monte_carlo(cfg, progress_cb=None, stop_event=None):
    from monte_carlo import SimulationConfig, load_market_data, run_simulation
    from performance import record_from_monte_carlo

    p = cfg.params
    sim_cfg = SimulationConfig(
        n_simulations=cfg.data_size,
        chunk_size=cfg.chunk_size or min(100_000, max(1_000, cfg.data_size // 10)),
        n_workers=cfg.n_workers, mode=cfg.mode, scheduling=cfg.scheduling, seed=cfg.seed,
        retries=p.get("retries", 3), skew=p.get("skew", 0.0),
        fail_chunks=tuple(p.get("fail_chunks", ())),
        kill_worker_after=p.get("kill_worker_after"),
    )
    result = run_simulation(load_market_data(), sim_cfg,
                            progress_cb=progress_cb, stop_event=stop_event)
    out = {"record": record_from_monte_carlo(result, experiment=cfg.name),
           "status": result["status"], "fault_events": result["fault_events"],
           "summary": _safe_summary(_monte_carlo_summary, result)}
    if result["status"] == "failed":
        out["error"] = next((t["error"] for t in result.get("tasks", []) if t.get("error")), None)
    return out


_MC_SUMMARY_KEYS = ("n_simulations", "initial_value", "mean_return", "std_return",
                    "expected_final_value", "probability_of_loss", "se_mean_return",
                    "se_probability_of_loss", "worst_return", "best_return", "var",
                    "expected_shortfall", "var_resolution_usd", "warnings")


def _monte_carlo_summary(result):
    stats = result.get("statistics")
    if not stats:                   # no chunk finished
        return {"statistics_available": False}
    summary = {k: stats[k] for k in _MC_SUMMARY_KEYS if k in stats}
    summary["statistics_available"] = True
    summary["unfinished_chunks"] = len(result.get("unfinished_chunks") or [])
    return summary


# ------------------------------------------------------------------ Graph (Members 2 and 3)
def run_graph(cfg, progress_cb=None, stop_event=None):
    import graph_analytics as ga
    from performance import profile_call, record_from_graph_result

    algorithm = cfg.algorithm or "pagerank"
    p, w, chunk = cfg.params, cfg.n_workers, cfg.chunk_size
    # the graph is built BEFORE timing starts: only the algorithm is measured
    folder = p.get("dataset_dir")
    if folder:
        graph, _ = ga.load_graph(os.path.join(folder, "network_nodes.csv"),
                                 os.path.join(folder, "network_edges.csv"))
    else:
        graph = ga.generate_synthetic_graph(cfg.data_size, avg_degree=p.get("avg_degree", 10), seed=cfg.seed)
    rng = random.Random(cfg.seed)
    nodes = list(graph.node_ids)
    n_nodes = graph.num_nodes if folder else cfg.data_size     # a loaded dataset has its own size
    sources = nodes[:min(p.get("n_sources", 50), len(nodes))]
    pairs = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(p.get("n_pairs", 50))]

    if cfg.mode == "distributed" and algorithm in ("pagerank", "degree", "bfs"):
        return _run_graph_distributed(cfg, graph, sources, progress_cb, stop_event)

    calls = {
        ("pagerank", "sequential"): lambda: ga.pagerank_sequential(graph),
        ("pagerank", "multiprocessing"): lambda: ga.pagerank_multiprocessing(graph, num_processes=w, chunk_size=chunk),
        ("pagerank", "distributed"): lambda: ga.pagerank_dask(graph, n_workers=w, chunk_size=chunk),
        ("degree", "sequential"): lambda: ga.degree_centrality_sequential(graph),
        ("degree", "multiprocessing"): lambda: ga.degree_centrality_multiprocessing(graph, num_processes=w, chunk_size=chunk),
        ("degree", "distributed"): lambda: ga.degree_centrality_dask(graph, n_workers=w, chunk_size=chunk),
        ("bfs", "sequential"): lambda: ga.bfs_sequential(graph, sources),
        ("bfs", "multiprocessing"): lambda: ga.bfs_multiprocessing(graph, sources, num_processes=w, chunk_size=chunk),
        ("bfs", "distributed"): lambda: ga.bfs_dask(graph, sources, n_workers=w, chunk_size=chunk),
        ("shortest_path", "sequential"): lambda: ga.shortest_path_sequential(graph, pairs),
        ("shortest_path", "multiprocessing"): lambda: ga.shortest_path_multiprocessing(graph, pairs, num_processes=w, chunk_size=chunk),
        ("shortest_path", "distributed"): lambda: ga.shortest_path_dask(graph, pairs, n_workers=w, chunk_size=chunk),
    }
    if (algorithm, cfg.mode) not in calls:
        raise ValueError(f"unknown graph algorithm {algorithm!r}")

    result, perf = profile_call(calls[(algorithm, cfg.mode)])
    record = record_from_graph_result(result, n_nodes, perf=perf, experiment=cfg.name,
                                      engine=f"graph_{algorithm}")
    # the engines do not know the requested worker count in sequential mode
    record["n_workers"] = 1 if cfg.mode == "sequential" else w
    return {"record": record, "status": "completed", "fault_events": [],
            "summary": _safe_summary(_graph_summary, algorithm, result)}


def _run_graph_distributed(cfg, graph, sources, progress_cb, stop_event):
    _ensure_fault_tolerance_importable()
    from performance import make_record, profile_call
    from performance.adapters import _monitor_extra, _perf_fields, worker_stats, worker_task_counts
    from performance.metrics import load_imbalance
    from . import graph_ft

    # CPU / RAM are measured over the timed phase only (cluster start-up and the sequential check are outside it)
    run_out, perf = profile_call(
        lambda **hooks: graph_ft.run(cfg, graph, sources, progress_cb, stop_event, **hooks), timed_phase=True)
    reports, events, status, elapsed, summary, total = run_out
    elapsed = max(elapsed, 1e-9)

    # worker spans (pid, start, end) reported by the workers themselves -> timeline, busy time, utilisation
    spans = [part[0] for rep in reports for part in (rep["results"] or []) if part]
    first = min((s[1] for s in spans), default=0)
    timeline = [[str(w), a - first, b - first] for w, a, b in spans]
    span_records = [{"worker": str(w), "seconds": b - a} for w, a, b in spans]
    task_times, busy, util = worker_stats(span_records, elapsed)
    times = [r["task_time"] for rep in reports for r in rep["task_records"]
             if isinstance(r.get("task_time"), (int, float))] or task_times

    fields = {}
    if busy:
        fields.update(worker_busy=busy, worker_utilization=util, worker_task_counts=worker_task_counts(span_records))
        if len(busy) >= 2:
            fields["load_imbalance"] = load_imbalance(list(busy.values()))
    if task_times:
        # communication overhead (estimate): wall time minus the best possible compute time (sum of task times / workers).
        # It also contains scheduling, serialisation and idle waiting, exactly like the other engines' estimate.
        comm = max(0.0, elapsed - sum(task_times) / max(1, cfg.n_workers))
        fields.update(communication_overhead=comm, overhead_fraction=comm / elapsed)
    if times:
        fields.update(avg_task_time=sum(times) / len(times), min_task_time=min(times), max_task_time=max(times))

    record = make_record(
        f"graph_{summary['algorithm']}", "distributed", cfg.n_workers, summary.get("num_nodes") or cfg.data_size, elapsed,
        experiment=cfg.name, scheduling=cfg.scheduling, task_times=times, n_tasks=total("n_tasks"),
        chunk_size=summary.get("chunk_size"), completed_tasks=total("completed_tasks"),
        failed_tasks=total("failed_tasks"), lost_tasks=total("lost_tasks"), retried_tasks=total("retried_tasks"),
        worker_failures=total("worker_failures"), status=status, timeline=timeline[:2000],
        fault_injected=cfg.params.get("kill_worker_after") is not None,
        **fields, **_monitor_extra(perf), **_perf_fields(perf))
    return {"record": record, "status": status, "fault_events": events, "summary": summary}


def _graph_summary(algorithm, result, top_k=5):
    """Headline numbers of a graph result (the per-node dictionaries are NOT stored)."""
    summary = {"algorithm": algorithm, "num_nodes": getattr(result, "num_nodes", None)}
    if algorithm == "pagerank":
        summary.update(iterations_run=result.iterations_run, converged=result.converged,
                       final_diff=result.final_diff, damping=result.damping,
                       scores_sum=result.scores_sum, top_nodes=[[n, s] for n, s in result.top(top_k)])
    elif algorithm == "degree":
        degrees = list(result.degree.values())
        summary.update(max_degree=max(degrees, default=0),
                       mean_degree=sum(degrees) / len(degrees) if degrees else 0.0,
                       top_nodes=[[n, c] for n, c in result.top(top_k)])
    elif algorithm == "bfs":
        counts = list(result.visited_counts.values())
        summary.update(num_sources=result.num_sources, total_visited=sum(counts),
                       mean_visited=sum(counts) / len(counts) if counts else 0.0)
    elif algorithm == "shortest_path":
        distances = list(result.distances.values())
        summary.update(num_pairs=result.num_pairs, paths_found=len(distances),
                       mean_distance=sum(distances) / len(distances) if distances else None)
    return summary


# ------------------------------------------------------------------ Fault tolerance demo engine (Member 7)
def run_fault_tolerance(cfg, progress_cb=None, stop_event=None):
    """data_size = number of tasks. params: kill_worker_after, fail_tasks, max_retries."""
    _ensure_fault_tolerance_importable()
    from distributed_infrastructure import close_cluster, create_cluster
    from fault_tolerance import FaultTolerantRunner
    from fault_tolerance.sample_tasks import slow_square
    from performance import make_record
    from performance.adapters import worker_stats, worker_task_counts
    from performance.metrics import load_imbalance

    p = cfg.params
    if cfg.mode != "distributed":
        raise ValueError("the fault_tolerance engine only supports the distributed mode")

    import time

    t_start = time.perf_counter()
    cluster, client = create_cluster(n_workers=cfg.n_workers)
    startup_time = time.perf_counter() - t_start      # cluster start-up, measured outside the engine's own timer
    try:
        from fault_tolerance import RetryPolicy
        # retry_base_delay (default 0.0 = immediate retry, as before) switches the exponential back-off on
        policy = RetryPolicy(max_retries=p.get("max_retries", 3), base_delay=p.get("retry_base_delay", 0.0))
        runner = FaultTolerantRunner(client, retry_policy=policy, timeout=p.get("timeout", 60))
        report = runner.run(slow_square, list(range(cfg.data_size)), scheduling=cfg.scheduling,
                            kill_worker_after=p.get("kill_worker_after"),
                            fail_tasks={int(k): v for k, v in p.get("fail_tasks", {}).items()},
                            progress_cb=progress_cb, stop_event=stop_event)
    finally:
        close_cluster(cluster, client)

    # per-worker view from the tasks' own records (worker address + task time reported by the worker itself)
    ft_tasks = [{"worker": r.get("worker"), "seconds": r["task_time"]}
                for r in report["task_records"] if isinstance(r.get("task_time"), (int, float))]
    _, busy, util = worker_stats(ft_tasks, report["elapsed"])
    worker_fields = {}
    if busy:
        worker_fields.update(worker_busy=busy, worker_utilization=util, worker_task_counts=worker_task_counts(ft_tasks))
        if len(busy) >= 2:
            worker_fields["load_imbalance"] = load_imbalance(list(busy.values()))
    record = make_record(
        "fault_tolerance", "distributed", cfg.n_workers, cfg.data_size, max(report["elapsed"], 1e-9),
        experiment=cfg.name, scheduling=cfg.scheduling, n_tasks=report["n_tasks"], startup_time=startup_time,
        completed_tasks=report["completed_tasks"], failed_tasks=report["failed_tasks"],
        task_times=[r["task_time"] for r in report["task_records"]],
        lost_tasks=report["lost_tasks"], retried_tasks=report["retried_tasks"],
        worker_failures=report["worker_failures"], status=report["status"],
        fault_injected=bool(p.get("kill_worker_after") is not None or p.get("fail_tasks")),
        event_counts=dict(report.get("event_counts") or {}), **worker_fields)
    out = {"record": record, "status": report["status"], "fault_events": report["events"],
           "summary": _safe_summary(_fault_summary, report)}
    if report["status"] == "failed":
        out["error"] = (f"{report['failed_tasks']} task(s) failed and {report['lost_tasks']} "
                        f"task(s) were lost")
    return out


def _fault_summary(report, max_ids=50):
    results = json.dumps(report["results"], sort_keys=True, default=str).encode()
    return {"n_tasks": report["n_tasks"], "completed_tasks": report["completed_tasks"],
            "failed_tasks": report["failed_tasks"], "lost_tasks": report["lost_tasks"],
            "retried_tasks": report["retried_tasks"], "failed_attempts": report["failed_attempts"],
            "worker_failures": report["worker_failures"],
            "workers_start": report["n_workers_start"], "workers_end": report["n_workers_end"],
            "recovered_tasks": len(report["recovered_task_ids"]),
            "failed_task_ids": list(report["failed_task_ids"])[:max_ids],
            "lost_task_ids": list(report["lost_task_ids"])[:max_ids],
            "results_checksum": hashlib.sha256(results).hexdigest()[:16]}


# ------------------------------------------------------------------ K-Means (Member 1)
KMEANS_DEFAULTS = {"n_clusters": 5, "max_iterations": 100, "tolerance": 1e-4}

# P8: when no chunk size is given, EVERY mode must use the same one. The engines' own defaults differ (sequential =
# the whole data set, parallel = data_size / n_workers), which made sequential / multiprocessing / Dask runs of the
# "same" experiment use different chunk sizes (e.g. 100,000 / 20,000 / 33,334) and broke the speedup comparison.
KMEANS_DEFAULT_CHUNKS = 20
KMEANS_MIN_CHUNK = 1_000


def default_kmeans_chunk_size(data_size):
    """Mode- and worker-independent default chunk size: about ``KMEANS_DEFAULT_CHUNKS`` chunks, never below
    ``KMEANS_MIN_CHUNK`` points and never above the data size."""
    data_size = int(data_size)
    return max(1, min(data_size, max(KMEANS_MIN_CHUNK, -(-data_size // KMEANS_DEFAULT_CHUNKS))))


def run_kmeans(cfg, progress_cb=None, stop_event=None):
    """data_size = number of points (synthetic investors, standardized, or the first data_size rows of ``dataset_path``).

    params (all optional): n_clusters (5), max_iterations (100), tolerance (1e-4), dataset_path (CSV of investors).
    Distributed mode only (Phase 3 / P3): kill_worker_after (seconds; kills one worker during the fit),
    max_retries (3) and retry_base_delay (0.0 = immediate) for the recovery of lost chunks.
    ``cfg.seed`` seeds BOTH the synthetic dataset and the initial centroids, so every mode of
    the same configuration starts from identical data and centroids. K-Means has no scheduling
    option, so ``cfg.scheduling`` is ignored and not recorded.
    """
    import time

    from kmeans_engine import kmeans_core
    from kmeans_engine.preprocessing import prepare_dataset
    from kmeans_engine.synthetic_data import generate_synthetic_investors
    from performance import make_record, profile_call
    from performance.adapters import kmeans_measurements

    if stop_event is not None and stop_event.is_set():
        return {"record": None, "status": "cancelled", "fault_events": []}

    p = cfg.params
    if cfg.chunk_size is None:                      # P8: same chunk size in every mode
        cfg.chunk_size = default_kmeans_chunk_size(cfg.data_size)
    n_clusters = p.get("n_clusters", KMEANS_DEFAULTS["n_clusters"])
    max_iterations = p.get("max_iterations", KMEANS_DEFAULTS["max_iterations"])
    tolerance = p.get("tolerance", KMEANS_DEFAULTS["tolerance"])
    kill_after = p.get("kill_worker_after")
    if kill_after is not None and cfg.mode != "distributed":
        raise ValueError("kill_worker_after needs the distributed mode (only Dask workers can be killed)")

    # Data and initial centroids are prepared BEFORE timing starts: only the fit is measured.
    t_data = time.perf_counter()
    dataset_path = p.get("dataset_path")
    if dataset_path:          # a CSV chosen in the GUI: the first data_size rows are used (data_size <= rows in the file)
        if not os.path.isfile(dataset_path):
            raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
        from kmeans_engine.data_loading import load_investors
        dataset = prepare_dataset(load_investors(dataset_path), n_rows=cfg.data_size)
    else:
        dataset = prepare_dataset(generate_synthetic_investors(cfg.data_size, seed=cfg.seed))
    centroids = kmeans_core.initialize_centroids(dataset.features, n_clusters, cfg.seed)
    data = dataset.features
    data_load_time = time.perf_counter() - t_data          # reported separately (timing contract), not in execution_time

    if cfg.mode == "sequential":
        from kmeans_engine.sequential import run_sequential_kmeans
        call = lambda **hooks: run_sequential_kmeans(data, centroids, max_iterations, tolerance,   # noqa: E731
                                                     chunk_size=cfg.chunk_size, **hooks)
    elif cfg.mode == "multiprocessing":
        from kmeans_engine.multiprocessing_engine import run_multiprocessing_kmeans
        call = lambda **hooks: run_multiprocessing_kmeans(data, centroids, cfg.n_workers,    # noqa: E731
                                                          cfg.chunk_size, max_iterations, tolerance, **hooks)
    elif cfg.mode == "distributed":
        from kmeans_engine.dask_engine import run_dask_kmeans
        _ensure_fault_tolerance_importable()
        from fault_tolerance import RetryPolicy
        policy = RetryPolicy(max_retries=p.get("max_retries", 3), base_delay=p.get("retry_base_delay", 0.0))
        call = lambda **hooks: run_dask_kmeans(data, centroids, cfg.n_workers,               # noqa: E731
                                               cfg.chunk_size, max_iterations, tolerance,
                                               retry_policy=policy, kill_worker_after=kill_after, **hooks)
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    # timed_phase: CPU / memory are measured over the engine's timed phase only (not pool / cluster start-up)
    run, perf = profile_call(call, timed_phase=True)

    # per-task / per-worker / overhead / CPU / memory figures the engine measured (same helper as record_from_kmeans)
    tasks_done, measured_fields = kmeans_measurements(run, perf)
    # A run that lost a worker (injected or not) is not a clean measurement: fault_injected keeps it out of the
    # speedup comparison, exactly like the fault-tolerance engine. The recovery time is reported separately.
    counts = getattr(run, "fault_counts", None) or {}
    faulted = bool(getattr(run, "fault_injected", False) or getattr(run, "recovered", False))
    record = make_record(
        "kmeans", cfg.mode, run.n_workers, cfg.data_size, run.execution_time,
        experiment=cfg.name, chunk_size=run.chunk_size, n_tasks=run.n_chunks,
        startup_time=run.startup_time, data_load_time=data_load_time,
        completed_tasks=tasks_done, failed_tasks=0, chunks=run.n_chunks,
        **measured_fields,
        # engine-specific result metadata (stored under record["extra"])
        inertia=float(run.inertia), iterations=int(run.iterations), converged=bool(run.converged),
        n_clusters=int(run.n_clusters), empty_cluster_events=int(run.empty_cluster_events),
        max_iterations=int(run.max_iterations), tolerance=float(run.tolerance), seed=cfg.seed,
        transfer_time=float(run.transfer_time), kmeans_mode=run.mode,
        dataset_checksum=run.dataset_checksum, initialization_checksum=run.initialization_checksum,
        inertia_history=[float(v) for v in run.inertia_history],
        fault_injected=faulted, retried_tasks=counts.get("retry", 0),
        recovered=bool(getattr(run, "recovered", False)),
        recovery_time=float(getattr(run, "recovery_time", 0.0)), recovery_rounds=int(getattr(run, "recovery_rounds", 0)),
    )
    if progress_cb is not None:        # the engines have no progress hook: report completion once
        progress_cb({"completed_tasks": run.n_chunks, "failed_tasks": 0, "progress": 1.0,
                     "elapsed": run.execution_time})
    return {"record": record, "status": "completed", "fault_events": list(getattr(run, "fault_events", []) or []),
            "summary": _safe_summary(_kmeans_summary, run, cfg)}


def _kmeans_summary(run, cfg):
    """Clustering outcome: centroids and cluster sizes, not the labels of every point."""
    import numpy as np

    return {"n_clusters": int(run.n_clusters), "inertia": float(run.inertia),
            "iterations": int(run.iterations), "converged": bool(run.converged),
            "empty_cluster_events": int(run.empty_cluster_events),
            "cluster_sizes": np.bincount(np.asarray(run.labels), minlength=int(run.n_clusters)).tolist(),
            "centroids": np.asarray(run.centroids, dtype=float).tolist(),
            "max_iterations": int(run.max_iterations), "tolerance": float(run.tolerance),
            "seed": cfg.seed, "dataset_checksum": run.dataset_checksum,
            "initialization_checksum": run.initialization_checksum,
            "recovered": bool(getattr(run, "recovered", False)),
            "recovery_time": float(getattr(run, "recovery_time", 0.0)),
            "fault_counts": dict(getattr(run, "fault_counts", {}) or {})}


ENGINES = {
    "monte_carlo": run_monte_carlo,
    "graph": run_graph,
    "fault_tolerance": run_fault_tolerance,
    "kmeans": run_kmeans,
}

GRAPH_ALGORITHMS = ("pagerank", "degree", "bfs", "shortest_path")


def register_engine(name, runner):
    """Add (or replace) an engine runner."""
    ENGINES[name] = runner
