"""
Runners: one small function per engine. Each takes the experiment config and
returns a dict:

    {"record": <run record (performance.make_record)>,
     "status": "completed" | "partial" | "failed" | "cancelled",
     "fault_events": [...]}

To connect a new engine write one function like ``run_monte_carlo``
and call ``register_engine("kmeans", my_function)``.
"""

import random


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
    return {"record": record_from_monte_carlo(result, experiment=cfg.name),
            "status": result["status"], "fault_events": result["fault_events"]}


# ------------------------------------------------------------------ Graph (Members 2 and 3)
def run_graph(cfg, progress_cb=None, stop_event=None):
    import graph_analytics as ga
    from performance import profile_call, record_from_graph_result

    algorithm = cfg.algorithm or "pagerank"
    p, w, chunk = cfg.params, cfg.n_workers, cfg.chunk_size
    # the graph is built BEFORE timing starts: only the algorithm is measured
    graph = ga.generate_synthetic_graph(cfg.data_size, avg_degree=p.get("avg_degree", 10),
                                        seed=cfg.seed)
    rng = random.Random(cfg.seed)
    nodes = list(graph.node_ids)
    sources = nodes[:min(p.get("n_sources", 50), len(nodes))]
    pairs = [(rng.choice(nodes), rng.choice(nodes)) for _ in range(p.get("n_pairs", 50))]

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
    record = record_from_graph_result(result, cfg.data_size, perf=perf, experiment=cfg.name,
                                      engine=f"graph_{algorithm}")
    return {"record": record, "status": record["status"], "fault_events": []}


# ------------------------------------------------------------------ Fault tolerance demo engine (Member 7)
def run_fault_tolerance(cfg, progress_cb=None, stop_event=None):
    """data_size = number of tasks. params: kill_worker_after, fail_tasks, max_retries."""
    from distributed_infrastructure import close_cluster, create_cluster
    from fault_tolerance import FaultTolerantRunner
    from fault_tolerance.sample_tasks import slow_square
    from performance import make_record

    p = cfg.params
    if cfg.mode != "distributed":
        raise ValueError("the fault_tolerance engine only supports the distributed mode")

    cluster, client = create_cluster(n_workers=cfg.n_workers)
    try:
        runner = FaultTolerantRunner(client, max_retries=p.get("max_retries", 3),
                                     timeout=p.get("timeout", 60))
        report = runner.run(slow_square, list(range(cfg.data_size)), scheduling=cfg.scheduling,
                            kill_worker_after=p.get("kill_worker_after"),
                            fail_tasks={int(k): v for k, v in p.get("fail_tasks", {}).items()},
                            progress_cb=progress_cb, stop_event=stop_event)
    finally:
        close_cluster(cluster, client)

    record = make_record(
        "fault_tolerance", "distributed", cfg.n_workers, cfg.data_size, max(report["elapsed"], 1e-9),
        experiment=cfg.name, scheduling=cfg.scheduling, n_tasks=report["n_tasks"],
        completed_tasks=report["completed_tasks"], failed_tasks=report["failed_tasks"],
        task_times=[r["task_time"] for r in report["task_records"]],
        lost_tasks=report["lost_tasks"], retried_tasks=report["retried_tasks"],
        worker_failures=report["worker_failures"], status=report["status"],
        fault_injected=bool(p.get("kill_worker_after") is not None or p.get("fail_tasks")))
    return {"record": record, "status": report["status"], "fault_events": report["events"]}


# ------------------------------------------------------------------ K-Means (Member 1)
def run_kmeans(cfg, progress_cb=None, stop_event=None):
    """data_size = number of points. params: n_clusters (5), max_iterations (100), tolerance (1e-4).

    The data is generated and prepared BEFORE timing (reported as data_load_time); the engine
    reports its own execution_time (fit loop) and startup_time (pool / cluster)."""
    import time

    from kmeans_engine import data_loading, kmeans_core, preprocessing
    from kmeans_engine.dask_engine import run_dask_kmeans
    from kmeans_engine.multiprocessing_engine import run_multiprocessing_kmeans
    from kmeans_engine.sequential import run_sequential_kmeans
    from performance import profile_call, record_from_kmeans

    p = cfg.params
    k, max_iter, tol = p.get("n_clusters", 5), p.get("max_iterations", 100), p.get("tolerance", 1e-4)

    t = time.perf_counter()
    frame = data_loading.load_synthetic_investors(cfg.data_size, cfg.seed)
    features = preprocessing.prepare_dataset(frame, cfg.data_size).features
    initial = kmeans_core.initialize_centroids(features, k, cfg.seed)
    data_load_time = time.perf_counter() - t

    calls = {
        "sequential": lambda: run_sequential_kmeans(features, initial, max_iter, tol),
        "multiprocessing": lambda: run_multiprocessing_kmeans(features, initial, cfg.n_workers,
                                                              cfg.chunk_size, max_iter, tol),
        "distributed": lambda: run_dask_kmeans(features, initial, cfg.n_workers, cfg.chunk_size, max_iter, tol),
    }
    if cfg.mode not in calls:
        raise ValueError(f"unknown K-Means mode {cfg.mode!r}")
    run, perf = profile_call(calls[cfg.mode])
    record = record_from_kmeans(run, perf=perf, experiment=cfg.name, data_load_time=data_load_time)
    return {"record": record, "status": "completed", "fault_events": []}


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
