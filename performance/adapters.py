"""
Adapters: turn the result of ANY engine into one standard "run record" (flat
dict) so that analysis and charts work the same for K-Means, graph and Monte
Carlo. Engine owners only have to call one adapter - or build the record with
``make_record`` directly (see README, section "Connecting a new engine").

TIMING CONTRACT (the same meaning for every engine and mode):
    execution_time  compute phase only: everything after the workers are ready
    startup_time    one-off cost of starting the pool / cluster (0 for sequential)
    total_time      startup_time + execution_time
    data_load_time  generating / loading the input, measured outside the timed phase
"""

import math

RECORD_FIELDS = (
    "engine", "experiment", "mode", "scheduling", "n_workers", "data_size",
    "chunk_size", "n_tasks", "status", "fault_injected",
    "execution_time", "startup_time", "total_time", "data_load_time",
    "avg_cpu_percent", "peak_cpu_percent", "cpu_seconds", "cores_used",
    "peak_memory_mb", "memory_increase_mb", "memory_limit_mb", "memory_peak_ratio",
    "completed_tasks", "failed_tasks", "communication_overhead", "overhead_fraction",
    "load_imbalance", "avg_task_time", "min_task_time", "max_task_time",
    "task_times", "worker_busy", "worker_utilization", "task_records", "extra",
)
MODES = ("sequential", "multiprocessing", "distributed")
STATUSES = ("completed", "partial", "failed", "cancelled")


def make_record(engine, mode, n_workers, data_size, execution_time, **fields):
    """Standard run record. Unknown fields go to ``extra``; missing ones are None.

    mode: "sequential" | "multiprocessing" | "distributed"
    Raises ValueError for impossible values (zero / negative / infinite time,
    fewer than 1 worker, a sequential run with more than 1 worker, bad status).
    """
    if mode not in MODES:
        raise ValueError("mode must be sequential, multiprocessing or distributed")
    if (isinstance(execution_time, bool) or not isinstance(execution_time, (int, float))
            or not math.isfinite(execution_time) or execution_time <= 0):
        raise ValueError(f"execution_time must be a finite number > 0, got {execution_time!r}")
    if isinstance(n_workers, bool) or int(n_workers) != n_workers or n_workers < 1:
        raise ValueError(f"n_workers must be an integer >= 1, got {n_workers!r}")
    if mode == "sequential" and int(n_workers) != 1:
        raise ValueError("a sequential run has exactly 1 worker")
    status = fields.pop("status", None) or "completed"
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")

    record = {name: None for name in RECORD_FIELDS}
    record.update(engine=engine, mode=mode, n_workers=int(n_workers), data_size=data_size,
                  execution_time=float(execution_time), status=status, fault_injected=False, extra={})
    for key, value in fields.items():
        if key in record:
            record[key] = value
        else:
            record["extra"][key] = value

    if record["total_time"] is None and record["startup_time"] is not None:
        record["total_time"] = record["startup_time"] + record["execution_time"]
    if record["peak_memory_mb"] and record["memory_limit_mb"]:
        record["memory_peak_ratio"] = record["peak_memory_mb"] / record["memory_limit_mb"]
    return record


def _perf_fields(perf):
    """CPU / memory fields from a ``profile_call`` / monitor summary."""
    perf = perf or {}
    return dict(
        avg_cpu_percent=perf.get("avg_cpu_percent"), peak_cpu_percent=perf.get("peak_cpu_percent"),
        cpu_seconds=perf.get("cpu_seconds"), cores_used=perf.get("cores_used"),
        peak_memory_mb=perf.get("peak_memory_mb"), memory_increase_mb=perf.get("memory_increase_mb"),
    )


def record_from_monte_carlo(result, experiment=None):
    """Result dict of ``monte_carlo.run_simulation`` -> run record."""
    cfg, perf = result["config"], result["performance"]
    workers = result["workers"]["per_worker"]
    busy = {w["worker"]: w["busy_time"] for w in workers}
    util = {w["worker"]: w["utilization"] for w in workers}
    tasks = result["tasks"]
    injected = bool(cfg.get("fail_chunks")) or cfg.get("kill_worker_after") is not None

    return make_record(
        "monte_carlo", cfg["mode"], 1 if cfg["mode"] == "sequential" else perf["n_workers"],
        cfg["n_simulations"], perf["execution_time"], experiment=experiment,
        scheduling=cfg.get("scheduling"), chunk_size=cfg["chunk_size"], n_tasks=result["n_chunks"],
        status=result["status"], fault_injected=injected, startup_time=perf["startup_time"],
        avg_cpu_percent=perf["avg_cpu_percent"], peak_cpu_percent=perf["peak_cpu_percent"],
        peak_memory_mb=perf["peak_memory_mb"], memory_increase_mb=perf["memory_increase_mb"],
        completed_tasks=perf["completed_tasks"], failed_tasks=perf["failed_tasks"],
        communication_overhead=perf["communication_overhead"],
        overhead_fraction=perf["overhead_fraction"],
        load_imbalance=result["workers"]["load_imbalance"],
        avg_task_time=perf["avg_task_time"], min_task_time=perf["min_task_time"],
        max_task_time=perf["max_task_time"],
        task_times=[t["task_time"] for t in tasks if t["error"] is None],
        worker_busy=busy, worker_utilization=util,
    )


def _normalise_mode(mode):
    mode = str(mode).lower()
    if mode in MODES:
        return mode
    return "distributed" if "dask" in mode or "distrib" in mode else "multiprocessing"


def record_from_graph_result(result, data_size, perf=None, experiment=None, engine="graph_analytics"):
    """Result object of the graph engine (PageRank / degree / BFS / shortest path).

    ``perf`` is the dict returned by ``performance.profile_call`` (adds CPU and
    memory, which the graph engine does not measure itself). ``data_size`` is
    usually the number of nodes.

    Start-up is read from ``result.overhead["measured"]`` when the engine
    reports it (Dask: ``cluster_create_seconds``). The multiprocessing graph
    engine creates its pool INSIDE the timed region and does not report it
    separately, so for that mode ``startup_time`` stays None (see README).
    """
    mode = _normalise_mode(getattr(result, "mode", "sequential"))
    n_workers = 1 if mode == "sequential" else max(1, int(getattr(result, "num_processes", 1) or 1))
    measured = (getattr(result, "overhead", None) or {}).get("measured", {}) or {}
    n_chunks = getattr(result, "num_chunks", None)

    return make_record(
        engine, mode, n_workers, data_size, max(result.execution_time_seconds, 1e-9),
        experiment=experiment, chunk_size=getattr(result, "chunk_size", None), n_tasks=n_chunks,
        startup_time=measured.get("cluster_create_seconds"),
        completed_tasks=n_chunks, failed_tasks=0 if n_chunks is not None else None,
        iterations=getattr(result, "iterations_run", None), **_perf_fields(perf),
    )


def record_from_kmeans(run, perf=None, experiment=None, engine="kmeans", data_load_time=None):
    """``kmeans_engine.driver.KMeansRun`` -> run record (Dask is mapped to "distributed")."""
    mode = _normalise_mode(run.mode)
    return make_record(
        engine, mode, 1 if mode == "sequential" else run.n_workers, run.n_rows,
        max(run.execution_time, 1e-9), experiment=experiment, chunk_size=run.chunk_size,
        n_tasks=run.n_chunks, startup_time=run.startup_time, data_load_time=data_load_time,
        completed_tasks=run.n_chunks, failed_tasks=0,
        iterations=run.iterations, converged=run.converged, inertia=run.inertia,
        n_clusters=run.n_clusters, transfer_time=run.transfer_time, **_perf_fields(perf),
    )
