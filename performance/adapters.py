"""
Adapters: turn the result of ANY engine into one standard "run record" (flat
dict) so that analysis and charts work the same for K-Means, graph and Monte
Carlo. Engine owners only have to call one adapter - or build the record with
``make_record`` directly (see README, section "Connecting a new engine").
"""

RECORD_FIELDS = (
    "engine", "experiment", "mode", "scheduling", "n_workers", "data_size",
    "chunk_size", "n_tasks", "execution_time", "startup_time",
    "avg_cpu_percent", "peak_cpu_percent", "peak_memory_mb", "memory_increase_mb",
    "completed_tasks", "failed_tasks", "communication_overhead", "overhead_fraction",
    "load_imbalance", "avg_task_time", "min_task_time", "max_task_time",
    "task_times", "worker_busy", "worker_utilization", "task_records", "extra",
)


def make_record(engine, mode, n_workers, data_size, execution_time, **fields):
    """Standard run record. Unknown fields go to ``extra``; missing ones are None.

    mode: "sequential" | "multiprocessing" | "distributed"
    """
    if mode not in ("sequential", "multiprocessing", "distributed"):
        raise ValueError("mode must be sequential, multiprocessing or distributed")
    record = {name: None for name in RECORD_FIELDS}
    record.update(engine=engine, mode=mode, n_workers=int(n_workers),
                  data_size=data_size, execution_time=float(execution_time), extra={})
    for key, value in fields.items():
        if key in record:
            record[key] = value
        else:
            record["extra"][key] = value
    return record


def record_from_monte_carlo(result, experiment=None):
    """Result dict of ``monte_carlo.run_simulation`` -> run record."""
    cfg, perf = result["config"], result["performance"]
    workers = result["workers"]["per_worker"]
    busy = {w["worker"]: w["busy_time"] for w in workers}
    util = {w["worker"]: w["utilization"] for w in workers}
    tasks = result["tasks"]

    return make_record(
        "monte_carlo", cfg["mode"], perf["n_workers"], cfg["n_simulations"],
        perf["execution_time"], experiment=experiment, scheduling=cfg.get("scheduling"),
        chunk_size=cfg["chunk_size"], n_tasks=result["n_chunks"],
        startup_time=perf["startup_time"],
        avg_cpu_percent=perf["avg_cpu_percent"], peak_cpu_percent=perf["peak_cpu_percent"],
        peak_memory_mb=perf["peak_memory_mb"], memory_increase_mb=perf["memory_increase_mb"],
        completed_tasks=perf["completed_tasks"], failed_tasks=perf["failed_tasks"],
        communication_overhead=perf["communication_overhead"],
        overhead_fraction=perf["overhead_fraction"],
        load_imbalance=result["workers"]["load_imbalance"],
        avg_task_time=perf["avg_task_time"], min_task_time=perf["min_task_time"],
        max_task_time=perf["max_task_time"],
        task_times=[t["task_time"] for t in tasks if t["error"] is None],
        worker_busy=busy, worker_utilization=util, status=result["status"],
    )


def record_from_graph_result(result, data_size, perf=None, experiment=None, engine="graph_analytics"):
    """Result object of the graph engine (PageRankResult / DegreeCentralityResult).

    ``perf`` is the dict returned by ``performance.profile_call`` (adds CPU and
    memory, which the graph engine does not measure itself). ``data_size`` is
    usually the number of nodes (or nodes + edges).
    """
    mode = getattr(result, "mode", "sequential")
    if mode not in ("sequential", "multiprocessing", "distributed"):
        mode = "distributed" if "dask" in str(mode).lower() else "multiprocessing"
    n_workers = max(1, int(getattr(result, "num_processes", 1) or 1))
    perf = perf or {}

    return make_record(
        engine, mode, n_workers, data_size, result.execution_time_seconds,
        experiment=experiment, chunk_size=getattr(result, "chunk_size", None),
        n_tasks=getattr(result, "num_chunks", None),
        avg_cpu_percent=perf.get("avg_cpu_percent"), peak_cpu_percent=perf.get("peak_cpu_percent"),
        peak_memory_mb=perf.get("peak_memory_mb"), memory_increase_mb=perf.get("memory_increase_mb"),
        iterations=getattr(result, "iterations_run", None),
    )
