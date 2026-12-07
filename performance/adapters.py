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

# Version of the per-task / per-worker measurement contract a record was written under. Records written before
# task times, worker ids and worker busy time were collected carry no ``extra["measurement_schema"]`` at all, which
# is how a report can tell "stored by an older version, re-run to collect it" from "this engine does not report it".
MEASUREMENT_SCHEMA = 2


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
                  execution_time=float(execution_time), status=status, fault_injected=False,
                  extra={"measurement_schema": MEASUREMENT_SCHEMA})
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


def _monitor_extra(perf):
    """Extra record fields describing HOW the CPU / memory numbers were measured (``extra`` of the record).

    ``monitor_window_seconds``  the monitor's own start-to-stop window (always a little longer than the call);
    ``cpu_timer_resolution``    smallest step of the OS CPU-time counter (about 16 ms on Windows). Together they let
                                the report say exactly when a CPU percentage is below what the OS can measure.
    Only values the monitor really produced are stored; nothing is invented when ``perf`` is missing.
    """
    perf = perf or {}
    out = {}
    if perf.get("elapsed") is not None:
        out["monitor_window_seconds"] = perf["elapsed"]
    if perf.get("monitor_scope") is not None:
        out["monitor_scope"] = perf["monitor_scope"]       # "timed phase" | "whole call"
    if perf.get("cpu_timer_resolution") is not None:
        out["cpu_timer_resolution"] = perf["cpu_timer_resolution"]
    return out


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
        worker_task_counts={w["worker"]: w["tasks"] for w in workers if isinstance(w.get("tasks"), int)},
    )


def _normalise_mode(mode):
    mode = str(mode).lower()
    if mode in MODES:
        return mode
    return "distributed" if "dask" in mode or "distrib" in mode else "multiprocessing"


def worker_stats(task_records, compute_window):
    """Per-worker view of one run from the task records the workers reported.

    ``task_records``  ``[{"worker": "pid-N", "seconds": s}, ...]`` (the worker's own ``perf_counter`` reading and
                      its process id, taken INSIDE the worker).
    ``compute_window`` wall-clock seconds during which tasks could run (the engine's ``dispatch_wall_seconds``).

    Returns ``(task_times, busy, utilization)``. ``busy[w]`` = sum of the task times of worker ``w``;
    ``utilization[w]`` = busy / compute_window. Tasks that carry no worker id still count as task times but
    cannot be attributed, so they are left out of ``busy`` (never assigned to an invented worker).
    """
    task_times = [float(r["seconds"]) for r in task_records
                  if isinstance(r, dict) and isinstance(r.get("seconds"), (int, float)) and r["seconds"] >= 0]
    busy = {}
    for r in task_records:
        w = r.get("worker") if isinstance(r, dict) else None
        if w is not None and isinstance(r.get("seconds"), (int, float)) and r["seconds"] >= 0:
            busy[str(w)] = busy.get(str(w), 0.0) + float(r["seconds"])
    util = {}
    if compute_window and compute_window > 0:
        util = {w: min(b / compute_window, 1.0) if b / compute_window <= 1.0 + 1e-9 else b / compute_window
                for w, b in busy.items()}
    return task_times, busy, util


def worker_task_counts(task_records):
    """``{worker: number of tasks it executed}`` from the same task records ``worker_stats`` reads.

    Only tasks that carry a worker id are counted (a task without one is never assigned to an invented worker), so
    ``sum(counts.values())`` can be smaller than the number of tasks. Returns ``{}`` when nothing is attributable.
    """
    counts = {}
    for r in task_records or []:
        if isinstance(r, dict) and r.get("worker") is not None and isinstance(r.get("seconds"), (int, float)) \
                and r["seconds"] >= 0:
            counts[str(r["worker"])] = counts.get(str(r["worker"]), 0) + 1
    return counts


def _sum_present(measured, *names):
    values = [measured[n] for n in names if isinstance(measured.get(n), (int, float))]
    return sum(values) if values else None


def record_from_graph_result(result, data_size, perf=None, experiment=None, engine="graph_analytics"):
    """Result object of the graph engine (PageRank / degree / BFS / shortest path).

    ``perf`` is the dict returned by ``performance.profile_call`` (adds CPU and memory, which the graph engine does
    not measure itself). ``data_size`` is usually the number of nodes.

    Everything the engine measured is carried into the record (nothing is dropped, nothing is invented):

    * ``task_records`` (worker pid + seconds of every task, taken inside the worker) -> ``task_times``,
      ``avg/min/max_task_time``, ``worker_busy``, ``worker_utilization`` (busy / dispatch wall time) and
      ``load_imbalance`` (max/mean busy, only with two or more observed workers);
    * ``overhead["measured"]`` -> ``startup_time`` and the raw phase timers (``extra["measured_seconds"]``);
    * ``overhead["estimated"]`` -> ``communication_overhead`` (the engine's own estimate: dispatch wall time minus the
      best possible compute time; it also contains idle waiting and imbalance) and ``overhead_fraction``.

    Start-up: Dask creates its cluster OUTSIDE the timed region (``startup_time`` is separate, ``total_time`` =
    start-up + execution). The multiprocessing graph engine creates and closes its pool INSIDE the timed region, so
    its ``startup_time`` (pool creation) is already part of ``execution_time``: ``total_time`` equals
    ``execution_time`` and ``extra["startup_included_in_execution"]`` is True.
    """
    from .metrics import load_imbalance as _load_imbalance

    mode = _normalise_mode(getattr(result, "mode", "sequential"))
    n_workers = 1 if mode == "sequential" else max(1, int(getattr(result, "num_processes", 1) or 1))
    overhead = getattr(result, "overhead", None) or {}
    measured = overhead.get("measured", {}) or {}
    estimated = overhead.get("estimated", {}) or {}
    n_chunks = getattr(result, "num_chunks", None)
    task_records = list(getattr(result, "task_records", None) or [])
    execution = max(result.execution_time_seconds, 1e-9)

    fields = {}
    if mode == "multiprocessing":
        startup = measured.get("pool_create_seconds")
        in_exec = startup is not None
        if in_exec:
            fields["total_time"] = execution              # start-up is already inside the timed region
    else:
        startup = measured.get("cluster_create_seconds")
        in_exec = False

    tasks_done = n_chunks
    if mode != "sequential" and task_records:
        task_times, busy, util = worker_stats(task_records, measured.get("dispatch_wall_seconds"))
        tasks_done = len(task_times)
        fields.update(task_times=task_times, avg_task_time=sum(task_times) / len(task_times),
                      min_task_time=min(task_times), max_task_time=max(task_times))
        if busy:
            fields.update(worker_busy=busy, worker_utilization=util,
                          worker_task_counts=worker_task_counts(task_records))
            if len(busy) >= 2:
                fields["load_imbalance"] = _load_imbalance(list(busy.values()))

    comm = estimated.get("communication_overhead_seconds")
    if comm is None:
        comm = _sum_present(estimated, "first_dispatch_non_compute_seconds", "steady_state_non_compute_seconds")
    if mode != "sequential" and comm is not None:
        fields["communication_overhead"] = comm
        fields["overhead_fraction"] = comm / execution

    extra = dict(iterations=getattr(result, "iterations_run", None), chunks=n_chunks)
    if mode != "sequential":
        extra["startup_included_in_execution"] = in_exec
        extra["measured_seconds"] = {k: float(v) for k, v in measured.items()
                                     if k.endswith("_seconds") and isinstance(v, (int, float))}
        extra["estimated_seconds"] = {k: float(v) for k, v in estimated.items()
                                      if k.endswith("_seconds") and isinstance(v, (int, float))}
    extra.update(_monitor_extra(perf))

    return make_record(
        engine, mode, n_workers, data_size, execution,
        experiment=experiment, chunk_size=getattr(result, "chunk_size", None), n_tasks=tasks_done,
        startup_time=startup, completed_tasks=tasks_done, failed_tasks=0 if tasks_done is not None else None,
        **fields, **extra, **_perf_fields(perf),
    )


def kmeans_measurements(run, perf=None):
    """Everything a ``KMeansRun`` measured, as ``make_record`` fields: ``(tasks_done, fields)``.

    Shared by ``record_from_kmeans`` and the Experiment Manager's K-Means runner so both produce the same
    per-task / per-worker / overhead / CPU / memory figures (nothing is invented; sequential runs have no workers).
    ``tasks_done`` is the number of tasks the workers really ran (all iterations); for a sequential run it is the
    number of chunks.
    """
    from .metrics import load_imbalance as _load_imbalance

    mode = _normalise_mode(run.mode)
    execution = max(run.execution_time, 1e-9)
    records = list(getattr(run, "task_records", None) or [])
    wall = getattr(run, "dispatch_wall_seconds", None)
    tasks_done, fields = run.n_chunks, {}
    if mode != "sequential" and records:
        task_times, busy, util = worker_stats(records, wall)
        tasks_done = len(task_times)
        fields.update(task_times=task_times, avg_task_time=sum(task_times) / len(task_times),
                      min_task_time=min(task_times), max_task_time=max(task_times))
        if busy:
            fields.update(worker_busy=busy, worker_utilization=util, worker_task_counts=worker_task_counts(records))
            if len(busy) >= 2:
                fields["load_imbalance"] = _load_imbalance(list(busy.values()))
    non_compute = getattr(run, "non_compute_seconds", None)
    if mode != "sequential" and isinstance(non_compute, (int, float)):
        fields.update(communication_overhead=non_compute, overhead_fraction=non_compute / execution)
    measured = {}
    if mode != "sequential":
        measured = {k: float(v) for k, v in (("dispatch_wall_seconds", wall), ("transfer_seconds", run.transfer_time),
                                             ("non_compute_seconds", non_compute)) if isinstance(v, (int, float))}
    fields.update(measured_seconds=measured, **_monitor_extra(perf), **_perf_fields(perf))
    return tasks_done, fields


def record_from_kmeans(run, perf=None, experiment=None, engine="kmeans", data_load_time=None):
    """``kmeans_engine.driver.KMeansRun`` -> run record (Dask is mapped to "distributed")."""
    mode = _normalise_mode(run.mode)
    execution = max(run.execution_time, 1e-9)
    tasks_done, fields = kmeans_measurements(run, perf)
    return make_record(
        engine, mode, 1 if mode == "sequential" else run.n_workers, run.n_rows,
        execution, experiment=experiment, chunk_size=run.chunk_size,
        n_tasks=tasks_done, startup_time=run.startup_time, data_load_time=data_load_time,
        completed_tasks=tasks_done, failed_tasks=0,
        iterations=run.iterations, converged=run.converged, inertia=run.inertia,
        n_clusters=run.n_clusters, transfer_time=run.transfer_time, chunks=run.n_chunks,
        **fields,
    )
