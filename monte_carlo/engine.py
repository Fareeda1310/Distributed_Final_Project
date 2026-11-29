"""
Monte Carlo engine: runs the simulation in one of three execution modes.

    sequential       one process, one chunk after another          (baseline T1)
    multiprocessing  Python multiprocessing.Pool                    (CPU cores)
    distributed      Dask Distributed through Member 5's infrastructure

Flow of ``run_simulation``:

    config + market
        -> build_model          (Cholesky, drift, histogram range)       driver
        -> build_chunks         (split N simulations into tasks)         driver
        -> run mode             (tasks execute simulate_chunk)           workers
        -> merge_partials       (combine small summaries)                driver
        -> finalize_statistics  (mean, P(loss), VaR, ES, worst case)     driver
        -> result dict          (statistics + performance + per-task data)
"""

import os
import signal
import threading
import time
from dataclasses import dataclass, asdict

import numpy as np

from .config import (
    DEFAULT_INITIAL_VALUE,
    DEFAULT_HORIZON_DAYS,
    DEFAULT_CONFIDENCE_LEVELS,
    DEFAULT_SEED,
    DEFAULT_MC_CHUNK_SIZE,
    EXECUTION_MODES,
    SCHEDULING_MODES,
)
from .monitoring import ResourceMonitor
from .simulation_core import (
    build_model,
    simulate_chunk,
    simulate_batch,
    warm_up,
    merge_partials,
    finalize_statistics,
)


class ExperimentError(ValueError):
    """Invalid experiment configuration."""


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

@dataclass
class SimulationConfig:
    n_simulations: int = 1_000_000
    chunk_size: int = DEFAULT_MC_CHUNK_SIZE      # simulations per task
    n_workers: int = 4
    mode: str = "sequential"                     # sequential | multiprocessing | distributed
    scheduling: str = "dynamic"                  # dynamic | static  (parallel modes only)
    seed: int = DEFAULT_SEED
    horizon_days: int = DEFAULT_HORIZON_DAYS
    initial_value: float = DEFAULT_INITIAL_VALUE
    confidence_levels: tuple = DEFAULT_CONFIDENCE_LEVELS
    retries: int = 3                             # Dask: re-run a task after errors / worker loss
    skew: float = 0.0                            # >0 makes some chunks heavier (load-balance experiments)
    fail_chunks: tuple = ()                      # chunk ids that fail on purpose (failed-task counters)
    kill_worker_after: float = None              # Dask: terminate one worker N seconds after dispatch

    def validate(self):
        def is_int(v):
            return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

        for name in ("n_simulations", "chunk_size", "n_workers", "horizon_days"):
            value = getattr(self, name)

            if not is_int(value) or value <= 0:
                raise ExperimentError(f"{name} must be a positive integer")

        if not is_int(self.seed) or self.seed < 0:
            raise ExperimentError("seed must be a non-negative integer")

        if not is_int(self.retries) or self.retries < 0:
            raise ExperimentError("retries must be a non-negative integer")

        if self.mode not in EXECUTION_MODES:
            raise ExperimentError(f"mode must be one of {EXECUTION_MODES}")

        if self.scheduling not in SCHEDULING_MODES:
            raise ExperimentError(f"scheduling must be one of {SCHEDULING_MODES}")

        if not self.initial_value > 0:
            raise ExperimentError("initial_value must be positive")

        if not self.skew >= 0:
            raise ExperimentError("skew must be >= 0")

        if not self.confidence_levels or any(not 0 < c < 1 for c in self.confidence_levels):
            raise ExperimentError("confidence_levels must be values between 0 and 1")

        if self.kill_worker_after is not None:
            if self.mode != "distributed":
                raise ExperimentError("kill_worker_after only applies to the distributed mode")

            if not self.kill_worker_after > 0:
                raise ExperimentError("kill_worker_after must be positive")

            if self.scheduling == "static":
                raise ExperimentError(
                    "Static scheduling pins tasks to a worker, so they cannot be recovered "
                    "when it dies. Use dynamic scheduling for the fault-tolerance scenario."
                )


def _preload_infrastructure():
    """Import Member 5's package (and therefore Dask) once, before any timing starts."""

    import distributed_infrastructure  # noqa: F401


def build_chunks(n_simulations, chunk_size, n_workers=1, skew=0.0):
    """
    Split N simulations into chunk sizes (one chunk = one task).

    Uses Member 5's ``chunk_ranges``. With skew > 0 every n_workers-th chunk is
    (1 + skew) times heavier than the others, which creates a workload imbalance
    under static round-robin scheduling.
    """

    from distributed_infrastructure import chunk_ranges

    sizes = [stop - start for start, stop in chunk_ranges(n_simulations, chunk_size)]

    if skew > 0 and len(sizes) > 1:
        weights = np.array([1.0 + skew if i % n_workers == 0 else 1.0 for i in range(len(sizes))])
        scaled = np.maximum(np.floor(n_simulations * weights / weights.sum()).astype(np.int64), 1)

        while scaled.sum() != n_simulations:
            i = int(np.argmax(scaled))
            scaled[i] += 1 if scaled.sum() < n_simulations else -1

        sizes = [int(s) for s in scaled]

    return sizes


# ----------------------------------------------------------------------------
# Progress tracking shared by the three modes
# ----------------------------------------------------------------------------

class _Tracker:
    def __init__(self, total, progress_cb, stop_event, monitor):
        self.total = total
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.monitor = monitor
        self.results = []
        self.completed = 0
        self.failed = 0
        self.workers_seen = set()
        self.result_bytes = 0
        self.t0 = time.perf_counter()

    def stopped(self):
        return self.stop_event is not None and self.stop_event.is_set()

    def record(self, result):
        self.results.append(result)

        if result["error"] is None:
            self.completed += 1
            self.result_bytes += sum(
                v.nbytes for v in result["partial"].values() if isinstance(v, np.ndarray)
            )
        else:
            self.failed += 1

        if result.get("worker"):
            self.workers_seen.add(result["worker"])

        self.notify()

    def notify(self):
        if self.progress_cb is None:
            return

        latest = self.monitor.latest() if self.monitor else None
        done = self.completed + self.failed

        self.progress_cb({
            "completed_tasks": self.completed,
            "failed_tasks": self.failed,
            "total_tasks": self.total,
            "progress": done / self.total if self.total else 1.0,
            "elapsed": time.perf_counter() - self.t0,
            "active_workers": len(self.workers_seen),
            "cpu_percent": latest[1] if latest else 0.0,
            "memory_mb": latest[2] if latest else 0.0,
        })


# ----------------------------------------------------------------------------
# Mode 1: sequential
# ----------------------------------------------------------------------------

def _exec_sequential(tasks, config, tracker, model, client):
    t0 = time.perf_counter()
    cancelled = False

    for task in tasks:
        if tracker.stopped():
            cancelled = True
            break

        tracker.record(simulate_chunk(task))

    return {
        "startup_time": 0.0,
        "compute_time": time.perf_counter() - t0,
        "cancelled": cancelled,
        "n_workers": 1,
        "fault_events": [],
    }


# ----------------------------------------------------------------------------
# Mode 2: multiprocessing
# ----------------------------------------------------------------------------

def _mp_init(model, barrier):
    """Runs once in every pool process: warm numpy, then wait until all are ready."""

    warm_up(model)

    try:
        barrier.wait(timeout=120)
    except Exception:       # noqa: BLE001  (broken barrier must not kill the worker)
        pass


def _mp_ping(_):
    return os.getpid()


def _exec_multiprocessing(tasks, config, tracker, model, client):
    import multiprocessing as mp

    n = config.n_workers
    ctx = mp.get_context()

    t_start = time.perf_counter()
    barrier = ctx.Barrier(n)
    pool = ctx.Pool(processes=n, initializer=_mp_init, initargs=(model, barrier))
    cancelled = False
    clean = False

    try:
        pool.map(_mp_ping, range(n), chunksize=1)         # returns once the workers are ready
        startup = time.perf_counter() - t_start

        t0 = time.perf_counter()

        if config.scheduling == "dynamic":
            # every free process takes the next chunk
            iterator = pool.imap_unordered(simulate_chunk, tasks, chunksize=1)
            units = len(tasks)
        else:
            # static: chunks are assigned round-robin BEFORE execution, one fixed batch per process
            batches = [tasks[j::n] for j in range(n) if tasks[j::n]]
            iterator = pool.imap_unordered(simulate_batch, batches, chunksize=1)
            units = len(batches)

        received = 0

        while received < units:
            if tracker.stopped():
                cancelled = True
                break

            try:
                item = iterator.next(timeout=0.1)
            except mp.TimeoutError:
                continue

            received += 1

            for result in (item if config.scheduling == "static" else [item]):
                tracker.record(result)

        compute = time.perf_counter() - t0
        clean = not cancelled
    finally:
        if clean:
            pool.close()
        else:
            pool.terminate()

        pool.join()

    return {
        "startup_time": startup,
        "compute_time": compute,
        "cancelled": cancelled,
        "n_workers": n,
        "fault_events": [],
    }


# ----------------------------------------------------------------------------
# Mode 3: Dask distributed
# ----------------------------------------------------------------------------

def dask_simulate_chunk(task):
    """Same task as the other modes, but it also reports which Dask worker ran it."""

    result = simulate_chunk(task)

    try:
        from distributed import get_worker
        result["worker"] = get_worker().address
    except Exception:       # noqa: BLE001
        pass

    return result


class _FaultInjector(threading.Thread):
    """
    Fault-tolerance scenario: terminate one Dask worker while the computation runs,
    detect the failure through the scheduler, and record every step for the GUI.
    """

    def __init__(self, client, delay, t_reference):
        super().__init__(daemon=True)
        self.client = client
        self.delay = delay
        self.t_reference = t_reference
        self.events = []
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _log(self, event, **info):
        self.events.append({"event": event, "time": time.perf_counter() - self.t_reference,
                            "wall_clock": time.time(), **info})

    def run(self):
        if self._cancel.wait(self.delay):
            return

        try:
            before = set(self.client.scheduler_info()["workers"])
            pids = self.client.run(os.getpid)
            victim, pid = sorted(pids.items())[0]

            self._log("worker_killed", worker=victim, pid=int(pid), workers_before=len(before))
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))

            deadline = time.time() + 30
            while time.time() < deadline and not self._cancel.is_set():
                current = set(self.client.scheduler_info()["workers"])

                if victim not in current:
                    self._log("failure_detected", worker=victim, workers_now=len(current))
                    break

                time.sleep(0.05)
        except Exception as exc:        # noqa: BLE001
            self._log("fault_injection_error", error=f"{type(exc).__name__}: {exc}")


def _exec_distributed(tasks, config, tracker, model, client):
    from distributed_infrastructure import (
        create_cluster,
        close_cluster,
        submit_tasks,
        submit_static,
        run_with_retry,
        iter_completed,
    )

    cluster = None
    own_cluster = client is None
    t_start = time.perf_counter()

    if own_cluster:
        cluster, client = create_cluster(n_workers=config.n_workers)

    cancelled = False
    injector = None
    futures = []

    try:
        n_workers = config.n_workers if own_cluster else len(client.scheduler_info()["workers"])
        client.wait_for_workers(n_workers, timeout=120)
        client.run(warm_up, model)                         # import + warm numpy in every worker
        startup = time.perf_counter() - t_start

        t0 = time.perf_counter()

        if config.scheduling == "static":
            futures = submit_static(client, dask_simulate_chunk, tasks)
        elif config.retries > 0:
            futures = run_with_retry(client, dask_simulate_chunk, tasks, retries=config.retries)
        else:
            futures = submit_tasks(client, dask_simulate_chunk, tasks)

        chunk_of = {f.key: (t[0], t[1]) for f, t in zip(futures, tasks)}

        if config.kill_worker_after is not None:
            injector = _FaultInjector(client, config.kill_worker_after, t0)
            injector.start()

        stream = iter_completed(futures)

        while not stream.is_empty():
            if tracker.stopped():
                cancelled = True
                client.cancel(futures)
                break

            ready = stream.next_batch(block=False)

            if not ready:
                time.sleep(0.02)
                continue

            for future in ready:
                try:
                    result = future.result()
                except Exception as exc:       # noqa: BLE001  (worker lost too many times, ...)
                    chunk_id, n_sims = chunk_of[future.key]
                    result = {
                        "chunk_id": chunk_id, "n": n_sims, "partial": None,
                        "error": f"{type(exc).__name__}: {exc}", "task_time": 0.0,
                        "started": None, "finished": None, "worker": None,
                    }

                tracker.record(result)

        compute = time.perf_counter() - t0
        events = []

        if injector is not None:
            injector.cancel()
            injector.join(timeout=5)
            events = injector.events

            if not events:
                events = [{"event": "kill_skipped", "time": compute,
                           "note": "computation finished before the kill delay"}]
            else:
                kill = next((e for e in events if e["event"] == "worker_killed"), None)
                detect = next((e for e in events if e["event"] == "failure_detected"), None)

                if kill and detect:
                    detect["detection_delay"] = detect["time"] - kill["time"]

                if kill:
                    after = [r for r in tracker.results
                             if r["error"] is None and r.get("finished")
                             and r["finished"] > kill["wall_clock"]]
                    events.append({"event": "tasks_completed_after_failure",
                                   "time": compute, "count": len(after)})
    finally:
        if injector is not None:
            injector.cancel()

        if own_cluster:
            close_cluster(cluster, client)

    return {
        "startup_time": startup,
        "compute_time": compute,
        "cancelled": cancelled,
        "n_workers": n_workers,
        "fault_events": events,
    }


_RUNNERS = {
    "sequential": _exec_sequential,
    "multiprocessing": _exec_multiprocessing,
    "distributed": _exec_distributed,
}


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------

def run_simulation(market, config=None, client=None, progress_cb=None, stop_event=None):
    """
    Run one Monte Carlo experiment.

    Args:
        market: MarketModel (see market_model.load_market_data).
        config: SimulationConfig (defaults to 1M simulations, sequential).
        client: optional existing Dask client (e.g. the GUI's cluster). If None the
            distributed mode creates and closes its own LocalCluster.
        progress_cb: called as progress_cb(dict) after every finished task
            (completed / failed tasks, progress 0-1, CPU %, RAM, active workers).
            Runs in the thread that called run_simulation.
        stop_event: any object with ``is_set()`` (e.g. threading.Event); setting it
            stops the experiment early (status "cancelled").

    Returns:
        dict with "statistics", "performance", "tasks", "workers", "fault_events",
        "config" and "status" ("completed" | "partial" | "cancelled" | "failed").
    """

    config = config or SimulationConfig()
    config.validate()

    _preload_infrastructure()       # one-time import cost must not be timed as "execution"
    monitor = ResourceMonitor().start()

    try:
        t0 = time.perf_counter()
        model = build_model(market, config.horizon_days, config.initial_value)
        sizes = build_chunks(config.n_simulations, config.chunk_size, config.n_workers, config.skew)
        failing = set(int(i) for i in config.fail_chunks)
        tasks = [(i, n, int(config.seed), model, i in failing) for i, n in enumerate(sizes)]
        creation_time = time.perf_counter() - t0

        tracker = _Tracker(len(tasks), progress_cb, stop_event, monitor)
        run = _RUNNERS[config.mode](tasks, config, tracker, model, client)

        t0 = time.perf_counter()
        good = [r for r in tracker.results if r["error"] is None]
        statistics = None

        if good:
            merged = merge_partials(good)
            statistics = finalize_statistics(merged, model, config.confidence_levels)

        aggregation_time = time.perf_counter() - t0
    finally:
        monitor.stop()

    tracker.notify()

    if run["cancelled"]:
        status = "cancelled"
    elif not good:
        status = "failed"
    elif tracker.failed:
        status = "partial"
    else:
        status = "completed"

    performance = _performance(config, run, tracker, monitor, creation_time, aggregation_time)

    config_dict = asdict(config)
    config_dict["confidence_levels"] = list(config.confidence_levels)
    config_dict["fail_chunks"] = list(config.fail_chunks)

    return {
        "status": status,
        "config": config_dict,
        "n_chunks": len(tasks),
        "statistics": statistics,
        "performance": performance,
        "workers": _worker_stats(tracker.results, performance["compute_phase_time"]),
        "tasks": [
            {k: r[k] for k in ("chunk_id", "n", "task_time", "worker", "error")}
            for r in sorted(tracker.results, key=lambda r: r["chunk_id"])
        ],
        "fault_events": run["fault_events"],
        "resource_timeline": monitor.samples,
    }


def _performance(config, run, tracker, monitor, creation_time, aggregation_time):
    task_times = [r["task_time"] for r in tracker.results if r["error"] is None]
    busy = sum(task_times)
    compute = run["compute_time"]
    n_workers = run["n_workers"]

    if config.mode == "sequential":
        overhead = 0.0
    else:
        # time the workers were NOT computing: dispatch, serialisation, imbalance, idle waiting
        overhead = max(0.0, compute - busy / max(n_workers, 1))

    resources = monitor.summary()

    return {
        # headline metric: everything except the one-time pool / cluster start-up
        "execution_time": creation_time + compute + aggregation_time,
        "total_time_with_startup": run["startup_time"] + creation_time + compute + aggregation_time,
        "startup_time": run["startup_time"],
        "task_creation_time": creation_time,
        "compute_phase_time": compute,
        "aggregation_time": aggregation_time,
        "n_workers": n_workers,
        "completed_tasks": tracker.completed,
        "failed_tasks": tracker.failed,
        "total_tasks": tracker.total,
        "sum_task_time": busy,
        "avg_task_time": busy / len(task_times) if task_times else 0.0,
        "min_task_time": min(task_times) if task_times else 0.0,
        "max_task_time": max(task_times) if task_times else 0.0,
        "communication_overhead": overhead,
        "overhead_fraction": overhead / compute if compute > 0 else 0.0,
        "result_bytes": tracker.result_bytes,
        "avg_cpu_percent": resources["avg_cpu_percent"],
        "peak_cpu_percent": resources["peak_cpu_percent"],
        "baseline_memory_mb": resources["baseline_memory_mb"],
        "peak_memory_mb": resources["peak_memory_mb"],
        "memory_increase_mb": resources["memory_increase_mb"],
    }


def _worker_stats(results, compute_time):
    """Per-worker task count, busy time and utilisation, plus the load imbalance."""

    stats = {}

    for r in results:
        if r["error"] is not None or not r.get("worker"):
            continue

        w = stats.setdefault(r["worker"], {"worker": r["worker"], "tasks": 0,
                                           "simulations": 0, "busy_time": 0.0})
        w["tasks"] += 1
        w["simulations"] += r["n"]
        w["busy_time"] += r["task_time"]

    rows = sorted(stats.values(), key=lambda w: w["worker"])

    for w in rows:
        w["utilization"] = w["busy_time"] / compute_time if compute_time > 0 else 0.0

    if rows:
        mean_busy = sum(w["busy_time"] for w in rows) / len(rows)
        imbalance = max(w["busy_time"] for w in rows) / mean_busy if mean_busy > 0 else 1.0
    else:
        imbalance = 1.0

    return {"per_worker": rows, "load_imbalance": imbalance}


def _run_mode(mode):
    def runner(market, config=None, **kwargs):
        config = config or SimulationConfig()
        config = SimulationConfig(**{**asdict(config), "mode": mode})
        return run_simulation(market, config, **kwargs)

    runner.__doc__ = f"Run the simulation in '{mode}' mode (see run_simulation)."
    return runner


run_sequential = _run_mode("sequential")
run_multiprocessing = _run_mode("multiprocessing")
run_distributed = _run_mode("distributed")


# ----------------------------------------------------------------------------
# Results helpers (export + comparison between modes)
# ----------------------------------------------------------------------------

def _level_name(key):
    return f"{float(key) * 100:g}".replace(".", "_")


def flatten_result(result):
    """One flat row per experiment, ready for CSV export / pandas."""

    cfg = result["config"]
    perf = result["performance"]
    row = {
        "mode": cfg["mode"], "scheduling": cfg["scheduling"], "status": result["status"],
        "n_simulations": cfg["n_simulations"], "chunk_size": cfg["chunk_size"],
        "n_chunks": result["n_chunks"], "n_workers": perf["n_workers"], "seed": cfg["seed"],
        "horizon_days": cfg["horizon_days"], "skew": cfg["skew"],
    }

    row.update({k: v for k, v in perf.items() if k != "n_workers"})
    row["load_imbalance"] = result["workers"]["load_imbalance"]

    stats = result["statistics"]

    if stats:
        for key in ("mean_return", "std_return", "probability_of_loss", "worst_return",
                    "worst_final_value", "best_return", "se_mean_return",
                    "se_probability_of_loss", "expected_final_value"):
            row[key] = stats[key]

        for level, value in stats["var"].items():
            row[f"var{_level_name(level)}_return"] = value["return"]
            row[f"var{_level_name(level)}_usd"] = value["usd"]

        for level, value in stats["expected_shortfall"].items():
            row[f"es{_level_name(level)}_usd"] = value["usd"]

    return row


def compare_results(results):
    """
    Compare experiments: speed-up and efficiency against the sequential run with the
    same number of simulations, and the statistical difference to that baseline.
    """

    from distributed_infrastructure import speedup, efficiency

    baselines = {}

    for r in results:
        if r["config"]["mode"] == "sequential" and r["status"] == "completed":
            n = r["config"]["n_simulations"]
            current = baselines.get(n)

            if current is None or r["performance"]["execution_time"] < current["performance"]["execution_time"]:
                baselines[n] = r

    rows = []

    for r in results:
        row = flatten_result(r)
        base = baselines.get(r["config"]["n_simulations"])

        if base is not None and r["performance"]["execution_time"] > 0:
            t1 = base["performance"]["execution_time"]
            tp = r["performance"]["execution_time"]
            row["speedup"] = speedup(t1, tp)
            row["efficiency"] = efficiency(t1, tp, max(row["n_workers"], 1))

            if r["statistics"] and base["statistics"]:
                a, b = r["statistics"], base["statistics"]
                row["diff_mean_return"] = abs(a["mean_return"] - b["mean_return"])
                row["diff_prob_loss"] = abs(a["probability_of_loss"] - b["probability_of_loss"])
                first = sorted(a["var"])[0]
                row["diff_var_usd"] = abs(a["var"][first]["usd"] - b["var"][first]["usd"])

        rows.append(row)

    return rows
