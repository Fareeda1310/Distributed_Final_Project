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

Every worker process (pool process, Dask worker, or the driver itself in sequential
mode) is limited to ONE BLAS thread with threadpoolctl, so the three modes are
compared fairly.
"""

import math
import os
import queue as queue_module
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
    warm_up,
    merge_partials,
    finalize_statistics,
)
from . import simulation_core
from .threads import limit_blas_threads, max_blas_threads, single_threaded


def _event_schema(event):
    """``{"category", "schema"}`` of the shared fault-event table (Phase 3 / P1); ``{}`` if that package is
    not importable (Monte Carlo must keep working on its own)."""
    try:
        import sys
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fault tolerance")
        if os.path.isdir(os.path.join(folder, "fault_tolerance")) and folder not in sys.path:
            sys.path.insert(0, folder)
        from fault_tolerance.events import SCHEMA_VERSION, category_of
        return {"category": category_of(event), "schema": SCHEMA_VERSION}
    except Exception:       # noqa: BLE001
        return {}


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
    allow_external_kill: bool = False            # must be True to kill a worker of a client passed in
    timeout: float = None                        # give up waiting after N seconds (parallel modes)

    def validate(self):
        def is_int(v):
            return isinstance(v, (int, np.integer)) and not isinstance(v, bool)

        def is_number(v):
            return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)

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

        if not is_number(self.initial_value) or not math.isfinite(self.initial_value) \
                or self.initial_value <= 0:
            raise ExperimentError("initial_value must be a finite positive number")

        if not is_number(self.skew) or not math.isfinite(self.skew) or self.skew < 0:
            raise ExperimentError("skew must be a finite number >= 0")

        if not self.confidence_levels or any(
                not is_number(c) or not 0 < c < 1 for c in self.confidence_levels):
            raise ExperimentError("confidence_levels must be values between 0 and 1")

        if self.timeout is not None and (
            not is_number(self.timeout)
            or not np.isfinite(self.timeout)
            or self.timeout <= 0
):
            raise ExperimentError("timeout must be a finite positive number of seconds")

        if self.kill_worker_after is not None:
            if self.mode != "distributed":
                raise ExperimentError("kill_worker_after only applies to the distributed mode")

            if not is_number(self.kill_worker_after) or not self.kill_worker_after > 0:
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
    """
    Collects task results and reports progress.

    Two different worker numbers are kept apart on purpose:
        workers_seen    distinct workers that have finished at least one task so far
        active_workers  workers executing a task RIGHT NOW (measured by each mode through
                        ``active_probe``; see the notes in the README for how)
    """

    HEARTBEAT = 0.2          # seconds between progress updates while no task finishes

    def __init__(self, total, progress_cb, stop_event, monitor, timeout=None):
        self.total = total
        self.progress_cb = progress_cb
        self.stop_event = stop_event
        self.monitor = monitor
        self.timeout = timeout
        self.results = []
        self.completed = 0
        self.failed = 0
        self.workers_seen = set()
        self.result_bytes = 0
        self.active_probe = lambda: 0
        self.active_source = "none"
        self.t0 = time.perf_counter()
        self._last_notify = 0.0

    def stopped(self):
        return self.stop_event is not None and self.stop_event.is_set()

    def timed_out(self, started):
        return self.timeout is not None and time.perf_counter() - started > self.timeout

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

    def heartbeat(self):
        """Refresh the GUI while long tasks are running (no task finished recently)."""

        if time.perf_counter() - self._last_notify >= self.HEARTBEAT:
            self.notify()

    def notify(self):
        self._last_notify = time.perf_counter()

        if self.progress_cb is None:
            return

        latest = self.monitor.latest() if self.monitor else None
        done = self.completed + self.failed

        try:
            active = int(self.active_probe())
        except Exception:       # noqa: BLE001  (monitoring must never break the run)
            active = 0

        self.progress_cb({
            "completed_tasks": self.completed,
            "failed_tasks": self.failed,
            "pending_tasks": self.total - done,
            "total_tasks": self.total,
            "progress": done / self.total if self.total else 1.0,
            "elapsed": time.perf_counter() - self.t0,
            "active_workers": active,                      # executing a task right now
            "active_workers_source": self.active_source,
            "workers_seen": len(self.workers_seen),        # took part so far
            "cpu_percent": latest[1] if latest else 0.0,   # system-wide
            "process_cpu_percent": latest[3] if latest else 0.0,
            "memory_mb": latest[2] if latest else 0.0,
        })


# ----------------------------------------------------------------------------
# Mode 1: sequential
# ----------------------------------------------------------------------------

def _exec_sequential(tasks, config, tracker, model, client):
    t0 = time.perf_counter()
    cancelled = False
    timed_out = False
    running = {"n": 0}
    tracker.active_probe = lambda: running["n"]
    tracker.active_source = "driver_process"

    with single_threaded(1):                       # one process AND one BLAS thread
        threads = max_blas_threads()

        for task in tasks:
            if tracker.stopped():
                cancelled = True
                break

            if tracker.timed_out(t0):
                timed_out = True
                break

            running["n"] = 1                       # the single worker is busy until the loop ends
            tracker.record(simulate_chunk(task))

        running["n"] = 0

    return {
        "startup_time": 0.0,
        "compute_time": time.perf_counter() - t0,
        "cancelled": cancelled,
        "timed_out": timed_out,
        "n_workers": 1,
        "blas_threads": threads,
        "fault_events": [],
    }


# ----------------------------------------------------------------------------
# Mode 2: multiprocessing
# ----------------------------------------------------------------------------

_MP_STATE = {"queue": None, "stop": None}          # per pool process, set by _mp_init


def _mp_init(model, barrier, results_queue, stop_flag, active_counter):
    """Runs once in every pool process: BLAS limit, warm-up, then wait until all are ready."""

    simulation_core._ACTIVE_COUNTER = active_counter
    _MP_STATE["queue"] = results_queue
    _MP_STATE["stop"] = stop_flag
    warm_up(model)                                  # also limits BLAS to one thread

    try:
        barrier.wait(timeout=120)
    except Exception:       # noqa: BLE001  (broken barrier must not kill the worker)
        pass


def _mp_ping(_):
    return os.getpid()


def _mp_blas_probe(_):
    return max_blas_threads()


def _mp_run_batch(tasks):
    """
    Static scheduling: one process runs its pre-assigned chunks. Every finished chunk is
    sent to the driver immediately (so progress updates per chunk) and the stop flag is
    checked between chunks (so Stop reacts after at most one chunk, not one whole batch).
    """

    results_queue, stop_flag = _MP_STATE["queue"], _MP_STATE["stop"]
    done = 0

    for task in tasks:
        if stop_flag.is_set():
            break

        results_queue.put(simulate_chunk(task))
        done += 1

    return done


def make_mp_pool(ctx, n, model):
    """Create the pool with its shared objects (also used directly by the tests)."""

    barrier = ctx.Barrier(n)
    results_queue = ctx.Queue()
    stop_flag = ctx.Event()
    active = ctx.Value("i", 0)
    pool = ctx.Pool(processes=n, initializer=_mp_init,
                    initargs=(model, barrier, results_queue, stop_flag, active))
    return pool, results_queue, stop_flag, active


def _failed_result(chunk_id, n, message):
    return {"chunk_id": chunk_id, "n": n, "partial": None, "error": message,
            "task_time": 0.0, "started": None, "finished": None, "worker": None}


def _exec_multiprocessing(tasks, config, tracker, model, client):
    import multiprocessing as mp

    n = config.n_workers
    ctx = mp.get_context()

    t_start = time.perf_counter()
    pool, results_queue, stop_flag, active = make_mp_pool(ctx, n, model)
    cancelled = False
    timed_out = False
    clean = False
    threads = 0

    tracker.active_probe = lambda: active.value        # tasks running right now = busy processes
    tracker.active_source = "pool_processes"

    try:
        pool.map(_mp_ping, range(n), chunksize=1)         # returns once the workers are ready
        threads = max(pool.map(_mp_blas_probe, range(n), chunksize=1))
        startup = time.perf_counter() - t_start

        t0 = time.perf_counter()

        if config.scheduling == "dynamic":
            # every free process takes the next chunk
            iterator = pool.imap_unordered(simulate_chunk, tasks, chunksize=1)
            received = 0

            while received < len(tasks):
                if tracker.stopped():
                    cancelled = True
                    break

                if tracker.timed_out(t0):
                    timed_out = True
                    break

                try:
                    item = iterator.next(timeout=0.1)
                except mp.TimeoutError:
                    tracker.heartbeat()
                    continue

                received += 1
                tracker.record(item)
        else:
            cancelled, timed_out = _static_multiprocessing(
                pool, results_queue, stop_flag, tasks, n, tracker, t0)

        compute = time.perf_counter() - t0
        clean = not (cancelled or timed_out)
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
        "timed_out": timed_out,
        "n_workers": n,
        "blas_threads": threads,
        "fault_events": [],
    }


def _static_multiprocessing(pool, results_queue, stop_flag, tasks, n, tracker, t0):
    """
    Static scheduling: chunks are assigned round-robin BEFORE execution, one fixed batch
    per process. Results are streamed back through a queue chunk by chunk.
    """

    batches = [tasks[j::n] for j in range(n) if tasks[j::n]]
    pending = [pool.apply_async(_mp_run_batch, (batch,)) for batch in batches]
    cancelled = timed_out = False
    received = 0

    def take(timeout):
        nonlocal received
        item = results_queue.get(timeout=timeout)
        received += 1
        tracker.record(item)

    while True:
        if tracker.stopped() and not stop_flag.is_set():
            cancelled = True
            stop_flag.set()                         # workers stop after their CURRENT chunk

        if tracker.timed_out(t0):
            timed_out = True
            stop_flag.set()

        try:
            take(0.1)
            continue
        except queue_module.Empty:
            tracker.heartbeat()

        if all(r.ready() for r in pending):
            break

    # every batch has returned: collect what is still in transit
    counts = []

    for batch, handle in zip(batches, pending):
        try:
            counts.append(handle.get())
        except Exception as exc:        # noqa: BLE001  (a batch crashed: its chunks are failed)
            counts.append(0)
            for task in batch:
                tracker.record(_failed_result(task[0], task[1], f"{type(exc).__name__}: {exc}"))

    expected = sum(counts)
    received_ok = sum(1 for r in tracker.results if r["error"] is None or r["started"] is not None)

    while received_ok < expected:
        try:
            item = results_queue.get(timeout=5)
        except queue_module.Empty:
            break

        tracker.record(item)
        received_ok += 1

    return cancelled, timed_out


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


def _dask_executing(dask_worker):
    """Runs ON a Dask worker: number of tasks it is executing at this moment."""

    state = getattr(dask_worker, "state", dask_worker)
    return len(state.executing)


class _FaultInjector(threading.Thread):
    """
    Fault-tolerance scenario: terminate one Dask worker while the computation runs,
    detect the failure through the scheduler, and record every step for the GUI.

    Event names match Member 7's FaultTolerantRunner (worker_killed, worker_lost,
    worker_joined, recovery_summary, kill_skipped) so the GUI can show both the same way.
    Only used on a cluster that this engine created itself (see run_simulation).
    """

    def __init__(self, client, delay, t_reference, chunk_of):
        super().__init__(daemon=True)
        self.client = client
        self.delay = delay
        self.t_reference = t_reference
        self.chunk_of = chunk_of
        self.events = []
        self.assigned_ids = []
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _log(self, event, **info):
        # category / schema come from the shared P1 event table (additive: old names and fields are unchanged)
        self.events.append({"event": event, "time": time.perf_counter() - self.t_reference,
                            "wall_clock": time.time(), **_event_schema(event), **info})

    def run(self):
        if self._cancel.wait(self.delay):
            return

        try:
            before = set(self.client.scheduler_info()["workers"])
            pids = self.client.run(os.getpid)
            victim, pid = sorted(pids.items())[0]
            keys = list(self.client.processing().get(victim, []))
            self.assigned_ids = sorted(self.chunk_of[k][0] for k in keys if k in self.chunk_of)

            self._log("worker_killed", worker=victim, pid=int(pid), workers_before=len(before),
                      tasks_assigned=self.assigned_ids)
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))

            detected = False
            deadline = time.time() + 30

            while time.time() < deadline and not self._cancel.is_set():
                current = set(self.client.scheduler_info()["workers"])

                if not detected and victim not in current:
                    detected = True
                    self._log("worker_lost", worker=victim, workers_now=len(current))

                if detected and len(current) >= len(before):
                    self._log("worker_joined", workers_now=len(current),
                              note="the nanny started a replacement worker")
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
    timed_out = False
    injector = None
    futures = []
    events = []

    try:
        n_workers = config.n_workers if own_cluster else len(client.scheduler_info()["workers"])
        client.wait_for_workers(n_workers, timeout=120)
        warm = client.run(warm_up, model)           # BLAS limit + numpy warm-up in EVERY worker
        threads = max((w["blas_threads"] for w in warm.values()), default=0)
        startup = time.perf_counter() - t_start

        # active workers = workers that are executing a task now (asked from the workers
        # themselves; if that fails we fall back to the scheduler's "assigned" view)
        probe_state = {"value": 0, "last": 0.0}

        def probe():
            if time.perf_counter() - probe_state["last"] < 0.25:
                return probe_state["value"]

            probe_state["last"] = time.perf_counter()

            try:
                busy = client.run(_dask_executing)
                probe_state["value"] = sum(1 for v in busy.values() if v > 0)
                tracker.active_source = "dask_worker_executing"
            except Exception:       # noqa: BLE001
                probe_state["value"] = sum(1 for v in client.processing().values() if v)
                tracker.active_source = "dask_scheduler_assigned"

            return probe_state["value"]

        tracker.active_probe = probe

        t0 = time.perf_counter()

        if config.scheduling == "static":
            futures = submit_static(client, dask_simulate_chunk, tasks)
        elif config.retries > 0:
            futures = run_with_retry(client, dask_simulate_chunk, tasks, retries=config.retries)
        else:
            futures = submit_tasks(client, dask_simulate_chunk, tasks)

        chunk_of = {f.key: (t[0], t[1]) for f, t in zip(futures, tasks)}

        if config.kill_worker_after is not None:
            injector = _FaultInjector(client, config.kill_worker_after, t0, chunk_of)
            injector.start()

        stream = iter_completed(futures)

        while not stream.is_empty():
            if tracker.stopped():
                cancelled = True
                client.cancel(futures)
                break

            if tracker.timed_out(t0):
                timed_out = True
                client.cancel(futures)
                break

            ready = stream.next_batch(block=False)

            if not ready:
                tracker.heartbeat()
                time.sleep(0.02)
                continue

            for future in ready:
                try:
                    result = future.result()
                except Exception as exc:       # noqa: BLE001  (worker lost too many times, ...)
                    chunk_id, n_sims = chunk_of[future.key]
                    result = _failed_result(chunk_id, n_sims, f"{type(exc).__name__}: {exc}")

                tracker.record(result)

        compute = time.perf_counter() - t0

        if injector is not None:
            injector.cancel()
            injector.join(timeout=5)
            events = _fault_summary(injector, tracker, compute)
    finally:
        if injector is not None:
            injector.cancel()

        if own_cluster:
            close_cluster(cluster, client)

    return {
        "startup_time": startup,
        "compute_time": compute,
        "cancelled": cancelled,
        "timed_out": timed_out,
        "n_workers": n_workers,
        "blas_threads": threads,
        "fault_events": events,
    }


def _fault_summary(injector, tracker, compute):
    """Add the recovery summary: which chunks of the killed worker were recovered."""

    events = list(injector.events)

    if not events:
        return [{"event": "kill_skipped", "time": compute,
                 "note": "computation finished before the kill delay"}]

    kill = next((e for e in events if e["event"] == "worker_killed"), None)
    lost = next((e for e in events if e["event"] == "worker_lost"), None)

    if kill:
        finished_ok = {r["chunk_id"] for r in tracker.results if r["error"] is None}
        assigned = injector.assigned_ids
        recovered = [i for i in assigned if i in finished_ok]

        if lost:
            lost["detection_delay"] = lost["time"] - kill["time"]

        events.append({
            "event": "recovery_summary", "time": compute,
            "tasks_assigned_to_failed_worker": len(assigned),
            "recovered": len(recovered),
            "not_recovered": len(assigned) - len(recovered),
            "detection_delay": None if lost is None else lost["detection_delay"],
            "tasks_completed_after_failure": sum(
                1 for r in tracker.results
                if r["error"] is None and r.get("finished") and r["finished"] > kill["wall_clock"]),
        })

    return events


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
            distributed mode creates and closes its own LocalCluster. The fault
            injection (kill_worker_after) refuses to run on a client passed in, because
            it would kill a worker of a cluster other code may be using, unless
            config.allow_external_kill is True.
        progress_cb: called as progress_cb(dict) after every finished task and about
            5 times per second while tasks run. Keys: completed_tasks, failed_tasks,
            pending_tasks, total_tasks, progress (0-1), elapsed, active_workers (running
            a task right now), workers_seen, cpu_percent (system-wide),
            process_cpu_percent, memory_mb. Runs in the thread that called run_simulation.
        stop_event: any object with ``is_set()`` (e.g. threading.Event); setting it
            stops the experiment early (status "cancelled").

    Returns:
        dict with "statistics", "performance", "tasks", "workers", "fault_events",
        "config" and "status" ("completed" | "partial" | "cancelled" | "failed").
        "unfinished_chunks" lists chunks that never ran (after Stop or a timeout).
    """

    config = config or SimulationConfig()
    config.validate()

    if config.kill_worker_after is not None and client is not None and not config.allow_external_kill:
        raise ExperimentError(
            "kill_worker_after would terminate a worker of the Dask client you passed in. "
            "Let the engine create its own cluster (client=None) or set "
            "allow_external_kill=True if that cluster is dedicated to the test.")

    _preload_infrastructure()       # one-time import cost must not be timed as "execution"
    monitor = ResourceMonitor().start()

    try:
        t0 = time.perf_counter()
        model = build_model(market, config.horizon_days, config.initial_value)
        sizes = build_chunks(config.n_simulations, config.chunk_size, config.n_workers, config.skew)
        failing = set(int(i) for i in config.fail_chunks)
        tasks = [(i, n, int(config.seed), model, i in failing) for i, n in enumerate(sizes)]
        creation_time = time.perf_counter() - t0

        tracker = _Tracker(len(tasks), progress_cb, stop_event, monitor, config.timeout)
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

    tracker.active_probe = lambda: 0
    tracker.notify()

    if run["cancelled"]:
        status = "cancelled"
    elif not good:
        status = "failed"
    elif tracker.failed or run["timed_out"]:
        status = "partial"
    else:
        status = "completed"

    performance = _performance(config, run, tracker, monitor, creation_time, aggregation_time)

    config_dict = asdict(config)
    config_dict["confidence_levels"] = list(config.confidence_levels)
    config_dict["fail_chunks"] = list(config.fail_chunks)

    seen_ids = {r["chunk_id"] for r in tracker.results}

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
        "unfinished_chunks": [t[0] for t in tasks if t[0] not in seen_ids],
        "timed_out": run["timed_out"],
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
        # ESTIMATE, not a direct network measurement: time the workers were NOT computing.
        # It contains task dispatch, serialisation / result transfer, load imbalance and
        # idle waiting, so it is an upper bound of the real communication cost.
        overhead = max(0.0, compute - busy / max(n_workers, 1))

    resources = monitor.summary()
    done = tracker.completed + tracker.failed

    return {
        # headline metric: everything except the one-time pool / cluster start-up
        "execution_time": creation_time + compute + aggregation_time,
        "total_time_with_startup": run["startup_time"] + creation_time + compute + aggregation_time,
        "startup_time": run["startup_time"],
        "task_creation_time": creation_time,
        "compute_phase_time": compute,
        "aggregation_time": aggregation_time,
        "n_workers": n_workers,
        "workers_seen": len(tracker.workers_seen),
        "completed_tasks": tracker.completed,
        "failed_tasks": tracker.failed,
        "pending_tasks": tracker.total - done,
        "total_tasks": tracker.total,
        "sum_task_time": busy,
        "avg_task_time": busy / len(task_times) if task_times else 0.0,
        "min_task_time": min(task_times) if task_times else 0.0,
        "max_task_time": max(task_times) if task_times else 0.0,
        "estimated_non_compute_overhead": overhead,
        # same value under the name the other modules already use (performance adapter);
        # it is an estimate / proxy, see the comment above
        "communication_overhead": overhead,
        "overhead_fraction": overhead / compute if compute > 0 else 0.0,
        "result_bytes": tracker.result_bytes,           # measured size of the returned partials
        "blas_threads_in_effect": run.get("blas_threads", 0),
        "avg_cpu_percent": resources["avg_cpu_percent"],             # system-wide
        "peak_cpu_percent": resources["peak_cpu_percent"],
        "avg_process_cpu_percent": resources["avg_process_cpu_percent"],   # driver + workers
        "peak_process_cpu_percent": resources["peak_process_cpu_percent"],
        "baseline_memory_mb": resources["baseline_memory_mb"],
        "peak_memory_mb": resources["peak_memory_mb"],               # driver + all child processes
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
                    "worst_final_value", "best_return", "best_final_value", "se_mean_return",
                    "se_probability_of_loss", "expected_final_value", "var_resolution_usd"):
            row[key] = stats[key]

        row["n_warnings"] = len(stats["warnings"])

        for level, value in stats["var"].items():
            row[f"var{_level_name(level)}_return"] = value["return"]
            row[f"var{_level_name(level)}_usd"] = value["usd"]

        for level, value in stats["expected_shortfall"].items():
            row[f"es{_level_name(level)}_usd"] = value["usd"]

    return row


def compare_results(results):
    """
    Compare experiments against the sequential run with the same number of simulations.

    speedup / efficiency use ``execution_time`` for BOTH sides (it excludes the one-time
    pool / cluster start-up, so it measures the algorithm, warmed up).
    speedup_with_startup uses ``total_time_with_startup`` for both sides instead.
    The two are never mixed. The statistical differences to the baseline are reported
    too (they should be ~0 for equal seed and chunk size).
    """

    from distributed_infrastructure import speedup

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
            row["speedup_basis"] = "execution_time (excludes start-up)"
            row["speedup"] = speedup(t1, tp)

            effective_workers = min(
                max(row["n_workers"], 1),
                max(row["n_chunks"], 1)
)

            if r["config"]["mode"] == "sequential":
              row["efficiency"] = 1.0
            elif effective_workers < 2:
              row["efficiency"] = float("nan")
              
            else:
              row["efficiency"] = row["speedup"] / effective_workers

            row["effective_workers"] = effective_workers

            t1s = base["performance"]["total_time_with_startup"]
            tps = r["performance"]["total_time_with_startup"]
            row["speedup_with_startup"] = speedup(t1s, tps) if tps > 0 else None

            if r["statistics"] and base["statistics"]:
                a, b = r["statistics"], base["statistics"]
                row["diff_mean_return"] = abs(a["mean_return"] - b["mean_return"])
                row["diff_prob_loss"] = abs(a["probability_of_loss"] - b["probability_of_loss"])
                first = sorted(a["var"])[0]
                row["diff_var_usd"] = abs(a["var"][first]["usd"] - b["var"][first]["usd"])

        rows.append(row)

    return rows
