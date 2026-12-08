"""State model of the Live Monitor: turns EventBus payloads into display state. No Tk in here.

Honesty rules (see gui/GUI_INTEGRATION_GUIDE.md, section 5):

* ``progress`` / task counters are stored ONLY from ``experiment_progress`` events, which the engine
  itself publishes. If an engine never reports progress they stay ``None`` and the screen shows the real
  status + elapsed time instead of a percentage.
* Elapsed time is wall-clock time since ``experiment_started`` (timestamps carried by the events).
* CPU / memory series come from the psutil sampler events (one real sample per second).
* "Stage" is derived from real facts only (status, whether a progress report arrived, task counts).
* Fault events are only known to the engines after a run, so they are logged when the run completes.

``MonitorModel.apply(payload)`` returns the set of areas that changed so the screen refreshes just those:
``run`` (banner / status / stage), ``progress``, ``resources``, ``runs`` (session table), ``log``.
"""

import time
from collections import deque
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime

from .event_bus import Events
from .formatting import describe_fault_event

ACTIVE_STATUSES = ("created", "submitted", "running", "stopping")
TERMINAL_STATUSES = ("completed", "partial", "failed", "cancelled")
SERIES_LEN = 120
MAX_LOG_ENTRIES = 3000
MAX_TRACEBACK_LINES = 40
EPS = 1e-9


@dataclass
class LogEntry:
    ts: float
    level: str          # info | success | warning | error | detail
    text: str
    run_id: str = None


@dataclass
class RunView:
    run_id: str
    name: str = ""
    engine_key: str = ""
    engine_label: str = ""
    algorithm_label: str = ""
    size_label: str = "Data size"
    mode: str = ""
    data_size: int = None
    n_workers: int = None
    chunk_size: int = None
    scheduling: str = None
    repetitions: int = 1
    seed: int = None
    supports_progress: bool = False
    supports_stop: bool = True
    stop_note: str = ""
    status: str = "submitted"
    message: str = ""
    started_ts: float = None
    ended_ts: float = None
    # ---- reported by the engine (None = never reported)
    progress: float = None
    completed_tasks: int = None
    failed_tasks: int = None
    pending_tasks: int = None
    total_tasks: int = None
    active_workers: int = None
    workers_seen: int = None
    worker_failures: int = None
    retried_tasks: int = None
    repetition: int = 1
    # ---- outcome
    experiment_id: str = None
    error: str = None
    traceback: str = None
    wall_time: float = None
    fault_events: list = field(default_factory=list)
    # ---- live series (psutil / engine)
    cpu: deque = field(default_factory=lambda: deque(maxlen=SERIES_LEN))
    process_mem: deque = field(default_factory=lambda: deque(maxlen=SERIES_LEN))
    active_series: deque = field(default_factory=lambda: deque(maxlen=SERIES_LEN))
    system_mem_percent: float = None
    last_milestone: int = -1

    @property
    def display_name(self):
        return self.name or f"Run {self.run_id}"

    @property
    def is_active(self):
        return self.status in ACTIVE_STATUSES

    @property
    def is_terminal(self):
        return self.status in TERMINAL_STATUSES

    @property
    def has_progress(self):
        return self.progress is not None

    def elapsed(self, now=None):
        """Wall-clock seconds since the run started (frozen once the run ended)."""
        if self.started_ts is None:
            return None
        end = self.ended_ts if self.ended_ts is not None else (now if now is not None else time.time())
        return max(0.0, end - self.started_ts)

    @property
    def stage(self):
        """What the run is doing, from real facts only."""
        s = self.status
        if s in ("created", "submitted"):
            return "Submitted - waiting for the worker thread to start"
        if s == "stopping":
            return "Stopping - waiting for the running tasks to finish"
        if s == "completed":
            return "Finished"
        if s == "partial":
            return "Finished with partial results"
        if s == "failed":
            return "Failed"
        if s == "cancelled":
            return "Stopped by the user"
        if not self.supports_progress:
            return "Executing - this engine reports no granular progress"
        if not self.has_progress:
            return "Starting - waiting for the first report from the engine"
        done = (self.completed_tasks or 0) + (self.failed_tasks or 0)
        if self.progress >= 1.0 - EPS:
            return "All tasks finished - collecting and storing results"
        total = f"/{self.total_tasks}" if self.total_tasks else ""
        return f"Executing tasks ({done}{total} finished)"


def default_describe(config):
    return {"engine_label": config.get("engine") or "", "algorithm_label": config.get("algorithm") or "",
            "size_label": "Data size"}


class MonitorModel:
    """``describe(config_dict) -> {engine_label, algorithm_label, size_label}`` is supplied by the screen
    (it knows the engine catalogue); the model itself needs nothing from the backend."""

    def __init__(self, describe=default_describe, clock=time.time):
        self._describe, self._clock = describe, clock
        self.runs = {}
        self.order = []
        self.current_id = None
        self.log = []
        self._pending = []

    # ------------------------------------------------------------ accessors
    @property
    def current(self):
        return self.runs.get(self.current_id)

    def runs_in_order(self):
        return [self.runs[i] for i in self.order]

    def counts(self):
        out = {"running": 0, "completed": 0, "partial": 0, "failed": 0, "cancelled": 0}
        for run in self.runs.values():
            out["running" if run.is_active else run.status] += 1
        return out

    def take_new_log(self):
        entries, self._pending = self._pending, []
        return entries

    def add_log(self, level, text, run_id=None, ts=None):
        entry = LogEntry(ts if ts is not None else self._clock(), level, text, run_id)
        self.log.append(entry)
        if len(self.log) > MAX_LOG_ENTRIES:
            del self.log[:len(self.log) - MAX_LOG_ENTRIES]
        self._pending.append(entry)
        return entry

    def clear_log(self):
        self.log.clear()
        self._pending.clear()

    # ------------------------------------------------------------ event entry point
    def apply(self, payload):
        handler = {
            Events.EXPERIMENT_STARTED: self._on_started,
            Events.EXPERIMENT_STATUS_CHANGED: self._on_status,
            Events.EXPERIMENT_PROGRESS: self._on_progress,
            Events.MONITORING_UPDATE: self._on_monitoring,
            Events.EXPERIMENT_COMPLETED: self._on_completed,
            Events.EXPERIMENT_FAILED: self._on_failed,
            Events.EXPERIMENT_STOPPED: self._on_stopped,
        }.get(payload.get("event"))
        return handler(payload) if handler else set()

    # ------------------------------------------------------------ creating runs
    def _build_run(self, run_id, config, **extra):
        info = self._describe(config) or {}
        return RunView(
            run_id=run_id, name=config.get("name") or "", engine_key=config.get("engine") or "",
            engine_label=info.get("engine_label") or config.get("engine") or "",
            algorithm_label=info.get("algorithm_label") or "", size_label=info.get("size_label") or "Data size",
            mode=config.get("mode") or "", data_size=config.get("data_size"), n_workers=config.get("n_workers"),
            chunk_size=config.get("chunk_size"), scheduling=config.get("scheduling"),
            repetitions=config.get("repetitions") or 1, seed=config.get("seed"), **extra)

    def _register(self, run):
        self.runs[run.run_id] = run
        self.order.append(run.run_id)
        self.current_id = run.run_id

    def seed_from_controller(self, info, supports_progress=False, supports_stop=True, stop_note=""):
        """Adopt a run that started before this model existed (``controller.get_run_status``)."""
        if info is None or info["run_id"] in self.runs:
            return set()
        config = info["config"]
        config = asdict(config) if is_dataclass(config) else dict(config)
        try:
            started = datetime.fromisoformat(info["started_at"]).timestamp()
        except (KeyError, TypeError, ValueError):
            started = self._clock()
        run = self._build_run(info["run_id"], config, supports_progress=supports_progress,
                              supports_stop=supports_stop, stop_note=stop_note, status=info.get("status") or "running",
                              started_ts=started, message=info.get("message") or "")
        self._register(run)
        self.add_log("info", f"Attached to the run that is already in progress ({run.engine_label}).", run.run_id)
        return {"run", "progress", "resources", "runs", "log"}

    # ------------------------------------------------------------ event handlers
    def _on_started(self, p):
        run = self._build_run(p["run_id"], p.get("config") or {}, supports_progress=bool(p.get("supports_progress")),
                              supports_stop=bool(p.get("supports_stop", True)), stop_note=p.get("stop_note") or "",
                              status="submitted", started_ts=p.get("ts", self._clock()))
        self._register(run)
        label = run.engine_label + (f" - {run.algorithm_label}" if run.algorithm_label else "")
        self.add_log("info", f"Experiment started: {label}, mode {run.mode}, "
                             f"{run.size_label.lower()} {run.data_size:,}, {run.n_workers} worker(s), "
                             f"{run.repetitions} repetition(s).", run.run_id, p.get("ts"))
        if not run.supports_progress:
            self.add_log("detail", "This engine does not report granular progress: the monitor shows the "
                                   "real status and elapsed time only.", run.run_id, p.get("ts"))
        if run.stop_note:
            self.add_log("detail", f"Stop: {run.stop_note}", run.run_id, p.get("ts"))
        return {"run", "progress", "resources", "runs", "log"}

    def _on_status(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None:
            return set()
        status = p.get("status")
        run.status, run.message = status, p.get("message") or ""
        changed = {"run", "runs"}
        if status in TERMINAL_STATUSES and run.ended_ts is None:
            run.ended_ts = p.get("ts", self._clock())       # the terminal event adds the details/log
        elif status == "running":
            self.add_log("info", "Experiment is running.", run.run_id, p.get("ts"))
            changed.add("log")
        elif status == "stopping":
            self.add_log("warning", f"Stop requested. {run.message}".strip(), run.run_id, p.get("ts"))
            changed.add("log")
        return changed

    def _on_progress(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None or run.is_terminal:
            return set()
        raw = p.get("raw") or {}
        progress = p.get("progress")
        ts = p.get("ts")
        changed = {"progress"}

        if progress is not None:
            progress = max(0.0, min(1.0, float(progress)))
            if run.progress is not None and run.progress >= 1.0 - EPS and progress < run.progress - EPS:
                run.repetition += 1                          # progress restarts for each repetition
                run.last_milestone = -1
                self.add_log("info", f"Repetition {run.repetition} of {run.repetitions} started "
                                     f"(detected from the engine's progress restarting).", run.run_id, ts)
                changed.add("log")
            run.progress = progress
            milestone = int(progress * 10)
            if milestone > run.last_milestone and progress < 1.0 - EPS:
                run.last_milestone = milestone
                done, total = p.get("completed_tasks"), p.get("total_tasks")
                self.add_log("info", f"Progress {int(progress * 100)}% - {done}/{total} tasks completed, "
                                     f"{p.get('failed_tasks') or 0} failed.", run.run_id, ts)
                changed.add("log")

        failed_before = run.failed_tasks or 0
        for attr in ("completed_tasks", "failed_tasks", "pending_tasks", "total_tasks"):
            setattr(run, attr, p.get(attr))
        if (run.failed_tasks or 0) > failed_before:
            self.add_log("error", f"Task failure reported by the engine ({run.failed_tasks} failed so far).",
                         run.run_id, ts)
            changed.add("log")

        workers = p.get("active_workers")
        if workers is not None:
            run.active_workers = int(workers)
            run.active_series.append(float(workers))
            changed.add("resources")
        if raw.get("workers_seen") is not None:
            run.workers_seen = int(raw["workers_seen"])

        for attr, label, level in (("worker_failures", "Worker failure detected", "error"),
                                   ("retried_tasks", "Tasks re-scheduled after a failure", "warning")):
            value = raw.get("rescheduled_tasks") if attr == "retried_tasks" and raw.get("rescheduled_tasks") is not None else raw.get(attr)
            if value is None:
                continue
            before = getattr(run, attr) or 0
            setattr(run, attr, int(value))
            if int(value) > before:
                self.add_log(level, f"{label}: {int(value)} so far.", run.run_id, ts)
                changed.add("log")
        return changed

    def _on_monitoring(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None or run.is_terminal:
            return set()
        if p.get("source") == "psutil":
            if p.get("cpu_percent") is not None:
                run.cpu.append(float(p["cpu_percent"]))
            if p.get("process_memory_mb") is not None:
                run.process_mem.append(float(p["process_memory_mb"]))
            run.system_mem_percent = p.get("memory_percent")
        else:                                   # engine-reported values: only what it really measures
            if p.get("active_workers") is not None:
                run.active_workers = int(p["active_workers"])
            if p.get("workers_seen") is not None:
                run.workers_seen = int(p["workers_seen"])
        return {"resources"}

    def _finish(self, run, p, status):
        run.status = status
        run.experiment_id = p.get("experiment_id")
        if run.ended_ts is None:
            run.ended_ts = p.get("ts", self._clock())
        exp = p.get("experiment") or {}
        if exp.get("name"):
            run.name = exp["name"]
        run.fault_events = list(exp.get("fault_events") or [])
        run.wall_time = p.get("wall_time", exp.get("wall_time"))
        return exp

    def _on_completed(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None:
            return set()
        exp = self._finish(run, p, p.get("status") or "completed")
        run.error = exp.get("error")
        wall = f" in {run.wall_time:.2f}s" if run.wall_time is not None else ""
        if run.status == "partial":
            self.add_log("warning", f"Experiment finished with PARTIAL results{wall}"
                                    f"{': ' + run.error if run.error else ''}. Stored as {run.experiment_id}.",
                         run.run_id, p.get("ts"))
        else:
            self.add_log("success", f"Experiment completed{wall}. Stored as {run.experiment_id}.",
                         run.run_id, p.get("ts"))
        self._log_fault_events(run, p.get("ts"))
        return {"run", "progress", "resources", "runs", "log"}

    def _on_failed(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None:
            return set()
        self._finish(run, p, "failed")
        run.error, run.traceback = p.get("error"), p.get("traceback")
        self.add_log("error", f"Experiment FAILED: {run.error}", run.run_id, p.get("ts"))
        if run.traceback:
            for line in run.traceback.rstrip().splitlines()[-MAX_TRACEBACK_LINES:]:
                self.add_log("detail", line, run.run_id, p.get("ts"))
        if run.experiment_id:
            self.add_log("detail", f"The failed experiment was stored as {run.experiment_id}.", run.run_id, p.get("ts"))
        self._log_fault_events(run, p.get("ts"))
        return {"run", "progress", "resources", "runs", "log"}

    def _on_stopped(self, p):
        run = self.runs.get(p.get("run_id"))
        if run is None:
            return set()
        self._finish(run, p, "cancelled")
        stored = f" Partial data stored as {run.experiment_id}." if run.experiment_id else ""
        self.add_log("warning", f"Experiment stopped by the user.{stored}", run.run_id, p.get("ts"))
        self._log_fault_events(run, p.get("ts"))
        return {"run", "progress", "resources", "runs", "log"}

    def _log_fault_events(self, run, ts):
        if not run.fault_events:
            return
        self.add_log("warning", f"The engine recorded {len(run.fault_events)} fault-tolerance event(s) "
                                f"(known only after the run):", run.run_id, ts)
        for event in run.fault_events:
            self.add_log("detail", "  " + describe_fault_event(event), run.run_id, ts)