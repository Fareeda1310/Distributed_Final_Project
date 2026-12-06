"""Controller: the single object screens use to talk to the backend.

Rules it enforces: one experiment at a time (duplicate submissions are rejected), input is validated
before anything starts, stop only where the backend really supports it, and every state change is
announced on the EventBus. Safe to call from the UI thread; thread-safe internally.
"""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from ..adapters.experiment_manager_adapter import AdapterError, ExperimentManagerAdapter
from .event_bus import EventBus, Events
from .worker import ExperimentWorker

IDLE, RUNNING, STOPPING = "idle", "running", "stopping"


@dataclass
class StartResult:
    ok: bool
    run_id: str = None
    message: str = ""
    errors: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


@dataclass
class StopResult:
    ok: bool
    message: str = ""


class Controller:
    def __init__(self, adapter=None, bus=None):
        self.adapter = adapter or ExperimentManagerAdapter()
        self.bus = bus or EventBus()
        self._lock = threading.RLock()
        self._state = IDLE
        self._run_id = None
        self._stop_event = None
        self._worker = None
        self._stop_support = None
        self._runs = {}              # run_id -> info dict (in-memory status of runs started by this GUI)
        self.last_experiment_id = None

    # ------------------------------------------------------------ state
    @property
    def state(self):
        return self._state

    @property
    def is_busy(self):
        return self._state != IDLE

    @property
    def current_run_id(self):
        return self._run_id

    # ------------------------------------------------------------ engines / validation (pass-through)
    def list_engines(self, only_available=False):
        return self.adapter.list_engines(only_available)

    def get_engine(self, key):
        return self.adapter.get_engine(key)

    def validate(self, form):
        result, _ = self.adapter.validate_config(form)
        return result

    # ------------------------------------------------------------ start / stop
    def start_experiment(self, form):
        with self._lock:
            if self._state != IDLE:
                return StartResult(False, message="An experiment is already running. Wait for it to "
                                                  "finish or stop it first.")
            result, config = self.adapter.validate_config(form)
            if not result.ok:
                first = next(iter(result.errors.values()))
                return StartResult(False, message=f"Invalid configuration: {first}",
                                   errors=result.errors, warnings=result.warnings)
            run_id = uuid.uuid4().hex[:8]
            self._state, self._run_id = RUNNING, run_id
            self._stop_event = threading.Event()
            self._stop_support = self.adapter.stop_support(config)
            self._runs[run_id] = {"run_id": run_id, "status": "created", "config": config,
                                  "started_at": datetime.now().isoformat(timespec="seconds"),
                                  "experiment_id": None, "error": None, "message": ""}
            stop = self._stop_support
            self._worker = ExperimentWorker(run_id, config, self.adapter, self.bus, self._stop_event,
                                            self._on_status, self._on_finished)
        from dataclasses import asdict
        self.bus.publish(Events.EXPERIMENT_STARTED, {
            "run_id": run_id, "config": asdict(config), "engine": config.engine, "mode": config.mode,
            "started_at": self._runs[run_id]["started_at"],
            "supports_progress": self.adapter.supports_progress(config.engine),
            "supports_stop": stop.supported, "stop_note": stop.note})
        self._on_status(run_id, "submitted", "Experiment submitted.")
        self._worker.start()
        return StartResult(True, run_id, "Experiment started.", warnings=result.warnings)

    def stop_experiment(self):
        with self._lock:
            if self._state == IDLE:
                return StopResult(False, "No experiment is running.")
            if self._state == STOPPING:
                return StopResult(True, "Stop already requested; waiting for running tasks to finish.")
            if not self._stop_support.supported:
                return StopResult(False, self._stop_support.note)
            self._state = STOPPING
            self._stop_event.set()
            run_id, note = self._run_id, self._stop_support.note
        self._on_status(run_id, "stopping", note)
        return StopResult(True, note)

    # ------------------------------------------------------------ callbacks from the worker thread
    def _on_status(self, run_id, status, message=""):
        with self._lock:
            info = self._runs.get(run_id)
            previous = info["status"] if info else None
            if info:
                if previous == status:
                    return
                info.update(status=status, message=message)
        self.bus.publish(Events.EXPERIMENT_STATUS_CHANGED, {
            "run_id": run_id, "status": status, "previous_status": previous, "message": message})

    def _on_finished(self, run_id, outcome):
        with self._lock:
            info = self._runs.get(run_id)
            if info:
                info.update(experiment_id=outcome["experiment_id"], error=outcome["error"],
                            finished=True)
            if outcome["experiment_id"]:
                self.last_experiment_id = outcome["experiment_id"]
            if run_id == self._run_id:
                self._state, self._stop_event = IDLE, None

    # ------------------------------------------------------------ status / results / history
    def get_run_status(self, run_id):
        with self._lock:
            info = self._runs.get(run_id)
            return None if info is None else dict(info)

    def get_experiment_status(self, experiment_id):
        return self.adapter.get_experiment_status(experiment_id)

    def get_result(self, experiment_id):
        return self.adapter.get_experiment_result(experiment_id)

    def get_history(self):
        return self.adapter.get_history()

    # ------------------------------------------------------------ lifecycle
    def shutdown(self, timeout=5.0):
        """Request stop of any running experiment and wait briefly for the worker."""
        with self._lock:
            worker, stop_event = self._worker, self._stop_event
        if worker is not None and worker.is_alive():
            if stop_event is not None:
                stop_event.set()
            worker.join(timeout)
        return not (worker is not None and worker.is_alive())
