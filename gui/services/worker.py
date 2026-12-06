"""Background execution: one worker thread per experiment + a psutil sampler.

Nothing here touches Tkinter. Everything the UI needs is published on the EventBus.
"""

import threading
import time
import traceback

import psutil

from .event_bus import Events

PROGRESS_MIN_INTERVAL = 0.1     # seconds; engines can report many times per second


class SystemSampler(threading.Thread):
    """Real system measurements (psutil) while a run is active -> ``monitoring_update`` (source="psutil")."""

    def __init__(self, bus, run_id, interval=1.0):
        super().__init__(name=f"sampler-{run_id}", daemon=True)
        self.bus, self.run_id, self.interval = bus, run_id, interval
        self._halt = threading.Event()
        psutil.cpu_percent(interval=None)       # prime: first call always returns 0.0

    def stop(self):
        self._halt.set()

    @staticmethod
    def sample():
        proc = psutil.Process()
        rss = 0
        try:
            for p in [proc] + proc.children(recursive=True):
                try:
                    rss += p.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except psutil.Error:
            pass
        vm = psutil.virtual_memory()
        return {"source": "psutil", "cpu_percent": psutil.cpu_percent(interval=None),
                "memory_mb": vm.used / 2 ** 20, "memory_percent": vm.percent,
                "process_memory_mb": rss / 2 ** 20, "process_cpu_percent": None,
                "active_workers": None, "workers_seen": None}

    def run(self):
        while not self._halt.wait(self.interval):
            try:
                payload = self.sample()
            except Exception:       # noqa: BLE001 - monitoring must never break a run
                continue
            payload.update(run_id=self.run_id, timestamp=time.time())
            self.bus.publish(Events.MONITORING_UPDATE, payload)


class ExperimentWorker(threading.Thread):
    """Runs ``adapter.submit_experiment`` and translates the outcome into events.

    ``on_status(run_id, status, message)`` and ``on_finished(run_id, outcome)`` are callbacks into the
    Controller (thread-safe there). ``on_finished`` is called BEFORE the terminal event is published so
    that the UI can start a new run as soon as it sees "completed".
    """

    def __init__(self, run_id, config, adapter, bus, stop_event, on_status, on_finished):
        super().__init__(name=f"experiment-{run_id}", daemon=True)
        self.run_id, self.config, self.adapter, self.bus = run_id, config, adapter, bus
        self.stop_event, self.on_status, self.on_finished = stop_event, on_status, on_finished
        self._last_progress = 0.0

    # engine progress_cb: runs in THIS thread
    def _progress(self, raw):
        now = time.monotonic()
        done = float(raw.get("progress", 0) or 0) >= 1.0
        if not done and now - self._last_progress < PROGRESS_MIN_INTERVAL:
            return
        self._last_progress = now
        raw = dict(raw)
        self.bus.publish(Events.EXPERIMENT_PROGRESS, {
            "run_id": self.run_id, "progress": raw.get("progress"),
            "completed_tasks": raw.get("completed_tasks"), "failed_tasks": raw.get("failed_tasks"),
            "pending_tasks": raw.get("pending_tasks"), "total_tasks": raw.get("total_tasks"),
            "elapsed": raw.get("elapsed"), "active_workers": raw.get("active_workers"), "raw": raw})
        if "cpu_percent" in raw or "memory_mb" in raw:
            self.bus.publish(Events.MONITORING_UPDATE, {
                "run_id": self.run_id, "timestamp": time.time(), "source": "engine",
                "cpu_percent": raw.get("cpu_percent"), "memory_mb": raw.get("memory_mb"),
                "memory_percent": None, "process_cpu_percent": raw.get("process_cpu_percent"),
                "process_memory_mb": None, "active_workers": raw.get("active_workers"),
                "workers_seen": raw.get("workers_seen")})

    def run(self):
        sampler = SystemSampler(self.bus, self.run_id)
        sampler.start()
        outcome = {"kind": "failed", "experiment": None, "error": None, "traceback": None}
        try:
            self.on_status(self.run_id, "running", "Experiment is running.")
            exp = self.adapter.submit_experiment(self.config, self._progress, self.stop_event)
            status = exp.get("status")
            outcome.update(experiment=exp, error=exp.get("error"))
            if status in ("completed", "partial"):
                outcome["kind"] = "completed"
            elif status == "cancelled":
                outcome["kind"] = "stopped"
            else:
                outcome["error"] = exp.get("error") or f"Experiment ended with status {status!r}."
        except BaseException as exc:    # noqa: BLE001 - never lose a failure inside a thread
            outcome.update(kind="failed", error=f"{type(exc).__name__}: {exc}",
                           traceback=traceback.format_exc())
        finally:
            sampler.stop()
            self._finish(outcome)

    def _finish(self, outcome):
        exp = outcome["experiment"]
        exp_id = exp["id"] if exp else None
        status = (exp or {}).get("status") or "failed"
        self.on_finished(self.run_id, {**outcome, "status": status, "experiment_id": exp_id})
        self.on_status(self.run_id, status, outcome["error"] or f"Experiment {status}.")
        base = {"run_id": self.run_id, "experiment_id": exp_id, "experiment": exp}
        if outcome["kind"] == "completed":
            self.bus.publish(Events.EXPERIMENT_COMPLETED, {**base, "status": status,
                                                           "wall_time": exp.get("wall_time")})
        elif outcome["kind"] == "stopped":
            self.bus.publish(Events.EXPERIMENT_STOPPED, base)
        else:
            self.bus.publish(Events.EXPERIMENT_FAILED, {**base, "error": outcome["error"],
                                                        "traceback": outcome["traceback"]})
