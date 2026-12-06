"""Controller / worker tests.

Section 1 uses a small FAKE adapter (isolated unit tests of threading rules only).
Section 2 uses the REAL adapter and engines.
"""

import threading
import time

from experiment_manager import ExperimentConfig
from gui.adapters.experiment_manager_adapter import StopSupport, ValidationResult
from gui.services.controller import Controller
from gui.services.event_bus import Events
from gui.tests.conftest import GRAPH_FORM, MC_FORM, wait_idle


class FakeAdapter:
    def __init__(self, behaviour="ok", stop_supported=True):
        self.behaviour, self.stop_supported = behaviour, stop_supported
        self.gate = threading.Event()
        self.started = threading.Event()

    def validate_config(self, form):
        if form.get("bad"):
            return ValidationResult(False, {"data_size": "Enter a whole number."}), None
        return ValidationResult(True), ExperimentConfig(engine="graph", algorithm="degree")

    def stop_support(self, config):
        return StopSupport(self.stop_supported, "task" if self.stop_supported else "none", "note")

    def supports_progress(self, engine):
        return True

    def submit_experiment(self, config, progress_cb=None, stop_event=None):
        self.started.set()
        progress_cb({"progress": 0.5, "completed_tasks": 1, "total_tasks": 2, "elapsed": 0.1, "cpu_percent": 5.0,
                     "memory_mb": 10.0})
        if self.behaviour == "raise":
            raise RuntimeError("boom")
        end = time.time() + 5
        while not self.gate.is_set() and not stop_event.is_set() and time.time() < end:
            time.sleep(0.01)
        if stop_event.is_set():
            return {"id": "exp_x", "status": "cancelled", "error": None, "records": []}
        if self.behaviour == "failed":
            return {"id": "exp_x", "status": "failed", "error": "engine exploded", "records": []}
        return {"id": "exp_x", "status": "completed", "error": None, "records": [], "wall_time": 0.2}


def collect(c):
    events = []
    c.bus.subscribe(Events.ALL, events.append)
    return events


def names(events):
    return [e["event"] for e in events]


def test_duplicate_submission_rejected_while_running():
    fake = FakeAdapter()
    c = Controller(fake)
    events = collect(c)
    first = c.start_experiment({})
    assert first.ok and c.is_busy
    fake.started.wait(2)
    second = c.start_experiment({})
    assert not second.ok and "already running" in second.message
    fake.gate.set()
    wait_idle(c)
    assert names(events).count(Events.EXPERIMENT_STARTED) == 1
    assert c.start_experiment({}).ok          # allowed again afterwards
    wait_idle(c)


def test_invalid_form_never_starts():
    c = Controller(FakeAdapter())
    r = c.start_experiment({"bad": True})
    assert not r.ok and "data_size" in r.errors and not c.is_busy


def test_event_sequence_and_payloads_on_success():
    fake = FakeAdapter()
    c = Controller(fake)
    events = collect(c)
    run = c.start_experiment({})
    fake.gate.set()
    wait_idle(c)
    seq = names(events)
    assert seq[0] == Events.EXPERIMENT_STARTED and seq[-1] == Events.EXPERIMENT_COMPLETED
    assert Events.EXPERIMENT_PROGRESS in seq and Events.MONITORING_UPDATE in seq
    done = events[-1]
    assert done["run_id"] == run.run_id and done["experiment_id"] == "exp_x" and done["status"] == "completed"
    assert c.get_run_status(run.run_id)["status"] == "completed" and c.last_experiment_id == "exp_x"
    statuses = [e["status"] for e in events if e["event"] == Events.EXPERIMENT_STATUS_CHANGED]
    assert statuses == ["submitted", "running", "completed"]


def test_exception_in_backend_becomes_failed_event_and_frees_controller():
    c = Controller(FakeAdapter("raise"))
    events = collect(c)
    c.start_experiment({})
    wait_idle(c)
    failed = [e for e in events if e["event"] == Events.EXPERIMENT_FAILED][0]
    assert "boom" in failed["error"] and "Traceback" in failed["traceback"] and not c.is_busy


def test_backend_failed_status_becomes_failed_event():
    c = Controller(FakeAdapter("failed"))
    events = collect(c)
    c.start_experiment({})
    c.adapter.gate.set()
    wait_idle(c)
    failed = [e for e in events if e["event"] == Events.EXPERIMENT_FAILED][0]
    assert failed["error"] == "engine exploded" and failed["experiment_id"] == "exp_x"


def test_stop_flow_and_unsupported_stop():
    fake = FakeAdapter()
    c = Controller(fake)
    events = collect(c)
    assert not c.stop_experiment().ok                      # nothing running
    c.start_experiment({})
    fake.started.wait(2)
    assert c.stop_experiment().ok and c.state == "stopping"
    fake.gate.set()
    wait_idle(c)
    assert Events.EXPERIMENT_STOPPED in names(events)

    fake2 = FakeAdapter(stop_supported=False)
    c2 = Controller(fake2)
    c2.start_experiment({})
    fake2.started.wait(2)
    r = c2.stop_experiment()
    assert not r.ok and c2.state == "running"
    fake2.gate.set()
    wait_idle(c2)


def test_shutdown_stops_worker():
    fake = FakeAdapter()
    c = Controller(fake)
    c.start_experiment({})
    fake.started.wait(2)
    assert c.shutdown(5) and not c.is_busy


# ------------------------------------------------------------------ real backend
def test_real_graph_experiment_end_to_end(controller):
    events = collect(controller)
    r = controller.start_experiment(GRAPH_FORM)
    assert r.ok
    assert not controller.start_experiment(GRAPH_FORM).ok          # duplicate while running
    wait_idle(controller)
    done = [e for e in events if e["event"] == Events.EXPERIMENT_COMPLETED][0]
    assert done["experiment"]["records"][0]["engine"] == "graph_degree"
    started = [e for e in events if e["event"] == Events.EXPERIMENT_STARTED][0]
    assert started["supports_progress"] is False
    assert Events.EXPERIMENT_PROGRESS not in names(events)         # graph reports no progress: none fabricated
    assert controller.get_result(done["experiment_id"])["status"] == "completed"
    assert controller.get_history()[0]["id"] == done["experiment_id"]


def test_real_monte_carlo_reports_real_progress(controller):
    events = collect(controller)
    assert controller.start_experiment(MC_FORM).ok
    wait_idle(controller)
    progress = [e for e in events if e["event"] == Events.EXPERIMENT_PROGRESS]
    assert progress and progress[-1]["progress"] == 1.0 and progress[-1]["total_tasks"] == 4
    assert any(e["event"] == Events.MONITORING_UPDATE and e["source"] == "engine" for e in events)


def test_real_engine_error_is_reported_as_failure(controller, monkeypatch):
    from experiment_manager import runners

    def broken(cfg, progress_cb=None, stop_event=None):
        raise ValueError("engine blew up")
    monkeypatch.setitem(runners.ENGINES, "graph", broken)         # isolated fault injection into the registry
    events = collect(controller)
    assert controller.start_experiment(GRAPH_FORM).ok
    wait_idle(controller)
    failed = [e for e in events if e["event"] == Events.EXPERIMENT_FAILED][0]
    assert "engine blew up" in failed["error"] and failed["experiment_id"]


def test_real_monte_carlo_can_be_stopped(controller):
    events = collect(controller)
    form = {**MC_FORM, "data_size": "20000000", "chunk_size": "100000"}
    assert controller.start_experiment(form).ok
    time.sleep(1.0)
    assert controller.stop_experiment().ok
    wait_idle(controller, 120)
    assert Events.EXPERIMENT_STOPPED in names(events)
