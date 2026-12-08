"""GUI tests: need a display (on Linux CI use:  xvfb-run -a python -m pytest gui/tests). Skipped otherwise."""

import time

import pytest

tk = pytest.importorskip("tkinter")
try:
    _probe = tk.Tk()
    _probe.destroy()
except tk.TclError:
    pytest.skip("no display available", allow_module_level=True)

from gui.main_window import MainWindow  # noqa: E402
from gui.services.controller import Controller  # noqa: E402
from gui.tests.conftest import wait_idle  # noqa: E402


def pump(app, sec=0.3):
    end = time.time() + sec
    while time.time() < end:
        app.update()
        time.sleep(0.01)


@pytest.fixture
def app(adapter):
    window = MainWindow(Controller(adapter))
    pump(window, 0.3)
    yield window
    window.close()


def test_startup_and_sidebar_navigation(app):
    assert app.title() == "Distributed Processing Performance Analyzer"
    assert list(app.screens) == ["configure", "monitor", "results"]
    assert app.current_key == "configure"
    for key in ("monitor", "results", "configure"):
        app.sidebar.button(key).invoke()
        pump(app, 0.1)
        assert app.current_key == key and app.sidebar.active_key == key
    with pytest.raises(KeyError):
        app.navigate("nope")


def test_only_available_engines_are_offered(app):
    cs = app.screens["configure"]
    # K-Means and the fault-tolerance demo are real, registered engines, so every engine is offered
    assert [e.key for e in cs._available] == ["kmeans", "graph", "monte_carlo", "fault_tolerance"]
    assert cs.unavail.cget("text") == ""
    cs.select_engine("graph")
    assert [l for _, l in cs.engine.algorithms] == ["PageRank", "Degree centrality", "BFS", "Shortest path"]
    cs.select_engine("monte_carlo")
    assert cs.algo_fixed.cget("text").startswith("Operation:")


def test_inline_validation_and_start_blocked(app):
    cs = app.screens["configure"]
    cs.size_field.set("abc")
    cs.mode_var.set("multiprocessing")
    cs._on_change(True)
    cs.workers_field.set("0")
    result = cs.validate_now()
    assert not result.ok and "data_size" in result.errors and "n_workers" in result.errors
    assert cs.size_field.error_text and cs.workers_field.error_text
    assert cs.start() is None and not app.controller.is_busy


def test_inputs_follow_backend_capabilities(app):
    cs = app.screens["configure"]
    assert cs.workers_field.entry.cget("state") == "disabled"          # sequential -> 1 worker
    cs.mode_var.set("multiprocessing"); cs._on_change(True)
    assert cs.workers_field.entry.cget("state") == "normal"
    assert cs.sched_radios["static"].cget("state") == "disabled"       # graph ignores scheduling
    cs.select_engine("monte_carlo"); cs.mode_var.set("multiprocessing"); cs._on_change(True)
    assert cs.sched_radios["static"].cget("state") == "normal"
    cs.mode_var.set("distributed"); cs._on_change(True)
    assert "kill_worker_after" in cs._param_widgets


def test_reset_restores_defaults(app):
    cs = app.screens["configure"]
    cs.select_engine("monte_carlo"); cs.size_field.set("123"); cs.seed_field.set("9")
    cs.reset()
    assert cs.engine.key == "kmeans" and cs.seed_field.get() == "42" and cs.size_field.get() == "100,000"


def test_run_from_ui_locks_inputs_prevents_duplicates_and_completes(app):
    cs = app.screens["configure"]
    cs.select_engine("monte_carlo")
    cs.size_field.set("4,000,000")          # long enough (seconds) to observe the running state
    cs.chunk_field.set("500,000")
    pump(app, 0.4)
    start = cs.start()
    assert start.ok
    pump(app, 0.1)
    assert cs.start_btn.cget("state") == "disabled" and app.controller.is_busy
    assert not cs.controller.start_experiment(cs.collect_form()).ok
    end = time.time() + 120
    while app.controller.is_busy and time.time() < end:
        pump(app, 0.1)
    pump(app, 0.5)
    assert cs.state_label.cget("text") == "Completed" and cs.start_btn.cget("state") == "normal"
    rs = app.screens["results"]
    pump(app, 0.5)      # let the Results screen's background history/detail jobs finish
    assert rs._current_id == app.controller.last_experiment_id
    assert any(row["id"] == rs._current_id for row in rs._history)


def test_failed_run_shows_error(app, monkeypatch):
    from experiment_manager import runners
    monkeypatch.setitem(runners.ENGINES, "graph", lambda c, p=None, s=None: (_ for _ in ()).throw(OSError("disk")))
    cs = app.screens["configure"]
    cs.select_engine("graph")
    cs.size_field.set("500")
    assert cs.start().ok
    wait_idle(app.controller)
    pump(app, 0.5)
    assert cs.state_label.cget("text") == "Failed" and "disk" in cs.state_detail.cget("text")


def test_dataset_file_inspection_in_ui(app):
    cs = app.screens["configure"]
    cs.select_engine("graph")
    info = cs.inspect_file("data/financial_analytics_dataset/network_edges.csv")
    assert info["ok"] and "graph edge list" in cs.file_info.cget("text") and "WILL be used" in cs.file_info.cget("text")
    assert cs._param_widgets["dataset_dir"].get().endswith("financial_analytics_dataset")
    cs.select_engine("kmeans")            # another engine's file info is never kept
    assert "WILL be used" not in cs.file_info.cget("text")
    info = cs.inspect_file("data/financial_analytics_dataset/investors.csv")
    assert info["ok"] and cs._param_widgets["dataset_path"].get().endswith("investors.csv")
