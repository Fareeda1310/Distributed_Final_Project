"""Results screen tests: need a display (xvfb-run -a python -m pytest gui/tests), skipped otherwise.

Uses the REAL Experiment Manager / graph & monte_carlo engines (no mocks), same as test_adapter.py and
test_gui_smoke.py, so the data these tests see is exactly what the Results screen will see in practice.
"""

import time

import customtkinter as ctk
import pytest

tk = pytest.importorskip("tkinter")
try:
    _probe = tk.Tk()
    _probe.destroy()
except tk.TclError:
    pytest.skip("no display available", allow_module_level=True)

from gui.main_window import MainWindow                     # noqa: E402
from gui.services.controller import Controller              # noqa: E402
from gui.tests.conftest import GRAPH_FORM, wait_idle         # noqa: E402


def pump(app, sec=0.3):
    end = time.time() + sec
    while time.time() < end:
        app.update()
        time.sleep(0.01)


@pytest.fixture
def app(adapter):
    window = MainWindow(Controller(adapter))
    pump(window, 0.2)
    yield window
    window.close()


def run_sync(controller, form, wait=60):
    """Submit ``form`` through the controller (as the Configure screen would) and block until it ends."""
    result = controller.start_experiment(form)
    assert result.ok, result.message
    wait_idle(controller, wait)
    return controller.last_experiment_id


def all_label_text(widget):
    """Recursively collect the text of every CTkLabel under ``widget`` (plain CTkFrame.cget doesn't
    support "text", so we can't just blanket-call cget on every child)."""
    texts = []
    if isinstance(widget, ctk.CTkLabel):
        texts.append(str(widget.cget("text")))
    for child in widget.winfo_children():
        texts.extend(all_label_text(child))
    return texts


def wait_for(predicate, timeout=5.0, app=None):
    end = time.time() + timeout
    while time.time() < end:
        if app is not None:
            app.update()
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


# ====================================================================== empty state
def test_results_screen_starts_empty(app):
    rs = app.screens["results"]
    pump(app, 0.3)
    assert rs._history == []
    assert rs.history_summary.cget("text") == "No experiments stored yet."
    assert rs._current_id is None


def test_export_with_nothing_to_export_warns_instead_of_crashing(app, monkeypatch):
    rs = app.screens["results"]
    pump(app, 0.2)
    called = []
    monkeypatch.setattr(rs.ctx, "notify", lambda msg, level="info": called.append((msg, level)))
    rs._export("csv", scope="history")
    assert called and called[-1][1] == "warning"
    called.clear()
    rs._export("pdf", scope="comparison")
    assert called and called[-1][1] == "warning"


def test_details_tab_handles_missing_experiment(app):
    rs = app.screens["results"]
    rs._load_details("does-not-exist")
    assert wait_for(lambda: any("could not be found" in t for t in all_label_text(rs.details_scroll)), app=app)


# ====================================================================== history + details (one real run)
def test_history_and_details_after_a_real_run(app):
    exp_id = run_sync(app.controller, GRAPH_FORM)
    rs = app.screens["results"]
    rs.refresh_history()
    pump(app, 0.4)

    assert any(r["id"] == exp_id for r in rs._history)
    assert rs.history_summary.cget("text") == "1 of 1 experiment(s) shown."

    # engine filter narrows the table
    rs.engine_menu.set("Graph Analytics")
    rs._apply_filters()
    assert len(rs._filtered) == 1
    rs.engine_menu.set("All engines")
    rs._apply_filters()
    assert len(rs._filtered) == 1

    # status filter excludes everything (this run completed, not failed)
    rs.status_menu.set("Failed")
    rs._apply_filters()
    assert rs._filtered == []
    rs.status_menu.set("All statuses")
    rs._apply_filters()

    # opening details renders fact cards and no error banner
    rs._current_id = exp_id
    rs._load_details(exp_id)
    assert wait_for(lambda: "Loading" not in " ".join(all_label_text(rs.details_scroll)), app=app)
    texts = " ".join(all_label_text(rs.details_scroll)).upper()
    assert "COULD NOT BE FOUND" not in texts
    assert "WALL TIME" in texts or "EXECUTION TIME" in texts


# ====================================================================== comparison (sequential + parallel)
def test_comparison_finds_speedup_with_a_parallel_baseline(app):
    seq_form = {**GRAPH_FORM, "data_size": "1500"}
    par_form = {**GRAPH_FORM, "data_size": "1500", "mode": "multiprocessing", "n_workers": "2"}
    run_sync(app.controller, seq_form)
    run_sync(app.controller, par_form)

    rs = app.screens["results"]
    rs.refresh_history()
    pump(app, 0.4)
    assert len(rs._history) == 2

    rs.scope_menu.set("All saved experiments")
    rs._run_comparison()
    # Generous timeout: this follows two real (one multiprocessing) experiment runs, and on a busy
    # machine running the full suite back-to-back the process/thread pool teardown can be slow.
    assert wait_for(lambda: rs._comparison is not None, timeout=30.0, app=app)
    assert rs._comparison.groups, "expected at least one (engine, data size) group"
    group = rs._comparison.groups[0]
    assert group.has_sequential and group.has_parallel
    assert group.has_speedup, "a sequential + parallel run of the same size should yield a speedup"


def test_comparison_empty_scope_shows_a_reason_not_a_crash(app):
    rs = app.screens["results"]
    rs.scope_menu.set("This session")
    rs._run_comparison()
    assert wait_for(lambda: rs._comparison is not None, timeout=5.0, app=app)
    assert rs._comparison.n_rows == 0


# ====================================================================== export
def test_export_csv_writes_a_real_file(app, monkeypatch, tmp_path):
    run_sync(app.controller, GRAPH_FORM)
    rs = app.screens["results"]
    rs.refresh_history()
    pump(app, 0.4)

    out = tmp_path / "history.csv"
    monkeypatch.setattr("gui.screens.results_screen.filedialog.asksaveasfilename", lambda **_kw: str(out))
    rs._export("csv", scope="history")
    assert wait_for(lambda: out.exists(), timeout=5.0, app=app)
    assert out.stat().st_size > 0
