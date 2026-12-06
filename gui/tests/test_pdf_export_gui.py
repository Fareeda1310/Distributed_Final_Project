"""PDF export through the real Results screen (History tab and Comparison tab buttons).

Needs a display (``xvfb-run -a python -m pytest gui/tests``), skipped otherwise. Experiments are REAL but tiny
(graph analytics, 1500 nodes), exactly like test_results_screen.py; only the file dialog is replaced.
"""

import gc
import threading
import time

import pytest

tk = pytest.importorskip("tkinter")
try:
    _probe = tk.Tk()
    _probe.destroy()
except tk.TclError:
    pytest.skip("no display available", allow_module_level=True)

from gui import reports                                                   # noqa: E402
from gui.main_window import MainWindow                                     # noqa: E402
from gui.services.controller import Controller                             # noqa: E402
from gui.tests.conftest import GRAPH_FORM                                  # noqa: E402
from gui.tests.test_results_screen import pump, wait_for                    # noqa: E402

SEQ = {**GRAPH_FORM, "data_size": "1500"}
PAR = {**GRAPH_FORM, "data_size": "1500", "mode": "multiprocessing", "n_workers": "2"}


@pytest.fixture
def app(adapter):
    window = MainWindow(Controller(adapter))
    pump(window, 0.2)
    try:
        yield window
    finally:
        # Whatever the test did (including failing), leave nothing behind for the next one: stop a running
        # experiment, close the window, then finalise this window's Tk objects HERE, on the main thread. Left
        # for later, the garbage collector can run them inside another test's worker thread, where Tk waits
        # for a main loop that is not running ("main thread is not in main loop", or a stalled experiment).
        try:
            window.close()
        finally:
            gc.collect()


def run_and_pump(app, form, timeout=90):
    """Run ``form`` through the controller and wait for it WITH THE UI LOOP RUNNING (``run_sync`` sleeps the
    main thread, which is what makes a worker thread that finalises a Tk object hang until the timeout)."""
    controller = app.controller
    result = controller.start_experiment(form)
    assert result.ok, result.message
    end = time.time() + timeout
    while controller.is_busy and time.time() < end:
        app.update()
        time.sleep(0.02)
    if controller.is_busy:
        controller.shutdown(10)                 # do not leave a running experiment to poison the next test
        pytest.fail(f"experiment did not finish in {timeout} s (controller state: {controller.state})")
    pump(app, 0.2)
    controller.bus.dispatch_pending()
    return controller.last_experiment_id


@pytest.fixture
def screen_with_two_runs(app):
    ids = [run_and_pump(app, SEQ), run_and_pump(app, PAR)]
    rs = app.screens["results"]
    rs.refresh_history()
    pump(app, 0.4)
    assert len(rs._history) == 2
    return rs, ids


def choose_file(monkeypatch, path):
    monkeypatch.setattr("gui.screens.results_screen.filedialog.asksaveasfilename", lambda **_kw: str(path))


def capture_notifications(rs, monkeypatch):
    seen = []
    monkeypatch.setattr(rs.ctx, "notify", lambda msg, level="info": seen.append((msg, level)))
    return seen


def pdf_pages(path):
    pypdf = pytest.importorskip("pypdf")
    return [p.extract_text() for p in pypdf.PdfReader(str(path)).pages]


def test_history_export_pdf_writes_the_new_report_with_a_real_speedup(app, screen_with_two_runs, monkeypatch, tmp_path):
    rs, _ids = screen_with_two_runs
    out = tmp_path / "history.pdf"
    choose_file(monkeypatch, out)
    seen = capture_notifications(rs, monkeypatch)

    rs._export("pdf", scope="history")
    assert wait_for(lambda: any(level == "success" for _m, level in seen), timeout=60, app=app), seen

    assert out.read_bytes().startswith(b"%PDF")
    text = "\n".join(pdf_pages(out))
    assert "2 experiment(s)" in text
    assert "Speedup S = T_seq / T_par" in text                  # the new report (the legacy one has no formula note)
    assert "no baseline" not in text                             # a sequential run of the same size exists
    assert "Exported 2 experiment(s)" in seen[-1][0]


def test_history_export_pdf_honours_the_checked_rows(app, screen_with_two_runs, monkeypatch, tmp_path):
    rs, ids = screen_with_two_runs
    out = tmp_path / "one.pdf"
    choose_file(monkeypatch, out)
    seen = capture_notifications(rs, monkeypatch)
    monkeypatch.setattr(rs.history_table, "checked_keys", lambda: [ids[1]])     # only the parallel run

    rs._export("pdf", scope="history")
    assert wait_for(lambda: any(level == "success" for _m, level in seen), timeout=60, app=app), seen
    text = "\n".join(pdf_pages(out))
    assert "1 experiment(s)" in text
    assert "no baseline" in text                                  # its sequential partner was not selected: N/A, not invented


def test_comparison_export_pdf_exports_exactly_the_compared_experiments(app, screen_with_two_runs, monkeypatch,
                                                                         tmp_path):
    rs, _ids = screen_with_two_runs
    rs.scope_menu.set("All saved experiments")
    rs._run_comparison()
    assert wait_for(lambda: rs._comparison is not None, timeout=30, app=app)

    out = tmp_path / "comparison.pdf"
    choose_file(monkeypatch, out)
    seen = capture_notifications(rs, monkeypatch)
    rs._export("pdf", scope="comparison")
    assert wait_for(lambda: any(level == "success" for _m, level in seen), timeout=60, app=app), seen
    assert "2 experiment(s)" in "\n".join(pdf_pages(out))


def test_cancelling_the_save_dialog_exports_nothing_and_stays_quiet(app, screen_with_two_runs, monkeypatch, tmp_path):
    rs, _ids = screen_with_two_runs
    choose_file(monkeypatch, "")
    seen = capture_notifications(rs, monkeypatch)
    rs._export("pdf", scope="history")
    pump(app, 0.4)
    assert seen == [] and list(tmp_path.glob("*.pdf")) == []


def test_a_failing_export_is_reported_to_the_user(app, screen_with_two_runs, monkeypatch, tmp_path):
    rs, _ids = screen_with_two_runs
    choose_file(monkeypatch, tmp_path / "x.pdf")
    seen = capture_notifications(rs, monkeypatch)

    def boom(*_a, **_k):
        raise reports.ReportDependencyError("PDF export needs the 'reportlab' package. pip install reportlab")

    monkeypatch.setattr(reports, "export_pdf_report", boom)
    rs._export("pdf", scope="history")
    assert wait_for(lambda: any(level == "error" for _m, level in seen), timeout=10, app=app), seen
    message = seen[-1][0]
    assert message.startswith("Export failed") and "pip install reportlab" in message
    assert not (tmp_path / "x.pdf").exists()


def test_the_ui_stays_responsive_while_the_pdf_is_built_off_the_main_thread(app, screen_with_two_runs, monkeypatch,
                                                                             tmp_path):
    rs, _ids = screen_with_two_runs
    choose_file(monkeypatch, tmp_path / "slow.pdf")
    seen = capture_notifications(rs, monkeypatch)
    worker_threads = []

    def slow_export(experiments, path, **_kw):
        worker_threads.append(threading.current_thread())
        time.sleep(0.8)
        return path

    monkeypatch.setattr(reports, "export_pdf_report", slow_export)
    ticks, running = [], [True]

    def tick():
        if running[0]:
            ticks.append(time.time())
            app.after(40, tick)

    app.after(40, tick)
    rs._export("pdf", scope="history")
    try:
        assert wait_for(lambda: any(level == "success" for _m, level in seen), timeout=20, app=app), seen
    finally:
        running[0] = False
    assert worker_threads and worker_threads[0] is not threading.main_thread()
    assert len(ticks) >= 8, f"the event loop was blocked during the export ({len(ticks)} ticks in 0.8 s)"
