"""Find what triggers "Windows fatal exception: access violation" in the real-MainWindow results flow.

Put this file in the project root (next to the ``gui`` folder) and run:   python diag_crash.py

It replays the exact steps of test_real_main_window_results_flow... in a FRESH process per variant, each time
with one part of the Details page switched off, and prints which variants crash. Nothing here edits your code.
"""
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

# name -> parts to switch off
VARIANTS = [
    ("baseline (expected: crash)", []),
    ("CardGrid: columns without 'uniform'", ["charts", "table", "grid_no_uniform"]),
    ("CardGrid: equal fixed column widths", ["charts", "table", "grid_fixed"]),
    ("CardGrid: no uniform, charts+table ON", ["grid_no_uniform"]),
    ("CardGrid: fixed widths, charts+table ON", ["grid_fixed"]),
]


def pump(widget, sec):
    end = time.time() + sec
    while time.time() < end:
        widget.update()
        time.sleep(0.005)


def child(flags):
    import faulthandler
    faulthandler.enable()
    sys.path.insert(0, ROOT)
    import experiment_manager  # noqa: F401  (must be imported before numpy/pandas)
    import tkinter

    from gui.components import data_table, scrollbar_guard
    from gui.screens import results_screen as rs_mod
    from gui.adapters.experiment_manager_adapter import ExperimentManagerAdapter
    from gui.main_window import MainWindow
    from gui.services.controller import Controller
    from gui.tests.conftest import GRAPH_FORM, wait_idle

    if "charts" in flags:
        rs_mod._embed_line_chart = lambda *a, **k: None
        rs_mod._embed_bar_chart = lambda *a, **k: None
    if "table" in flags:
        data_table.DataTable.set_rows = lambda self, rows: None
    if "no_autowrap" in flags:
        rs_mod.autowrap = lambda *a, **k: None
    if "no_cardgrid" in flags:
        from gui.components import layout
        layout.CardGrid._on_configure = lambda self, event: None
    if "grid_no_uniform" in flags or "grid_fixed" in flags:
        from gui.components import layout

        def _relayout(self):
            cols = self._columns
            old = getattr(self, "_diag_cc", 0)
            width = getattr(self, "_last_width", None) or 0
            colw = self.min_width if width <= 0 else max(1, (width - self.gap * (cols - 1)) // cols)
            for i in range(max(cols, old)):
                if i >= cols:
                    self.grid_columnconfigure(i, weight=0, uniform="", minsize=0)
                elif "grid_fixed" in flags:
                    self.grid_columnconfigure(i, weight=0, uniform="", minsize=colw)
                else:
                    self.grid_columnconfigure(i, weight=1, uniform="", minsize=0)
            self._diag_cc = cols
            for index, widget in enumerate(self._children):
                row, col = divmod(index, cols)
                widget.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else self.gap, 0),
                            pady=(0 if row == 0 else self.gap, 0))
        layout.CardGrid._relayout = _relayout
    if "no_render" in flags:
        rs_mod.ResultsScreen._render_details = lambda self, exp: None
    if "guard" in flags:
        scrollbar_guard.uninstall()

    adapter = ExperimentManagerAdapter(results_dir=tempfile.mkdtemp() + "/results")
    try:
        app = MainWindow(Controller(adapter))
    except tkinter.TclError as exc:
        print("TCLERROR creating window:", exc)
        sys.exit(3)
    try:
        pump(app, 0.3)
        result = app.controller.start_experiment(GRAPH_FORM)
        assert result.ok, result.message
        wait_idle(app.controller, 60)
        app.navigate("results")
        rs = app.screens["results"]
        for _ in range(3):
            rs.refresh_history()
            pump(app, 0.4)
        if "empty_only" in flags:
            rs._render_details_empty("x")
            pump(app, 0.6)
        else:
            rs._load_details(app.controller.last_experiment_id)
            pump(app, 0.6)
        print("COMPLETED")
    finally:
        app.close()


def main():
    check = subprocess.run([sys.executable, "-c", "from gui.components import layout; "
                            "print(hasattr(layout.CardGrid, '_reflow_now'))"], cwd=ROOT, capture_output=True, text=True)
    print("new layout.py installed:", check.stdout.strip() or check.stderr.strip()[-200:])
    print(f"python {sys.version.split()[0]}; running {len(VARIANTS)} variants, one fresh process each...\n")
    for name, flags in VARIANTS:
        try:
            proc = subprocess.run([sys.executable, __file__, "--child", ",".join(flags)], cwd=ROOT,
                                  capture_output=True, text=True, timeout=180)
            out = (proc.stdout + proc.stderr)
            if "COMPLETED" in out and proc.returncode == 0:
                verdict = "ok"
            elif "access violation" in out:
                verdict = "CRASH (access violation)"
            elif "TCLERROR" in out:
                verdict = "window creation failed: " + out.split("TCLERROR", 1)[1].strip().splitlines()[0]
            else:
                verdict = f"failed, exit code {proc.returncode}: {out.strip().splitlines()[-1] if out.strip() else ''}"
        except subprocess.TimeoutExpired:
            verdict = "HUNG (timeout)"
        print(f"{name:38s} {verdict}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(set(filter(None, sys.argv[2].split(","))))
    else:
        main()