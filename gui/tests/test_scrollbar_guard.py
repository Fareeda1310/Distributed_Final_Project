"""Regression tests for the native crash "Windows fatal exception: access violation" in
``update_idletasks -> CTkScrollbar._draw -> CTkScrollbar.set -> update_idletasks -> ...`` (see scrollbar_guard).

Nesting is measured where it actually happens, ``CTkCanvas.update_idletasks`` called from a scrollbar draw,
so the probe works with or without the guard installed and the same tests can fail without it.
"""

import os
import subprocess
import sys
import time

import customtkinter as ctk
import pytest
from customtkinter.windows.widgets.core_rendering import CTkCanvas

from gui.components import scrollbar_guard
from gui.tests.conftest import GRAPH_FORM, ROOT, wait_idle

tk = pytest.importorskip("tkinter")


def pump(widget, sec=0.3):
    end = time.time() + sec
    while time.time() < end:
        widget.update()
        time.sleep(0.005)


@pytest.fixture
def root():
    try:
        window = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"no display available: {exc}")
    window.geometry("700x500")
    yield window
    window.destroy()


@pytest.fixture(autouse=True)
def _restore_guard():
    yield
    scrollbar_guard.install()          # whatever a test did, later tests/modules get the real configuration


@pytest.fixture
def nesting(monkeypatch):
    """Deepest nesting of scrollbar flushes (``CTkScrollbar._canvas.update_idletasks`` inside another one)."""
    state = {"now": 0, "max": 0}
    real = CTkCanvas.update_idletasks

    def counting(self):
        if not isinstance(self.master, ctk.CTkScrollbar):
            return real(self)
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        try:
            return real(self)
        finally:
            state["now"] -= 1

    monkeypatch.setattr(CTkCanvas, "update_idletasks", counting)
    return state


def fill(frame, rows=60):
    for child in frame.winfo_children():
        child.destroy()
    for _ in range(rows):
        ctk.CTkFrame(frame, height=24).pack(fill="x", pady=2)


# ============================================================ installation (the real app must be guarded)
def test_importing_gui_components_installs_the_guard():
    """A fresh interpreter that only imports ``gui.components`` (as every screen does) must be guarded; this is
    what failed in the field when the guard depended on a hand-edited MainWindow."""
    code = ("import gui.components, sys; from gui.components import scrollbar_guard as g; "
            "sys.exit(0 if g.is_installed() else 1)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_install_is_idempotent_and_reversible():
    scrollbar_guard.install()
    scrollbar_guard.install()
    assert scrollbar_guard.is_installed()
    scrollbar_guard.uninstall()
    assert not scrollbar_guard.is_installed()
    scrollbar_guard.install()
    assert ctk.CTkScrollbar._draw is scrollbar_guard._guarded_draw


def test_customtkinter_still_has_the_flush_the_guard_exists_for():
    """If a CustomTkinter upgrade removes the flush, the guard (and this assumption) should be reviewed."""
    import inspect
    assert "update_idletasks" in inspect.getsource(scrollbar_guard._original_draw)


# ============================================================ nested callbacks, deterministic
def test_nested_set_is_queued_then_drawn_with_its_latest_values(root, monkeypatch):
    a = ctk.CTkScrollbar(root)
    b = ctk.CTkScrollbar(root)
    drawn, active = [], []
    real = scrollbar_guard._original_draw

    def fake(self, no_color_updates=False):
        active.append(self)
        assert len(active) == 1, "a scrollbar drew inside another scrollbar's draw"
        drawn.append((self, self._start_value, self._end_value))
        if self is a and len([d for d in drawn if d[0] is a]) == 1:
            b.set(0.2, 0.4)                       # what a canvas redisplay does while a's flush runs
            a.set(0.5, 0.9)                       # ... and a re-entering itself
        active.pop()

    monkeypatch.setattr(scrollbar_guard, "_original_draw", fake)
    a.set(0.0, 0.5)
    assert (b, 0.2, 0.4) in drawn
    assert (a, 0.5, 0.9) in drawn


def test_scrollbar_destroyed_while_queued_is_skipped(root, monkeypatch):
    a, b = ctk.CTkScrollbar(root), ctk.CTkScrollbar(root)
    drawn = []

    def fake(self, no_color_updates=False):
        drawn.append(self)
        if self is a and len(drawn) == 1:
            b.set(0.1, 0.2)
            b.destroy()
    monkeypatch.setattr(scrollbar_guard, "_original_draw", fake)
    a.set(0.0, 1.0)
    assert drawn == [a]                              # b was queued, then destroyed: skipped, no TclError


# ============================================================ the real recursive path
def test_scrollable_frames_do_not_nest_while_rows_are_rebuilt(root, nesting):
    frames = [ctk.CTkScrollableFrame(root, height=120) for _ in range(5)]
    for f in frames:
        f.pack(fill="both", expand=True)
    pump(root, 0.2)
    for _ in range(4):
        for f in frames:
            fill(f)
        pump(root, 0.3)
    assert nesting["max"] <= 1, f"scrollbar flushes nested {nesting['max']} deep"


def test_new_scrollable_frames_built_while_others_have_pending_updates(root, nesting):
    """The path in the crash trace: ``CTkScrollableFrame.__init__ -> CTkScrollbar.__init__ -> _draw`` while other
    scrollable frames still have unprocessed canvas updates (no pumping in between)."""
    frames = []
    for _ in range(8):
        f = ctk.CTkScrollableFrame(root, height=100)
        f.pack(fill="x")
        fill(f, 40)
        frames.append(f)
    pump(root, 0.3)
    assert nesting["max"] <= 1, f"scrollbar flushes nested {nesting['max']} deep"


def test_real_main_window_results_flow_never_nests_and_scrollbars_stay_in_sync(adapter, nesting):
    """MainWindow + a real stored experiment, history table rebuilt, Details and Comparison populated: the
    scenario in which test_results_screen crashed on Windows."""
    from gui.main_window import MainWindow
    from gui.services.controller import Controller
    try:
        app = MainWindow(Controller(adapter))
    except tk.TclError as exc:
        pytest.skip(f"no display available: {exc}")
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
        rs._load_details(app.controller.last_experiment_id)
        pump(app, 0.6)
        assert nesting["max"] <= 1, f"scrollbar flushes nested {nesting['max']} deep"

        checked = 0
        stack = [app]
        while stack:                                   # every scrollable frame ends in sync with its canvas
            w = stack.pop()
            stack.extend(w.winfo_children())
            if isinstance(w, ctk.CTkScrollableFrame) and w._orientation == "vertical":
                got, want = w._scrollbar.get(), w._parent_canvas.yview()
                assert got == pytest.approx(want, abs=1e-6), (str(w), got, want)
                checked += 1
        assert checked >= 3
    finally:
        app.close()