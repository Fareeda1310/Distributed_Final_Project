"""Stop CTkScrollbar drawing from nesting inside another scrollbar draw.

Root cause. ``CTkScrollbar._draw`` ends with ``self._canvas.update_idletasks()``. That flushes ALL pending Tk
idle work, including the redisplay of every ``CTkScrollableFrame``'s parent ``tkinter.Canvas``; a canvas reports
its scroll position by calling ``<its scrollbar>.set()``, which calls ``_draw()``, which flushes idle work again,
and so on. Each level adds Python frames and native Tcl/Tk frames; how long the chain gets depends on Tk's idle
timing. On Windows/Python 3.13 it ran until the native stack was exhausted (``Windows fatal exception: access
violation`` with endlessly repeating ``update_idletasks / _draw / set`` frames, ending in ``CTkScrollbar.__init__``).
It is not limited to one scrollbar: a scrollbar being constructed, or a different scrollbar, can start the chain.

Fix. While one scrollbar draw is running, every other scrollbar draw (a nested ``set()``, or a scrollbar being
constructed) is queued instead of executed; ``set()`` has already stored the new values, so the queued scrollbars
are drawn afterwards by a plain loop. Python/Tk nesting is therefore one draw deep, whatever Tk's idle timing.

This wraps a PRIVATE method of a third-party class, so it is deliberately small, installed once from
``gui.components`` (every screen/widget in this project imports it), and covered by tests that fail if
CustomTkinter's behaviour changes. site-packages is never modified.
"""

import weakref

from customtkinter.windows.widgets.ctk_scrollbar import CTkScrollbar

# Rounds of "draw what was queued during the last flush". Plain loop iterations, never deeper calls, so this only
# bounds work; anything still queued after the last round is simply redrawn by the next ``set()`` the canvas sends.
MAX_REDRAW_ROUNDS = 8

_original_draw = CTkScrollbar._draw
_active = False


def _noop():
    return None


def _draw_without_flush(widget, no_color_updates):
    """Run CustomTkinter's draw, but turn its trailing ``self._canvas.update_idletasks()`` into a no-op.

    The scrollbar canvas is repainted by Tk's normal idle processing anyway. Forcing that flush from inside a
    draw executes ALL pending redisplay work (other scrollable frames, freshly created or just destroyed
    embedded matplotlib canvases) at a moment when the widget tree is half-built, and on Windows / Python 3.13
    that native flush crashed with an access violation even with no nesting at all. The shadowing instance
    attribute exists only for the duration of the call, so nothing permanent is changed.
    """
    canvas = widget._canvas
    canvas.update_idletasks = _noop
    try:
        _original_draw(widget, no_color_updates)
    finally:
        try:
            del canvas.update_idletasks
        except AttributeError:
            pass
_queued = {}          # id(scrollbar) -> [weakref, no_color_updates]


def _guarded_draw(self, no_color_updates=False):
    global _active
    if _active:
        entry = _queued.get(id(self))
        if entry is None:
            _queued[id(self)] = [weakref.ref(self), no_color_updates]
        else:
            entry[1] = entry[1] and no_color_updates      # any request that needs recolouring wins
        return
    _active = True
    try:
        _draw_without_flush(self, no_color_updates)
        for _ in range(MAX_REDRAW_ROUNDS):
            if not _queued:
                break
            batch = list(_queued.values())
            _queued.clear()
            for ref, skip_colors in batch:
                widget = ref()
                if widget is not None and widget.winfo_exists():
                    _draw_without_flush(widget, skip_colors)
    finally:
        _queued.clear()
        _active = False


def is_installed():
    return CTkScrollbar._draw is _guarded_draw


def install():
    """Wrap ``CTkScrollbar._draw`` once; safe to call any number of times."""
    if not is_installed():
        CTkScrollbar._draw = _guarded_draw


def uninstall():
    """Restore CustomTkinter's own ``_draw`` (tests use this to prove the failure exists without the guard)."""
    CTkScrollbar._draw = _original_draw