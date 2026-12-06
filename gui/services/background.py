"""Run slow work (reading many experiment files, pandas comparisons, exports) off the UI thread.

Tk widgets may only be touched from the UI thread, and ``widget.after`` is not guaranteed to be safe
when called from another thread. So the worker thread never calls Tk at all: it puts its outcome on a
``queue.Queue`` and a polling loop that was started ON the UI thread picks it up and runs the callbacks
there.
"""

import queue
import threading
import tkinter


class BackgroundJob:
    """Handle returned by :func:`run_in_background`; ``cancel()`` drops the callbacks (the thread
    itself cannot be interrupted, its result is simply ignored)."""

    def __init__(self):
        self.cancelled = False
        self.finished = False

    def cancel(self):
        self.cancelled = True


def run_in_background(widget, fn, on_done, on_error=None, poll_ms=40):
    """``fn()`` runs in a daemon thread; ``on_done(result)`` / ``on_error(exc)`` run on the UI thread.

    Must be called from the UI thread. Callbacks are skipped when the job was cancelled or the widget
    was destroyed meanwhile.
    """
    job = BackgroundJob()
    outcome = queue.Queue(maxsize=1)

    def work():
        try:
            outcome.put(("ok", fn()))
        except BaseException as exc:        # noqa: BLE001 - a failure must reach the UI, not vanish
            outcome.put(("error", exc))

    def poll():
        try:
            kind, value = outcome.get_nowait()
        except queue.Empty:
            try:
                widget.after(poll_ms, poll)
            except tkinter.TclError:        # window closed while waiting
                job.finished = True
            return
        job.finished = True
        try:
            alive = bool(widget.winfo_exists())
        except tkinter.TclError:
            alive = False
        if job.cancelled or not alive:
            return
        if kind == "ok":
            on_done(value)
        elif on_error is not None:
            on_error(value)

    threading.Thread(target=work, name="gui-background", daemon=True).start()
    widget.after(poll_ms, poll)
    return job