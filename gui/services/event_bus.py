"""Thread-safe publish/subscribe bus between background threads and the Tk UI.

* ``publish`` may be called from ANY thread. It only puts the event on a queue.
* Subscribers are ALWAYS called on the UI thread, from ``dispatch_pending``,
  which the main window calls every ~50 ms with ``attach``. Subscribers may
  therefore touch Tkinter widgets directly.

Payloads are plain dicts (see ``gui/GUI_INTEGRATION_GUIDE.md`` for the exact
keys). The bus adds ``event`` and ``ts`` (UNIX time of publishing) to each one.
"""

import logging
import queue
import threading
import time
from collections import defaultdict

log = logging.getLogger(__name__)


class Events:
    EXPERIMENT_STARTED = "experiment_started"
    EXPERIMENT_PROGRESS = "experiment_progress"
    EXPERIMENT_STATUS_CHANGED = "experiment_status_changed"
    EXPERIMENT_COMPLETED = "experiment_completed"
    EXPERIMENT_FAILED = "experiment_failed"
    EXPERIMENT_STOPPED = "experiment_stopped"
    MONITORING_UPDATE = "monitoring_update"

    ALL = "*"   # wildcard subscription: receives every event

    NAMES = (EXPERIMENT_STARTED, EXPERIMENT_PROGRESS, EXPERIMENT_STATUS_CHANGED,
             EXPERIMENT_COMPLETED, EXPERIMENT_FAILED, EXPERIMENT_STOPPED, MONITORING_UPDATE)


class EventBus:
    def __init__(self):
        self._subscribers = defaultdict(list)
        self._lock = threading.RLock()
        self._queue = queue.Queue()
        self._tk = None
        self._after_id = None
        self._interval_ms = 50

    # ------------------------------------------------------------ subscribe
    def subscribe(self, event, callback):
        """Register ``callback(payload)``. Returns a function that unsubscribes it."""
        if event != Events.ALL and event not in Events.NAMES:
            raise ValueError(f"unknown event {event!r}; known: {Events.NAMES}")
        with self._lock:
            self._subscribers[event].append(callback)

        def unsubscribe():
            self.unsubscribe(event, callback)
        return unsubscribe

    def unsubscribe(self, event, callback):
        with self._lock:
            if callback in self._subscribers.get(event, []):
                self._subscribers[event].remove(callback)

    # ------------------------------------------------------------ publish (any thread)
    def publish(self, event, payload=None):
        if event not in Events.NAMES:
            raise ValueError(f"unknown event {event!r}; known: {Events.NAMES}")
        data = dict(payload or {})
        data.setdefault("event", event)
        data.setdefault("ts", time.time())
        self._queue.put((event, data))

    # ------------------------------------------------------------ dispatch (UI thread only)
    def dispatch_pending(self, max_items=200):
        """Deliver queued events to subscribers. Returns how many were delivered."""
        delivered = 0
        while delivered < max_items:
            try:
                event, data = self._queue.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                callbacks = list(self._subscribers.get(event, ())) + list(self._subscribers.get(Events.ALL, ()))
            for callback in callbacks:
                try:
                    callback(data)
                except Exception:       # noqa: BLE001 - one bad subscriber must not break the others
                    log.exception("EventBus subscriber failed for %s", event)
            delivered += 1
        return delivered

    def pending(self):
        return self._queue.qsize()

    # ------------------------------------------------------------ Tk integration
    def attach(self, tk_widget, interval_ms=50):
        """Poll the queue on the Tk event loop (``tk_widget.after``)."""
        self._tk, self._interval_ms = tk_widget, interval_ms
        self._schedule()

    def _schedule(self):
        if self._tk is None:
            return
        try:
            self._after_id = self._tk.after(self._interval_ms, self._tick)
        except Exception:           # noqa: BLE001 - window already destroyed
            self._tk = None

    def _tick(self):
        self.dispatch_pending()
        self._schedule()

    def detach(self):
        if self._tk is not None and self._after_id is not None:
            try:
                self._tk.after_cancel(self._after_id)
            except Exception:       # noqa: BLE001
                pass
        self._tk = self._after_id = None
