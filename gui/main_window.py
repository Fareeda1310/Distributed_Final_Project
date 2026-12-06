import logging

import customtkinter as ctk

from . import styles as S
from .components import scrollbar_guard
from .components.sidebar import Sidebar
from .components.toast import ToastManager
from .context import AppContext
from .screens import SCREENS
from .services.controller import Controller
from .services.event_bus import Events

log = logging.getLogger(__name__)


class MainWindow(ctk.CTk):
    def __init__(self, controller=None, screens=SCREENS):
        scrollbar_guard.install()      # idempotent; gui.components already installed it on import
        S.apply_theme()
        super().__init__()
        self.title(S.APP_TITLE)
        self.geometry("1280x820")
        self.minsize(1040, 680)
        self.configure(fg_color=S.BG_APP)
        self.controller = controller or Controller()
        self.bus = self.controller.bus
        self.bus.attach(self, 50)
        self.toasts = ToastManager(self)
        self.ctx = AppContext(controller=self.controller, bus=self.bus, notify=self.notify, navigate=self.navigate)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.sidebar = Sidebar(self, [(s.key, s.title) for s in screens], self.navigate)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.content = ctk.CTkFrame(self, fg_color=S.BG_APP, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)

        self.screens = {}
        for cls in screens:
            screen = cls(self.content, self.ctx)
            screen.grid(row=0, column=0, sticky="nsew")
            self.screens[cls.key] = screen
        self.current_key = None
        self.navigate(screens[0].key)

        self.bus.subscribe(Events.EXPERIMENT_STARTED, lambda p: self._run_state("running"))
        self.bus.subscribe(Events.EXPERIMENT_STATUS_CHANGED,
                           lambda p: p["status"] == "stopping" and self._run_state("stopping"))
        self.bus.subscribe(Events.EXPERIMENT_COMPLETED, self._on_completed)
        self.bus.subscribe(Events.EXPERIMENT_FAILED, self._on_failed)
        self.bus.subscribe(Events.EXPERIMENT_STOPPED, self._on_stopped)
        self.protocol("WM_DELETE_WINDOW", self.close)

    # ---------------------------------------------------------------- navigation
    def navigate(self, key):
        if key not in self.screens:
            raise KeyError(f"unknown screen {key!r}; known: {list(self.screens)}")
        if key == self.current_key:
            return
        if self.current_key:
            self.screens[self.current_key].on_hide()
        self.current_key = key
        screen = self.screens[key]
        screen.tkraise()
        self.sidebar.set_active(key)
        screen.on_show()

    # ---------------------------------------------------------------- notifications / state
    def notify(self, message, level="info"):
        self.toasts.show(message, level)

    def _run_state(self, state):
        self.sidebar.set_run_state(state)

    def _on_completed(self, p):
        self._run_state("idle")
        partial = p["status"] == "partial"
        self.notify("Experiment finished with partial results." if partial else
                    f"Experiment completed in {p.get('wall_time') or 0:.2f}s.", "warning" if partial else "success")

    def _on_failed(self, p):
        self._run_state("idle")
        self.notify(f"Experiment failed: {p.get('error')}", "error")

    def _on_stopped(self, p):
        self._run_state("idle")
        self.notify("Experiment stopped.", "warning")

    # ---------------------------------------------------------------- lifecycle
    def close(self):
        if self.controller.is_busy:
            self.controller.shutdown(timeout=5.0)
        self.bus.detach()
        self.destroy()