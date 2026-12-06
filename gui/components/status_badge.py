"""Shared vocabulary for experiment / run statuses: a small coloured pill widget plus the
``status_style`` lookup every screen uses to keep labels, icons and colours consistent."""

import customtkinter as ctk

from .. import styles as S

_STYLES = {
    "idle": ("Idle", S.TEXT_MUTED, "\u25cf"),
    "created": ("Created", S.TEXT_MUTED, "\u25cb"),
    "submitted": ("Submitted", S.TEXT_MUTED, "\u25cb"),
    "running": ("Running", S.ACCENT, "\u25b6"),
    "stopping": ("Stopping", S.WARNING, "\u25a0"),
    "completed": ("Completed", S.SUCCESS, "\u2713"),
    "partial": ("Partial", S.WARNING, "\u26a0"),
    "failed": ("Failed", S.DANGER, "\u2715"),
    "cancelled": ("Stopped", S.WARNING, "\u25a0"),
}


def status_style(status):
    """``(label, color, icon)`` for any status string; unknown statuses get a neutral style."""
    return _STYLES.get(status, (str(status or "Unknown").capitalize(), S.TEXT_MUTED, "\u25cf"))


class StatusBadge(ctk.CTkFrame):
    def __init__(self, master, status="idle", **kw):
        super().__init__(master, fg_color=S.BG_INPUT, corner_radius=12, **kw)
        self._label = ctk.CTkLabel(self, text="", font=S.font(11, "bold"), anchor="center")
        self._label.pack(padx=10, pady=3)
        self.set_status(status)

    def set_status(self, status):
        label, color, icon = status_style(status)
        self._label.configure(text=f"{icon} {label}", text_color=color)
