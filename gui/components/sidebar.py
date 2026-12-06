import customtkinter as ctk

from .. import styles as S


class Sidebar(ctk.CTkFrame):
    """Navigation. ``items`` = [(key, label)]; ``on_select(key)`` is called on click."""

    def __init__(self, master, items, on_select, **kw):
        super().__init__(master, width=S.SIDEBAR_WIDTH, fg_color=S.BG_SIDEBAR, corner_radius=0, **kw)
        self.grid_propagate(False)
        self.pack_propagate(False)
        self._on_select, self._buttons, self._labels, self.active_key = on_select, {}, dict(items), None
        ctk.CTkLabel(self, text="DISTRIBUTED", font=S.font(11, "bold"), text_color=S.ACCENT,
                     anchor="w").pack(fill="x", padx=S.PAD_L, pady=(S.PAD_L + 4, 0))
        ctk.CTkLabel(self, text="Performance\nAnalyzer", font=S.font(20, "bold"), text_color=S.TEXT,
                     justify="left", anchor="w").pack(fill="x", padx=S.PAD_L, pady=(0, S.PAD_L + 6))
        for key, label in items:
            btn = ctk.CTkButton(self, text=label, anchor="w", height=42, corner_radius=8, font=S.font(14),
                                fg_color="transparent", hover_color=S.BG_HOVER, text_color=S.TEXT_MUTED,
                                command=lambda k=key: self._on_select(k))
            btn.pack(fill="x", padx=S.PAD_M, pady=2)
            self._buttons[key] = btn
        self._status = ctk.CTkLabel(self, text="● Idle", font=S.font(12), text_color=S.TEXT_MUTED, anchor="w")
        self._status.pack(side="bottom", fill="x", padx=S.PAD_L, pady=S.PAD_L)

    def set_active(self, key):
        self.active_key = key
        for k, btn in self._buttons.items():
            on = k == key
            btn.configure(fg_color=S.BG_CARD if on else "transparent",
                          text_color=S.TEXT if on else S.TEXT_MUTED)

    def set_run_state(self, state):
        text, color = {"idle": ("● Idle", S.TEXT_MUTED), "running": ("● Experiment running", S.SUCCESS),
                       "stopping": ("● Stopping…", S.WARNING)}.get(state, ("● " + state, S.TEXT_MUTED))
        self._status.configure(text=text, text_color=color)

    def button(self, key):
        return self._buttons[key]
