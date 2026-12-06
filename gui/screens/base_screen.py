"""Base class every screen derives from (the Phase 2 contract)."""

import customtkinter as ctk

from .. import styles as S


class BaseScreen(ctk.CTkFrame):
    """Screens are created once by the main window and shown/hidden with ``tkraise``.

    Constructor signature is fixed: ``Screen(parent, ctx)`` where ``ctx`` is a ``gui.context.AppContext``.
    Use ``self.subscribe(event, callback)`` for bus events: callbacks run on the UI thread and are
    removed automatically when the screen is destroyed.
    """

    key = "base"
    title = "Screen"

    def __init__(self, master, ctx):
        super().__init__(master, fg_color=S.BG_APP, corner_radius=0)
        self.ctx = ctx
        self._unsubscribers = []

    def subscribe(self, event, callback):
        self._unsubscribers.append(self.ctx.bus.subscribe(event, callback))

    def on_show(self):
        """Called every time the screen becomes visible (refresh data here)."""

    def on_hide(self):
        """Called when another screen is selected."""

    def destroy(self):
        for unsubscribe in self._unsubscribers:
            unsubscribe()
        self._unsubscribers.clear()
        super().destroy()

    def header(self, title, subtitle=""):
        box = ctk.CTkFrame(self, fg_color="transparent")
        box.pack(fill="x", padx=S.PAD_L + 4, pady=(S.PAD_L, S.PAD_S))
        ctk.CTkLabel(box, text=title, font=S.font(24, "bold"), text_color=S.TEXT, anchor="w").pack(fill="x")
        if subtitle:
            ctk.CTkLabel(box, text=subtitle, font=S.font(13), text_color=S.TEXT_MUTED, anchor="w").pack(fill="x")
        return box
