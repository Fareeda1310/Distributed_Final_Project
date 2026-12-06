import customtkinter as ctk

from .. import styles as S


class MetricCard(ctk.CTkFrame):
    """Small titled value box, reusable by every screen (``set_value`` to update)."""

    def __init__(self, master, title, value="-", subtitle="", accent=S.TEXT, **kw):
        super().__init__(master, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=1,
                         border_color=S.BORDER, **kw)
        self._title = ctk.CTkLabel(self, text=title.upper(), font=S.font(10, "bold"), text_color=S.TEXT_MUTED,
                                   anchor="w")
        self._title.pack(fill="x", padx=S.PAD_M, pady=(S.PAD_M - 4, 0))
        self._value = ctk.CTkLabel(self, text=value, font=S.font(20, "bold"), text_color=accent, anchor="w")
        self._value.pack(fill="x", padx=S.PAD_M)
        self._sub = ctk.CTkLabel(self, text=subtitle, font=S.font(11), text_color=S.TEXT_MUTED, anchor="w")
        self._sub.pack(fill="x", padx=S.PAD_M, pady=(0, S.PAD_M - 4))

    def set_value(self, value, subtitle=None, color=None):
        self._value.configure(text=str(value), **({"text_color": color} if color else {}))
        if subtitle is not None:
            self._sub.configure(text=subtitle)
