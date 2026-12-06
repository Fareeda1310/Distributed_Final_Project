import customtkinter as ctk

from .. import styles as S


class ToastManager:
    """Transient notifications in the top-right corner of the window (UI thread only)."""

    def __init__(self, root, duration_ms=4500):
        self.root, self.duration_ms, self._toasts = root, duration_ms, []

    def show(self, message, level="info"):
        color = S.LEVEL_COLORS.get(level, S.ACCENT)
        toast = ctk.CTkFrame(self.root, fg_color=S.BG_CARD, border_width=2, border_color=color,
                             corner_radius=S.RADIUS)
        ctk.CTkLabel(toast, text=message, font=S.font(12), text_color=S.TEXT, wraplength=340,
                     justify="left", anchor="w").pack(padx=S.PAD_M, pady=S.PAD_S + 2)
        self._toasts.append(toast)
        self._layout()
        toast.after(self.duration_ms, lambda t=toast: self._dismiss(t))
        return toast

    def _dismiss(self, toast):
        if toast in self._toasts:
            self._toasts.remove(toast)
        try:
            toast.destroy()
        except Exception:       # noqa: BLE001 - window closed
            pass
        self._layout()

    def _layout(self):
        y = 16
        for toast in self._toasts:
            toast.place(relx=1.0, x=-16, y=y, anchor="ne")
            toast.lift()
            toast.update_idletasks()
            y += toast.winfo_reqheight() + 8

    @property
    def active(self):
        return len(self._toasts)
