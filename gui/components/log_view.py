"""Append-only, colour-coded log used by the Live Monitor's execution log card."""

import customtkinter as ctk

from .. import styles as S

_LEVEL_COLORS = {"info": S.TEXT, "success": S.SUCCESS, "warning": S.WARNING, "error": S.DANGER,
                 "detail": S.TEXT_MUTED}


class LogView(ctk.CTkFrame):
    def __init__(self, master, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.box = ctk.CTkTextbox(self, fg_color=S.BG_INPUT, text_color=S.TEXT, font=S.font(11),
                                  wrap="word", activate_scrollbars=True)
        self.box.pack(fill="both", expand=True)
        for level, color in _LEVEL_COLORS.items():
            self.box.tag_config(level, foreground=color)
        self.box.configure(state="disabled")

    def append(self, timestamp, level, text):
        color_tag = level if level in _LEVEL_COLORS else "info"
        self.box.configure(state="normal")
        self.box.insert("end", f"[{timestamp}] ", ("detail",))
        self.box.insert("end", f"{text}\n", (color_tag,))
        self.box.configure(state="disabled")
        self.box.see("end")

    def clear(self):
        self.box.configure(state="normal")
        self.box.delete("1.0", "end")
        self.box.configure(state="disabled")

    def text(self):
        return self.box.get("1.0", "end-1c")
