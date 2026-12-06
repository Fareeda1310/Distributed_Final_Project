import customtkinter as ctk

from .. import styles as S


class LabeledEntry(ctk.CTkFrame):
    """Label + entry + inline error/help line. ``on_change`` fires on every edit."""

    def __init__(self, master, label, value="", placeholder="", help_text="", on_change=None, width=None):
        super().__init__(master, fg_color="transparent")
        self._help, self._on_change = help_text, on_change
        self.label = ctk.CTkLabel(self, text=label, font=S.font(12), text_color=S.TEXT_MUTED, anchor="w")
        self.label.pack(fill="x")
        self.var = ctk.StringVar(value=str(value))
        kw = {"width": width} if width else {}
        self.entry = ctk.CTkEntry(self, textvariable=self.var, placeholder_text=placeholder, height=34,
                                  fg_color=S.BG_INPUT, border_color=S.BORDER, text_color=S.TEXT,
                                  font=S.font(13), **kw)
        self.entry.pack(fill="x", pady=(2, 0))
        self.note = ctk.CTkLabel(self, text=help_text, font=S.font(11), text_color=S.TEXT_MUTED, anchor="w",
                                 justify="left", wraplength=300)
        self.note.pack(fill="x")
        self.error_text = ""
        self.var.trace_add("write", lambda *_: self._on_change and self._on_change())

    def get(self):
        return self.var.get()

    def set(self, value):
        self.var.set("" if value is None else str(value))

    def set_error(self, message):
        self.error_text = message or ""
        if message:
            self.note.configure(text=message, text_color=S.DANGER)
            self.entry.configure(border_color=S.DANGER)
        else:
            self.note.configure(text=self._help, text_color=S.TEXT_MUTED)
            self.entry.configure(border_color=S.BORDER)

    def set_help(self, text):
        self._help = text
        if not self.error_text:
            self.note.configure(text=text)

    def set_enabled(self, enabled):
        self.entry.configure(state="normal" if enabled else "disabled",
                             text_color=S.TEXT if enabled else S.TEXT_DISABLED)

    def set_label(self, text):
        self.label.configure(text=text)


class Card(ctk.CTkFrame):
    """Titled container used for every configuration section."""

    def __init__(self, master, title, subtitle=""):
        super().__init__(master, fg_color=S.BG_CARD, corner_radius=S.RADIUS, border_width=1,
                         border_color=S.BORDER)
        ctk.CTkLabel(self, text=title, font=S.font(15, "bold"), text_color=S.TEXT, anchor="w").pack(
            fill="x", padx=S.PAD_M, pady=(S.PAD_M, 0))
        if subtitle:
            ctk.CTkLabel(self, text=subtitle, font=S.font(11), text_color=S.TEXT_MUTED, anchor="w",
                         justify="left", wraplength=560).pack(fill="x", padx=S.PAD_M)
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=S.PAD_M, pady=(S.PAD_S, S.PAD_M))
