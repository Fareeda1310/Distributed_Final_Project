"""A small, dependency-free data table: fixed header + scrollable body.

Not a spreadsheet: no in-place editing, no column drag-resize. Just what the Monitor and Results screens
need: typed columns, status-tinted rows, optional row click and optional per-row checkboxes for
multi-select (used by the Results screen's History tab to build a comparison selection).
"""

import customtkinter as ctk

from .. import styles as S

ROW_HEIGHT = 30


class Column:
    """One column. ``align``: ``"w"`` (left, default), ``"center"`` or ``"e"`` (right)."""

    def __init__(self, key, title, width=100, align="w", stretch=False):
        self.key = key
        self.title = title
        self.width = width
        self.align = {"w": "w", "e": "e", "center": "center"}.get(align, "w")
        self.stretch = stretch

    @property
    def anchor(self):
        return self.align

    @property
    def justify(self):
        return {"w": "left", "e": "right", "center": "center"}[self.align]


class TableRow:
    """One row: a stable ``key``, ``values`` (one per column, already formatted strings), optional
    ``tag`` (a status name used to tint the row) and optional ``detail`` (any payload the caller wants
    back from an ``on_select`` callback, defaults to ``key``)."""

    def __init__(self, key, values, tag=None, detail=None):
        self.key = key
        self.values = tuple(values)
        self.tag = tag
        self.detail = key if detail is None else detail


def _tag_color(tag):
    if tag is None:
        return None
    try:
        from .status_badge import status_style
        _label, color, _icon = status_style(tag)
        return color
    except Exception:        # noqa: BLE001 - never let styling break the table
        return None


class DataTable(ctk.CTkFrame):
    def __init__(self, master, columns, height=6, empty_text="No rows.", on_select=None, checkbox=False,
                selectable=True, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.columns = list(columns)
        self.empty_text = empty_text
        self.on_select = on_select
        self.checkbox = checkbox
        self.selectable = selectable
        self._rows = []
        self._row_widgets = {}
        self._checked = set()
        self._selected_key = None

        header = ctk.CTkFrame(self, fg_color=S.BG_INPUT, corner_radius=6)
        header.pack(fill="x")
        self._grid(header, is_header=True)

        body_height = max(ROW_HEIGHT, height * ROW_HEIGHT)
        self.scroll = ctk.CTkScrollableFrame(self, fg_color="transparent", height=body_height)
        self.scroll.pack(fill="both", expand=True, pady=(2, 0))
        self._empty_label = ctk.CTkLabel(self.scroll, text=empty_text, font=S.font(12), text_color=S.TEXT_MUTED,
                                         anchor="w")

    # ------------------------------------------------------------ layout helpers
    def _grid(self, parent, is_header=False, row=None):
        total_weight_cols = 0
        start = 1 if (self.checkbox and not is_header) else (1 if self.checkbox and is_header else 0)
        for i, col in enumerate(self.columns):
            idx = i + (1 if self.checkbox else 0)
            parent.grid_columnconfigure(idx, weight=1 if col.stretch else 0, minsize=col.width)
            if col.stretch:
                total_weight_cols += 1
        if self.checkbox:
            parent.grid_columnconfigure(0, weight=0, minsize=26)
        if is_header:
            if self.checkbox:
                ctk.CTkLabel(parent, text="", width=26).grid(row=0, column=0, padx=(S.PAD_S, 0))
            for i, col in enumerate(self.columns):
                idx = i + (1 if self.checkbox else 0)
                ctk.CTkLabel(parent, text=col.title, font=S.font(11, "bold"), text_color=S.TEXT_MUTED,
                            anchor=col.anchor, justify=col.justify).grid(
                    row=0, column=idx, sticky="ew", padx=(S.PAD_S if idx else 0, S.PAD_S), pady=S.PAD_XS)

    # ------------------------------------------------------------ data
    def set_rows(self, rows):
        self._rows = list(rows)
        valid_keys = {r.key for r in self._rows}
        self._checked &= valid_keys
        if self._selected_key not in valid_keys:
            self._selected_key = None
        self._render()

    def _render(self):
        for widget in self.scroll.winfo_children():
            widget.destroy()
        self._row_widgets = {}
        if not self._rows:
            self._empty_label = ctk.CTkLabel(self.scroll, text=self.empty_text, font=S.font(12),
                                             text_color=S.TEXT_MUTED, anchor="w")
            self._empty_label.pack(fill="x", padx=S.PAD_S, pady=S.PAD_S)
            return
        for row in self._rows:
            self._add_row(row)

    def _add_row(self, row):
        selected = row.key == self._selected_key
        frame = ctk.CTkFrame(self.scroll, fg_color=S.BG_HOVER if selected else "transparent", corner_radius=6)
        frame.pack(fill="x", pady=1)
        self._grid(frame)
        color = _tag_color(row.tag) or S.TEXT
        col0 = 0
        if self.checkbox:
            var = ctk.BooleanVar(value=row.key in self._checked)
            box = ctk.CTkCheckBox(frame, text="", variable=var, width=20, checkbox_width=18, checkbox_height=18,
                                  command=lambda k=row.key, v=var: self._on_check(k, v))
            box.grid(row=0, column=0, padx=(S.PAD_S, 0))
            col0 = 1
        for i, (col, value) in enumerate(zip(self.columns, row.values)):
            label = ctk.CTkLabel(frame, text=str(value), font=S.font(12), text_color=color,
                                 anchor=col.anchor, justify=col.justify)
            label.grid(row=0, column=i + col0, sticky="ew", padx=(S.PAD_S if (i + col0) else 0, S.PAD_S),
                      pady=4)
            if self.selectable:
                label.bind("<Button-1>", lambda _e, k=row.key: self._on_click(k))
        if self.selectable:
            frame.bind("<Button-1>", lambda _e, k=row.key: self._on_click(k))
        self._row_widgets[row.key] = frame

    # ------------------------------------------------------------ interaction
    def _on_click(self, key):
        self._selected_key = key
        self._render()
        if self.on_select:
            row = next((r for r in self._rows if r.key == key), None)
            self.on_select(row.detail if row else key)

    def _on_check(self, key, var):
        if var.get():
            self._checked.add(key)
        else:
            self._checked.discard(key)

    # ------------------------------------------------------------ public queries
    def checked_keys(self):
        return set(self._checked)

    def set_checked(self, keys):
        self._checked = set(keys)
        self._render()

    def selected_key(self):
        return self._selected_key

    def select(self, key):
        self._selected_key = key
        self._render()
