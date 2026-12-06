"""Small layout helpers shared by every screen (no business logic, pure Tk/ctk).

``CardGrid`` arranges same-width children in as many columns as fit the available width (falling back to
``default_columns`` before the first resize event). ``autowrap`` keeps a left-justified label's wraplength in
sync with its container so multi-line text (subtitles, error messages) wraps instead of being clipped.
"""

import customtkinter as ctk


class CardGrid(ctk.CTkFrame):
    """A grid of equal-width widgets that re-flows its column count as the frame is resized.

    Usage: ``grid = CardGrid(parent, min_width=120, gap=8, default_columns=3); grid.add(widget)``.
    Widgets are tracked in the order added; ``remove`` takes one back out and re-flows the rest.
    """

    def __init__(self, master, min_width=120, gap=8, default_columns=1, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.min_width = min_width
        self.gap = gap
        self._children = []
        self._columns = max(1, default_columns)
        self._configured_columns = 0     # how many grid columns currently carry weight / uniform settings
        self._last_width = None
        self._pending = None             # after_idle id of a scheduled re-flow
        self.bind("<Configure>", self._on_configure)

    def add(self, widget):
        self._children.append(widget)
        self._relayout()

    def remove(self, widget):
        if widget in self._children:
            self._children.remove(widget)
            try:
                widget.grid_forget()
            except Exception:    # noqa: BLE001 - widget may already be destroyed
                pass
        self._relayout()

    def clear(self):
        for widget in self._children:
            try:
                widget.grid_forget()
            except Exception:    # noqa: BLE001
                pass
        self._children = []

    def destroy(self):
        if self._pending is not None:
            try:
                self.after_cancel(self._pending)
            except Exception:    # noqa: BLE001
                pass
            self._pending = None
        super().destroy()

    def _on_configure(self, event):
        """Only record the new width / column count here; the actual re-grid runs later, from the idle queue.

        Re-gridding every card from inside a ``<Configure>`` handler changes the requested sizes while Tk is still
        in the middle of its own geometry pass, which fed back into more ``<Configure>`` events and ended in a native
        crash (``Windows fatal exception: access violation`` inside ``update()``) when the Details page was built.
        """
        width = max(1, event.width)
        if width == self._last_width:
            return
        self._last_width = width
        self._columns = max(1, (width + self.gap) // (self.min_width + self.gap))
        if self._pending is None:
            self._pending = self.after_idle(self._reflow_now)

    def _reflow_now(self):
        self._pending = None
        try:
            alive = bool(self.winfo_exists())
        except Exception:        # noqa: BLE001
            alive = False
        if alive:
            self._relayout()

    def _relayout(self):
        """Equal-width columns computed from the available width.

        Deliberately NOT ``grid_columnconfigure(..., uniform=...)``: changing the column count of a uniform group
        after the cards are on screen crashed Tk natively here (``Windows fatal exception: access violation`` inside
        ``update()``, Python 3.13 / Windows). Fixed ``minsize`` columns give the same equal-width look without it.
        """
        columns = self._columns
        width = self._last_width or 0
        if width > 0:
            column_width = max(1, (width - self.gap * (columns - 1)) // columns)
        else:
            column_width = self.min_width             # before the first Configure event
        for i in range(max(columns, self._configured_columns)):
            if i < columns:
                self.grid_columnconfigure(i, weight=0, uniform="", minsize=column_width)
            else:                # columns left over from a wider layout must stop influencing the requested width
                self.grid_columnconfigure(i, weight=0, uniform="", minsize=0)
        self._configured_columns = columns
        for index, widget in enumerate(self._children):
            row, col = divmod(index, columns)
            widget.grid(row=row, column=col, sticky="nsew", padx=(0 if col == 0 else self.gap, 0),
                       pady=(0 if row == 0 else self.gap, 0))


def autowrap(label, container, padding=24):
    """Bind ``label``'s wraplength to ``container``'s width so left-justified text wraps, not clips."""

    def _update(event=None):
        width = container.winfo_width()
        if width > padding:
            label.configure(wraplength=width - padding)

    container.bind("<Configure>", _update, add="+")
    label.after(50, _update)