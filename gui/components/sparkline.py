"""A tiny line-chart widget for a rolling numeric series (CPU%, memory, active workers).

Deliberately minimal: a ``tkinter.Canvas`` redrawn on every ``set_values`` call and on resize. No axes,
no labels - the surrounding card already shows the latest value and its units.
"""

import tkinter as tk

import customtkinter as ctk

from .. import styles as S


class Sparkline(ctk.CTkFrame):
    def __init__(self, master, color=None, maximum=None, height=46, **kw):
        super().__init__(master, fg_color="transparent", **kw)
        self.color = color or S.ACCENT
        self.maximum = maximum          # None = autoscale to the series' own max
        self._values = []
        self.canvas = tk.Canvas(self, height=height, bg=S.BG_CARD, highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())

    def set_values(self, values):
        self._values = list(values)
        self._redraw()

    def _redraw(self):
        self.canvas.delete("all")
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        if width <= 1 or height <= 1 or not self._values:
            return
        values = self._values
        vmax = self.maximum if self.maximum is not None else (max(values) or 1)
        vmax = vmax if vmax > 0 else 1
        vmin = 0
        span = max(vmax - vmin, 1e-9)
        n = len(values)
        pad = 2
        step = (width - 2 * pad) / max(n - 1, 1)
        points = []
        for i, v in enumerate(values):
            x = pad + i * step
            frac = max(0.0, min(1.0, (v - vmin) / span))
            y = height - pad - frac * (height - 2 * pad)
            points.append((x, y))
        if len(points) == 1:
            x, y = points[0]
            self.canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=self.color, outline="")
            return
        flat = [c for point in points for c in point]
        self.canvas.create_line(*flat, fill=self.color, width=2, smooth=True)
        # light fill under the line
        fill_pts = [pad, height - pad] + flat + [width - pad, height - pad]
        self.canvas.create_polygon(*fill_pts, fill=self.color, outline="", stipple="gray25")
