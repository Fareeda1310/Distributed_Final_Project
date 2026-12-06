"""Run from the project root:  python diag_pixmap.py   (instead of python -m gui.main)

Starts the normal app and, once a second, prints every tkinter Canvas whose size could make Windows fail to
allocate its back-buffer ("Tk_GetPixmap: The parameter is incorrect"): zero/negative size, or a dimension above
the limit, and the total number of canvases. Use the app normally (run an experiment, open Results, Details,
Comparison) until the dialog appears, then send the last lines printed in this console.
"""
import tkinter as tk

from gui.main_window import MainWindow

LIMIT = 16000            # px; well below Windows' bitmap limits, anything bigger is suspicious
seen = set()


def scan(app):
    canvases, stack = [], [app]
    while stack:
        w = stack.pop()
        stack.extend(w.winfo_children())
        if isinstance(w, tk.Canvas):
            canvases.append(w)
    for c in canvases:
        try:
            width, height = c.winfo_width(), c.winfo_height()
            req = (c.winfo_reqwidth(), c.winfo_reqheight())
            region = c.cget("scrollregion")
        except tk.TclError:
            continue
        bad = width > LIMIT or height > LIMIT or (c.winfo_ismapped() and (width <= 0 or height <= 0))
        key = (str(c), width, height)
        if bad and key not in seen:
            seen.add(key)
            print(f"[canvas] SUSPICIOUS {c} size={width}x{height} req={req} scrollregion={region}", flush=True)
    print(f"[canvas] total canvases: {len(canvases)}", flush=True)
    app.after(1000, scan, app)


if __name__ == "__main__":
    window = MainWindow()
    window.after(1000, scan, window)
    window.mainloop()