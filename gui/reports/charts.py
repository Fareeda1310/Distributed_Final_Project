"""Charts of the PDF report, built with matplotlib's object API (``Figure``), NOT ``pyplot``.

``pyplot`` keeps global state and is not safe to use from the background thread that exports the PDF;
``Figure`` + ``FigureCanvasAgg`` is. Every function returns PNG bytes drawn at the exact size the chart
occupies on the page (so an 8 pt font here is an 8 pt font in the PDF).

Honesty rules: a chart is only drawn from values that exist. Callers decide whether a chart is
meaningful; these functions never fill gaps, rescale data or invent labels.
"""

import io

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .report_data import f_seconds

DPI = 200
FULL_W, HALF_W = 6.85, 3.35         # inches: page width 21 cm - 2 x 1.8 cm margins = 17.4 cm = 6.85 in

# Palette: deep purple = primary series, mauve = secondary / comparison, lavender = tertiary.
PURPLE, MAUVE, LAVENDER = "#59358C", "#8966B5", "#B7A0D9"
NEUTRAL, NEUTRAL_LIGHT = "#8E8799", "#B3ADBD"                 # baselines, reference lines, spines
PALETTE = {"sequential": "#8E8799", "multiprocessing": PURPLE, "distributed": MAUVE}
SERIES_COLORS = [PURPLE, MAUVE, LAVENDER, "#3A2160", "#A58BCB", "#D3C5E8"]
INK, MUTED, GRID = "#111111", "#4F4A57", "#E7E0F0"


def _fig(width, height):
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor="white", layout="constrained")
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL_LIGHT)
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    return fig, ax


def _png(fig):
    buffer = io.BytesIO()
    FigureCanvasAgg(fig).print_png(buffer)
    return buffer.getvalue()


def _title(ax, text):
    ax.set_title(text, fontsize=9.5, fontweight="bold", color=INK, loc="left", pad=6)


def _wrap_tick(label, limit=9):
    """Break every line of a tick label that is longer than ``limit`` characters at its last space that fits
    ('chunk 33,334' -> 'chunk\\n33,334'), so neighbouring labels of narrow bars cannot overprint each other."""
    out = []
    for line in str(label).split("\n"):
        while len(line) > limit and " " in line.strip():
            cut = line.rfind(" ", 0, limit + 1)
            if cut <= 0:
                cut = line.find(" ")
            out.append(line[:cut])
            line = line[cut + 1:]
        out.append(line)
    return "\n".join(out)


def _rotation(labels, width):
    longest = max((len(l) for label in labels for l in str(label).split("\n")), default=0)
    return 0 if len(labels) * (longest + 2) * 0.075 < width else 30


def bar_chart(labels, values, colors, title, ylabel, fmt="{:.2f}", width=FULL_W, height=2.7,
              whiskers=None, ylim=None):
    """Vertical bars with value labels. ``whiskers``: list of (low, high) absolute values or None."""
    fig, ax = _fig(width, height)
    xs = list(range(len(values)))
    bars = ax.bar(xs, values, color=colors, width=0.62, zorder=3)
    if whiskers:
        for x, v, w in zip(xs, values, whiskers):
            if w and w[0] is not None and w[1] is not None and w[1] > w[0]:
                ax.errorbar(x, v, yerr=[[max(0.0, v - w[0])], [max(0.0, w[1] - v)]], color=INK, capsize=2.5,
                            linewidth=0.9, zorder=4)
    top = max([v for v in values] + [w[1] for w in (whiskers or []) if w and w[1] is not None] + [0.0])
    for x, v in zip(xs, values):
        ax.annotate(fmt.format(v), (x, v), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8, color=INK)
    ax.set_xticks(xs)
    rot = _rotation(labels, width)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center")
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_ylim(ylim if ylim else (0, top * 1.18 if top > 0 else 1))
    ax.set_xlim(-0.6, len(values) - 0.4)
    _title(ax, title)
    return _png(fig)


def line_chart(series, title, xlabel, ylabel, ideal=None, width=HALF_W, height=2.6, baseline=None,
               integer_x=True):
    """``series``: {name: [(x, y), ...]} (finite values only). ``ideal``: sorted x values for y = x;
    ``baseline``: y of a horizontal reference line (efficiency 1.0)."""
    fig, ax = _fig(width, height)
    colors = dict(PALETTE)
    for i, (name, points) in enumerate(series.items()):
        if not points:
            continue
        key = next((m for m in PALETTE if name.lower().startswith(m[:4])), None)
        color = colors.get(key) if key and sum(1 for n in series if n.lower().startswith(key[:4])) == 1 \
            else SERIES_COLORS[i % len(SERIES_COLORS)]
        xs, ys = zip(*points)
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.6, label=name, color=color, zorder=3)
    if ideal:
        ax.plot(ideal, ideal, linestyle="--", linewidth=1, color=NEUTRAL_LIGHT, label="ideal (linear)", zorder=2)
    if baseline is not None:
        ax.axhline(baseline, linestyle="--", linewidth=1, color=NEUTRAL_LIGHT, label=f"ideal ({baseline:g})", zorder=2)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if integer_x:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="best")
    _title(ax, title)
    return _png(fig)


def scalability_chart(series, title, width=HALF_W, height=2.6):
    """``series``: {mode: [(data_size, best_time), ...]} drawn on log-log axes."""
    fig, ax = _fig(width, height)
    for mode, points in series.items():
        xs, ys = zip(*points)
        ax.plot(xs, ys, marker="o", markersize=4, linewidth=1.6, label=mode, color=PALETTE.get(mode, PURPLE))
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
    sizes = sorted({x for pts in series.values() for x, _ in pts})
    if 1 < len(sizes) <= 6:
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{v:,.0f}" for v in sizes])
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
    ax.grid(True, axis="x", color=GRID, linewidth=0.6, which="major")
    ax.set_xlabel("Data size", fontsize=8)
    ax.set_ylabel("Execution time (s), fastest configuration", fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="best")
    _title(ax, title)
    return _png(fig)


def worker_utilization_chart(labels, utilization, title, width=HALF_W, height=2.6):
    """One bar per REAL worker. ``utilization`` in 0..1; the axis is fixed to 0-100 % so bars are comparable."""
    fig, ax = _fig(width, height)
    xs = list(range(len(labels)))
    bars = ax.bar(xs, [100 * u for u in utilization], color=PURPLE, width=0.6, zorder=3)
    for x, u in zip(xs, utilization):
        ax.annotate(f"{100 * u:.0f}%", (x, 100 * u), xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8, color=INK)
    ax.set_xticks(xs)
    rot = _rotation(labels, width)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center")
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Utilization (% of compute phase)", fontsize=8)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    _title(ax, title)
    del bars
    return _png(fig)


def histogram_chart(values, title, xlabel, width=HALF_W, height=2.6, bins=None):
    fig, ax = _fig(width, height)
    n = len(values)
    bins = bins or max(5, min(20, int(n ** 0.5) + 1))
    ax.hist(values, bins=bins, color=PURPLE, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Number of tasks", fontsize=8)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _title(ax, title)
    return _png(fig)


# ====================================================================== multi-panel charts (report v2)
HATCH_SYSTEM = "///"
LIGHT = {"sequential": "#D4CFDC", "multiprocessing": LAVENDER, "distributed": "#D3C5E8"}


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(NEUTRAL_LIGHT)
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor("white")


def _panels(width, height, ncols, ratios=None):
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor="white", layout="constrained")
    axes = fig.subplots(1, ncols, width_ratios=ratios) if ncols > 1 else [fig.add_subplot(111)]
    axes = list(axes) if ncols > 1 else axes
    for ax in axes:
        _style(ax)
    return fig, axes


def _labels(ax, xs, labels, width_in):
    ax.set_xticks(xs)
    labels = [_wrap_tick(l) for l in labels]
    rot = _rotation(labels, width_in)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot else "center", fontsize=8 if rot == 0 else 7.5)


def _value_labels(ax, xs, values, fmt):
    for x, v in zip(xs, values):
        ax.annotate(fmt.format(v), (x, v), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=INK)


def comparison_dashboard(labels, modes, times, whiskers, workers, speedups, efficiencies, title=None,
                         width=FULL_W, height=2.7):
    """One figure per workload: execution time | speedup vs ideal | parallel efficiency.

    ``speedups`` / ``efficiencies``: lists aligned with ``labels`` (None where no baseline / the baseline row).
    The last two panels are drawn only for rows that have a value, and only if at least one does. Speedup uses a
    categorical x axis (one bar per configuration), so a single parallel run is still drawn honestly; the ideal
    (= number of workers) is a marker, never a data point.
    """
    has_s = any(v is not None for v in speedups)
    has_e = any(v is not None for v in efficiencies)
    ncols = 1 + int(has_s) + int(has_e)
    fig, axes = _panels(width, height, ncols, [1.35] + [1.0] * (ncols - 1))
    colors = [PALETTE.get(m, PURPLE) for m in modes]
    xs = list(range(len(times)))

    ax = axes[0]
    ax.bar(xs, times, color=colors, width=0.6, zorder=3)
    for x, v, w in zip(xs, times, whiskers):
        if w and w[0] is not None and w[1] is not None and w[1] > w[0]:
            ax.errorbar(x, v, yerr=[[max(0.0, v - w[0])], [max(0.0, w[1] - v)]], color=INK, capsize=2.5,
                        linewidth=0.9, zorder=4)
    top = max(times + [w[1] for w in whiskers if w and w[1] is not None] + [0.0])
    for x, v, w in zip(xs, times, whiskers):     # same unit format as the tables; clear of the whisker
        y = w[1] if (w and w[0] is not None and w[1] is not None and w[1] > w[0]) else v
        ax.annotate(f_seconds(v), (x, max(y, v)), xytext=(0, 3), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8, color=INK)
    _labels(ax, xs, labels, width * 1.35 / (1.35 + ncols - 1))
    ax.set_ylim(0, top * 1.2 if top > 0 else 1)
    ax.set_xlim(-0.6, len(times) - 0.4)
    ax.set_ylabel("Seconds (median)", fontsize=8.5)
    _title(ax, "Execution time")

    k = 1
    if has_s:
        ax = axes[k]; k += 1
        idx = [i for i, v in enumerate(speedups) if v is not None]
        px = list(range(len(idx)))
        ax.bar(px, [speedups[i] for i in idx], color=[colors[i] for i in idx], width=0.55, zorder=3)
        for x, i in zip(px, idx):
            if workers[i]:
                ax.plot([x - 0.4, x + 0.4], [workers[i]] * 2, color="#4F4A57", linewidth=1.3, linestyle=(0, (3, 2)),
                        zorder=4)
        _value_labels(ax, px, [speedups[i] for i in idx], "{:.2f}\u00d7")
        ax.axhline(1.0, color=NEUTRAL, linewidth=0.8, zorder=2)
        _labels(ax, px, [labels[i] for i in idx], width / ncols)
        top = max([speedups[i] for i in idx] + [workers[i] or 0 for i in idx] + [1.0])
        ax.set_ylim(0, top * 1.2)
        ax.set_xlim(-0.6, len(idx) - 0.4)
        ax.set_ylabel("Speedup (T_seq / T_par)", fontsize=8.5)
        ax.plot([], [], color="#4F4A57", linewidth=1.3, linestyle=(0, (3, 2)), label="ideal (= workers)")
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
        _title(ax, "Speedup")
    if has_e:
        ax = axes[k]
        idx = [i for i, v in enumerate(efficiencies) if v is not None]
        px = list(range(len(idx)))
        ax.bar(px, [100 * efficiencies[i] for i in idx], color=[colors[i] for i in idx], width=0.55, zorder=3)
        _value_labels(ax, px, [100 * efficiencies[i] for i in idx], "{:.0f}%")
        ax.axhline(100, color=NEUTRAL, linewidth=1, linestyle="--", zorder=2)
        _labels(ax, px, [labels[i] for i in idx], width / ncols)
        top = max([100 * efficiencies[i] for i in idx] + [100.0])
        ax.set_ylim(0, top * 1.2)
        ax.set_xlim(-0.6, len(idx) - 0.4)
        ax.set_ylabel("Efficiency, % (speedup / workers)", fontsize=8.5)
        _title(ax, "Efficiency")
    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold", color=INK, x=0.01, ha="left")
    return _png(fig)


def resource_chart(labels, cpu_avg, cpu_peak, cpu_system, memory_mb, width=FULL_W, height=None):
    """CPU (avg + peak, hatched when system-wide) | peak memory, one row per experiment (horizontal bars).

    Horizontal bars keep the experiment labels readable however many experiments there are. CPU bases differ per
    engine and are NOT comparable with each other, so the basis is encoded (hatch) and named in the legend;
    ``None`` values are simply not drawn.
    """
    from matplotlib.patches import Patch
    show_cpu = any(v is not None for v in cpu_avg)
    show_mem = any(v is not None for v in memory_mb)
    n = len(labels)
    height = height or max(2.3, 0.46 * n + 1.3)
    ncols = int(show_cpu) + int(show_mem)
    fig = Figure(figsize=(width, height), dpi=DPI, facecolor="white", layout="constrained")
    axes = list(fig.subplots(1, ncols, width_ratios=[1.0] * ncols, sharey=True)) if ncols > 1 else [fig.add_subplot(111)]
    ys = list(range(n))[::-1]
    k = 0
    for ax in axes:
        _style(ax, "x")
    if show_cpu:
        ax = axes[k]; k += 1
        bh = 0.36
        for y, avg, peak, system in zip(ys, cpu_avg, cpu_peak, cpu_system):
            if avg is None:
                continue
            hatch = HATCH_SYSTEM if system else None
            ax.barh(y + bh / 2, avg, bh, color=PURPLE, hatch=hatch, edgecolor="white", linewidth=0, zorder=3)
            ax.annotate(f"{avg:.1f}%", (avg, y + bh / 2), xytext=(3, 0), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK)
            if peak is not None:
                ax.barh(y - bh / 2, peak, bh, color=MAUVE, hatch=hatch, edgecolor="white", linewidth=0, zorder=3)
                ax.annotate(f"{peak:.1f}%", (peak, y - bh / 2), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=INK)
        top = max([v for v in cpu_avg if v is not None] + [v for v in cpu_peak if v is not None] + [1.0])
        ax.set_xlim(0, max(top * 1.22, 10))
        ax.set_xlabel("CPU, % of all cores", fontsize=8.5)
        handles = [Patch(facecolor=PURPLE, label="CPU average"), Patch(facecolor=MAUVE, label="CPU peak")]
        if any(cpu_system[i] for i, v in enumerate(cpu_avg) if v is not None):
            handles.append(Patch(facecolor="#EAE2F4", hatch=HATCH_SYSTEM, edgecolor=MUTED,
                                 label="hatched = system-wide reading"))
        _title(ax, "CPU usage")
    if show_mem:
        ax = axes[k]
        vals = [(y, v) for y, v in zip(ys, memory_mb) if v is not None]
        ax.barh([y for y, _ in vals], [v for _, v in vals], 0.5, color=MAUVE, zorder=3)
        for y, v in vals:
            ax.annotate(f"{v:.0f} MB", (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK)
        ax.set_xlim(0, max(v for _, v in vals) * 1.25)
        ax.set_xlabel("MB (driver + all workers)", fontsize=8.5)
        _title(ax, "Peak memory")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    if show_cpu:
        try:
            fig.legend(handles=handles, fontsize=7.5, frameon=False, loc="outside lower center", ncols=len(handles),
                       handlelength=1.4, columnspacing=1.4)
        except ValueError:                       # matplotlib < 3.7 has no "outside" placement
            axes[0].legend(handles=handles, fontsize=7.5, frameon=False, loc="upper right")
    return _png(fig)


def time_breakdown_chart(labels, startup, work, overhead, inside=None, width=FULL_W, height=None):
    """Horizontal stacked bars: pool / cluster start-up | compute and driver work | estimated non-compute overhead.

    ``work`` = the timed phase minus the estimated overhead (minus the start-up when the engine times it together
    with the work, ``inside`` True for that row). So for an ``inside`` row the whole bar is the execution time, and
    for the other rows the start-up is a separate phase stacked in front of the execution time. ``startup`` None =
    not recorded (nothing is drawn for it). The legend sits below the plot so it never covers a bar.
    """
    from matplotlib.patches import Patch
    n = len(labels)
    inside = inside or [False] * n
    height = height or max(1.9, 0.5 * n + 1.35)
    fig, (ax,) = _panels(width, height, 1)
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ys = list(range(n))[::-1]
    for y, st, wk, ov, ins in zip(ys, startup, work, overhead, inside):
        left = 0.0
        for value, color, hatch in ((st, NEUTRAL, "///" if ins else None), (wk, PURPLE, None),
                                    (ov, MAUVE, None)):
            if value is not None and value > 0:
                ax.barh(y, value, left=left, color=color, height=0.55, zorder=3, hatch=hatch,
                        edgecolor="white" if hatch else color, linewidth=0)
                left += value
        ax.annotate(f"{f_seconds(left)}", (left, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel("Seconds", fontsize=8.5)
    ax.set_xlim(0, max(((s or 0) + w + o) for s, w, o in zip(startup, work, overhead)) * 1.18)
    handles = [Patch(color=NEUTRAL, label="pool / cluster start-up"),
               Patch(facecolor=NEUTRAL, hatch="///", edgecolor="white", label="start-up inside the timed phase"),
               Patch(color=PURPLE, label="compute + driver work"),
               Patch(color=MAUVE, label="non-compute overhead (estimate)")]
    keep = [h for h in handles if not (h.get_label().startswith("pool") and all(inside))
            and not (h.get_label().startswith("start-up inside") and not any(inside))]
    try:
        fig.legend(handles=keep, fontsize=7.5, frameon=False, loc="outside lower center", ncols=len(keep),
                   handlelength=1.4, columnspacing=1.2)
    except ValueError:
        ax.legend(handles=keep, fontsize=7.5, frameon=False, loc="lower right")
    _title(ax, "Where the time goes")
    return _png(fig)


def task_profile_chart(values, title, width=FULL_W, height=2.5):
    """Histogram of task durations (mean / median marked) | the same tasks sorted, longest first."""
    from statistics import mean, median
    scale, unit = (1000.0, "ms") if max(values) < 0.1 else (1.0, "s")
    vals = [v * scale for v in values]
    fig, (a1, a2) = _panels(width, height, 2, [1.1, 1.0])
    lo, hi = min(vals), max(vals)
    bins = max(5, min(15, int(len(vals) ** 0.5) + 2))
    if hi - lo < 1e-12:
        a1.hist(vals, bins=1, range=(lo - 0.5, hi + 0.5), color=PURPLE, edgecolor="white", zorder=3)
    else:
        a1.hist(vals, bins=bins, color=PURPLE, edgecolor="white", linewidth=0.5, zorder=3)
    a1.axvline(mean(vals), color=MAUVE, linewidth=1.4, zorder=4, label=f"mean {mean(vals):.3g} {unit}")
    a1.axvline(median(vals), color=LAVENDER, linewidth=1.4, linestyle="--", zorder=4,
               label=f"median {median(vals):.3g} {unit}")
    a1.legend(fontsize=7.5, frameon=False, loc="upper right")
    a1.set_xlabel(f"Task duration ({unit})", fontsize=8.5)
    a1.set_ylabel("Number of tasks", fontsize=8.5)
    a1.yaxis.set_major_locator(MaxNLocator(integer=True))
    _title(a1, "Task duration distribution")
    order = sorted(vals, reverse=True)
    xs = list(range(1, len(order) + 1))
    a2.vlines(xs, 0, order, color=LAVENDER, linewidth=1.2, zorder=2)
    a2.scatter(xs, order, s=14, color=PURPLE, zorder=3)
    a2.axhline(mean(vals), color=MAUVE, linewidth=1.0, zorder=1)
    a2.set_ylim(0, hi * 1.15 if hi > 0 else 1)
    a2.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    a2.set_xlabel("Task rank (longest first)", fontsize=8.5)
    a2.set_ylabel(f"Duration ({unit})", fontsize=8.5)
    _title(a2, f"Sorted tasks (n = {len(vals)})")
    fig.suptitle(title, fontsize=10, fontweight="bold", color=INK, x=0.01, ha="left")
    return _png(fig)


def _wrap_title(title, chars):
    """Wrap a panel title at its ' \u00b7 ' separators (never inside a segment, never leaving a dangling dot)."""
    lines, cur = [], ""
    for seg in str(title).split(" \u00b7 "):
        if cur and len(cur) + 3 + len(seg) > chars:
            lines.append(cur)
            cur = seg
        else:
            cur = f"{cur} \u00b7 {seg}" if cur else seg
    lines.append(cur)
    return "\n".join(lines)


def _pct_text(v):
    """0.4 % keeps its decimal; 37 % does not."""
    return f"{v:.1f}%" if v < 10 else f"{v:.0f}%"


def utilization_grid(panels, width=FULL_W, ncols=2):
    """Small multiples of per-worker utilization. ``panels``: [(title, [worker labels], [utilization 0..1], [tasks|None])].

    One panel per experiment, horizontal bars (worker ids stay readable), ONE common axis for all panels so they are
    comparable. The axis is 0-100 % when any worker is busy for at least half of the compute phase; otherwise it is
    shortened to the largest value (rounded up) so that low but real utilizations stay visible; the returned
    ``axis_max`` (percent) says which. Only real, observed workers are drawn; a worker's task count is added to its
    label when the record stores it.
    """
    n = len(panels)
    nrows = (n + ncols - 1) // ncols
    chars = max(12, int(width / ncols * 9))        # about how many bold 8.5 pt characters fit one panel title
    wrapped = [_wrap_title(p[0], chars) for p in panels]
    title_lines = max((t.count("\n") + 1 for t in wrapped), default=1)
    row_h = max(1.45, max(0.30 * len(p[1]) for p in panels) + 1.05 + 0.17 * (title_lines - 1))
    top = 100 * max((u for p in panels for u in p[2]), default=0.0)
    axis_max = 100 if top >= 50 else max(1.0, float(-(-top * 1.4 // 1)))
    fig = Figure(figsize=(width, row_h * nrows), dpi=DPI, facecolor="white", layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= n:
            ax.set_visible(False)
            continue
        title, labels, util, tasks = panels[k]
        title = wrapped[k]
        _style(ax, "x")
        ys = list(range(len(labels)))[::-1]
        pct = [100 * u for u in util]
        ax.barh(ys, pct, color=PURPLE, height=0.62, zorder=3)
        for y, v, t in zip(ys, pct, tasks):
            text = _pct_text(v) + (f" \u00b7 {t} task{'s' if t != 1 else ''}" if t is not None else "")
            ax.annotate(text, (v, y), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
        if axis_max == 100:
            ax.axvline(100, color=NEUTRAL, linewidth=0.8, linestyle="--", zorder=2)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylim(-0.7, len(labels) - 0.3)
        ax.set_xlim(0, axis_max * 1.55 if axis_max < 100 else 135)
        ax.set_xticks([0, 25, 50, 75, 100] if axis_max == 100 else
                      [t for t in _nice_ticks(axis_max)])
        ax.set_xlabel("Utilization (% of compute phase)", fontsize=8)
        ax.set_title(title, fontsize=8.5, fontweight="bold", color=INK, loc="left", pad=5)
    return _png(fig), row_h * nrows, axis_max


def _nice_ticks(axis_max):
    step = 1 if axis_max <= 5 else 2 if axis_max <= 10 else 5 if axis_max <= 25 else 10
    ticks, v = [], 0
    while v <= axis_max + 1e-9:
        ticks.append(v)
        v += step
    return ticks


def task_box_chart(labels, series, width=FULL_W):
    """One horizontal box plot of task durations per experiment (shared axis; log scale if spreads differ 50x+)."""
    from statistics import median
    n = len(labels)
    height = max(1.7, 0.38 * n + 1.0)
    biggest = max(max(v) for v in series)
    scale, unit = (1000.0, "ms") if biggest < 0.1 else (1.0, "s")
    data = [[x * scale for x in v] for v in series]
    fig, (ax,) = _panels(width, height, 1)
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ys = list(range(n))[::-1]
    box_kw = dict(positions=ys, widths=0.55, patch_artist=True, manage_ticks=False,
                  flierprops=dict(marker="o", markersize=3, markerfacecolor=MAUVE, markeredgewidth=0),
                  medianprops=dict(color=INK, linewidth=1.6), whiskerprops=dict(color="#8E8799", linewidth=1),
                  capprops=dict(color="#8E8799", linewidth=1))
    try:                                          # matplotlib >= 3.10: `vert` is deprecated (removed in 3.13)
        bp = ax.boxplot(data, orientation="horizontal", **box_kw)
    except TypeError:                             # older matplotlib has no `orientation`
        bp = ax.boxplot(data, vert=False, **box_kw)
    for box in bp["boxes"]:
        box.set(facecolor=LAVENDER, edgecolor=PURPLE, linewidth=1, zorder=3)
    meds = [median(d) for d in data]
    lows = [min(d) for d in data if min(d) > 0]
    if lows and max(max(d) for d in data) / min(lows) > 50:
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _p: ""))
    for y, m, d in zip(ys, meds, data):
        ax.annotate(f"{m:.3g} {unit}", (max(d), y), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel(f"Task duration ({unit}); label = median", fontsize=8.5)
    ax.margins(x=0.12)
    _title(ax, "Task duration per experiment")
    return _png(fig), height