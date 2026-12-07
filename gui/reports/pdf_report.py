"""Professional Performance PDF report (A4, reportlab).

``export_pdf_report(experiments, path)`` takes stored experiment dicts (``manager.load`` output) and writes
the report. Sections appear only when there is data for them; nothing is padded, estimated or invented, and
every unavailable value says why (see ``report_data.py`` for the rules). The page flow is continuous (no forced
page breaks), headings stay with their content, charts keep their captions, and tables repeat their header row.

Layout: a title banner with headline tiles, then the sections. Charts are consolidated into a few multi-panel
figures (one dashboard per workload that has something to compare, one resource figure, one time-breakdown, task
profiles and a utilization grid); a chart is drawn only when it compares real, recorded values.

Dependencies: ``reportlab`` (declared in gui/requirements.txt) and ``matplotlib``. If reportlab is missing a
``ReportDependencyError`` with the install command is raised; the GUI turns it into a readable message.
"""

import os
import platform
import tempfile
from datetime import datetime
from xml.sax.saxutils import escape

from ..services import results_model as RM
from . import charts as C
from . import report_data as D
from .report_data import NA, NOT_APPLICABLE

DEFAULT_TITLE = "Distributed Computing \u2013 Performance Report"
INSTALL_HINT = "pip install reportlab   (or: pip install -r gui/requirements.txt)"
MAX_UTILIZATION_CHARTS = 6
MAX_TASK_PROFILES = 1          # detailed profiles (distribution + sorted tasks)
MAX_TASK_BOXES = 12            # experiments in the comparison box plot
MAX_BREAKDOWN_ROWS = 12
MAX_ERROR_CHARS = 600


class ReportDependencyError(RuntimeError):
    """A package needed for the PDF report is not installed."""


def _import_reportlab():
    try:
        import reportlab  # noqa: F401
    except ImportError as exc:
        raise ReportDependencyError(
            f"PDF export needs the 'reportlab' package, which is not installed. Install it with:  {INSTALL_HINT}"
        ) from exc


def prepare_export():
    """Call on the UI thread right before ``export_pdf_report`` is started on a worker thread.

    reportlab is imported lazily, and that first import (hundreds of modules) allocates enough to start a garbage
    collection. If it runs inside the worker it finalises Tk objects (``tkinter.font.Font.__del__``,
    ``Variable.__del__``) there; Tk then waits for the UI thread (a stall of ~30 s) or raises 'main thread is not
    in main loop'. So: import everything on the UI thread, then collect pending garbage here, where finalising Tk
    objects is legal. A missing reportlab is ignored here; the worker reports it as ``ReportDependencyError``.
    """
    import gc
    try:
        from reportlab.lib import colors, enums, pagesizes, styles, units  # noqa: F401
        from reportlab.pdfgen import canvas  # noqa: F401
        from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether,  # noqa: F401
                                        PageTemplate, Paragraph, Spacer, Table, TableStyle)
    except ImportError:
        pass
    gc.collect()


def _e(text):
    return escape(str(text))


# ====================================================================== public API
def export_pdf_report(experiments, path, title=DEFAULT_TITLE, engines=None):
    """Write the report for ``experiments`` (list of stored experiment dicts) to ``path``; return ``path``.

    The file is written to a temporary file next to ``path`` and moved into place only when complete, so a
    failure never leaves a truncated PDF and never destroys an existing file.
    """
    _import_reportlab()
    model = D.build_report(experiments, engines=engines)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    if os.path.isdir(path):
        raise IsADirectoryError(f"{path!r} is a folder, not a file name")
    fd, tmp = tempfile.mkstemp(suffix=".pdf.tmp", dir=directory)
    os.close(fd)
    try:
        _build(model, tmp, title)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


# ====================================================================== document building
def _build(model, path, title):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas
    from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate

    class NumberedCanvas(canvas.Canvas):
        """Two-pass canvas: draws the running header and 'Page X of Y' once the page count is known."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved = []

        def showPage(self):
            self._saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved)
            for state in self._saved:
                self.__dict__.update(state)
                self._decorate(total)
                super().showPage()
            super().save()

        def _decorate(self, total):
            width, height = A4
            self.saveState()
            self.setFillColorRGB(0.059, 0.165, 0.278)                       # brand bar (navy) on every page
            self.rect(0, height - 0.32 * cm, width, 0.32 * cm, stroke=0, fill=1)
            self.setFillColorRGB(0.145, 0.388, 0.922)
            self.rect(0, height - 0.32 * cm, 3.2 * cm, 0.32 * cm, stroke=0, fill=1)
            self.setFont("Helvetica", 8)
            self.setFillColorRGB(0.42, 0.45, 0.50)
            self.setStrokeColorRGB(0.82, 0.85, 0.89)
            self.setLineWidth(0.5)
            if self._pageNumber > 1:                                         # page 1 has the title banner instead
                self.line(1.8 * cm, height - 1.45 * cm, width - 1.8 * cm, height - 1.45 * cm)
                self.drawString(1.8 * cm, height - 1.2 * cm, title)
                self.drawRightString(width - 1.8 * cm, height - 1.2 * cm,
                                     f"Generated {model.generated_at:%Y-%m-%d %H:%M}")
            self.line(1.8 * cm, 1.35 * cm, width - 1.8 * cm, 1.35 * cm)
            self.drawString(1.8 * cm, 0.9 * cm, f"{len(model.experiments)} experiment(s)")
            self.drawRightString(width - 1.8 * cm, 0.9 * cm, f"Page {self._pageNumber} of {total}")
            self.restoreState()

    doc = BaseDocTemplate(path, pagesize=A4, title=title, author="Distributed Computing GUI",
                          subject="Performance evaluation of distributed execution",
                          leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.9 * cm, bottomMargin=1.8 * cm)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body", leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame])])
    doc.build(_story(model, title, doc.width), canvasmaker=NumberedCanvas)


class _Kit:
    """Styles and small flowable factories shared by all sections."""

    NAVY, ACCENT, INK, MUTED = "#0f2a47", "#2563eb", "#1f2937", "#6b7280"
    ZEBRA, RULE, TILE = "#f3f6fa", "#cfd6e0", "#eef3fb"
    STATUS = {"completed": "#15803d", "partial": "#b45309", "failed": "#b91c1c", "cancelled": "#6b7280"}
    COVER = {"yes": ("#dcfce7", "#166534", "Yes"), "missing": ("#fef3c7", "#92400e", "N/A"),
             "na": ("#eef1f5", "#6b7280", "\u2014"),
             "incl": ("#e0e7ff", "#3730a3", "In time"), "short": ("#fee2e2", "#991b1b", "Too short")}

    def __init__(self, width):
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_RIGHT
        from reportlab.lib.styles import ParagraphStyle
        self.colors, self.width = colors, width
        base = dict(fontName="Helvetica", textColor=colors.HexColor(self.INK))
        self.body = ParagraphStyle("body", fontSize=9.5, leading=13.5, spaceAfter=4, **base)
        self.small = ParagraphStyle("small", parent=self.body, fontSize=8, leading=10.2, spaceAfter=0)
        self.note = ParagraphStyle("note", parent=self.small, textColor=colors.HexColor(self.MUTED), spaceBefore=3,
                                   spaceAfter=4)
        self.caption = ParagraphStyle("caption", parent=self.small, textColor=colors.HexColor(self.MUTED),
                                      fontName="Helvetica-Oblique", spaceBefore=3, spaceAfter=9)
        self.title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=18.5, leading=23,
                                    textColor=colors.white, spaceAfter=3)
        self.subtitle = ParagraphStyle("subtitle", fontName="Helvetica", fontSize=9.5, leading=13,
                                       textColor=colors.HexColor("#c7d6ee"), spaceAfter=0)
        self.banner_meta = ParagraphStyle("banner_meta", parent=self.subtitle, fontSize=8.5, leading=11,
                                          textColor=colors.HexColor("#93b4e8"), spaceBefore=8)
        self.h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=0,
                                 spaceAfter=0, textColor=colors.HexColor(self.NAVY), keepWithNext=1)
        self.h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=13.5, spaceBefore=9,
                                 spaceAfter=4, textColor=colors.HexColor(self.INK))
        self.bullet = ParagraphStyle("bullet", parent=self.body, leftIndent=12, bulletIndent=1, spaceAfter=4)
        self.cell = ParagraphStyle("cell", parent=self.small, fontSize=8, leading=10)
        self.cell_r = ParagraphStyle("cell_r", parent=self.cell, alignment=TA_RIGHT)
        self.cell_c = ParagraphStyle("cell_c", parent=self.cell, alignment=TA_CENTER)
        self.head = ParagraphStyle("head", parent=self.cell, fontName="Helvetica-Bold", textColor=colors.white)
        self.head_r = ParagraphStyle("head_r", parent=self.head, alignment=TA_RIGHT)
        self.head_c = ParagraphStyle("head_c", parent=self.head, alignment=TA_CENTER)
        self.tile_label = ParagraphStyle("tile_label", parent=self.small, fontName="Helvetica-Bold", fontSize=7.5,
                                         leading=9.5, textColor=colors.HexColor(self.MUTED))
        self.tile_value = ParagraphStyle("tile_value", parent=self.small, fontName="Helvetica-Bold", fontSize=19,
                                         leading=23, textColor=colors.HexColor(self.NAVY))
        self.tile_sub = ParagraphStyle("tile_sub", parent=self.small, fontSize=8, leading=10,
                                       textColor=colors.HexColor(self.MUTED))
        self._fig = 0

    # ---- text blocks
    def P(self, text, style=None):
        from reportlab.platypus import Paragraph
        return Paragraph(text, style or self.body)

    def bullets(self, items):
        from reportlab.platypus import Paragraph
        return [Paragraph(t, self.bullet, bulletText="\u2022") for t in items]

    def figure_caption(self, text):
        self._fig += 1
        return self.P(f"<b>Figure {self._fig}.</b> {text}", self.caption)

    def section(self, number, text):
        """Section heading with an accent rule; the CondPageBreak keeps it from being stranded at a page bottom."""
        from reportlab.lib.units import cm
        from reportlab.platypus import CondPageBreak, Spacer, Table, TableStyle
        bar = Table([[self.P(f"<font color='{self.ACCENT}'>{number}</font>&nbsp;&nbsp;{_e(text)}", self.h1)]],
                    colWidths=[self.width])
        bar.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.4, self.colors.HexColor(self.ACCENT)),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                                 ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        return [CondPageBreak(4.5 * cm), Spacer(1, 11), bar, Spacer(1, 7)]

    # ---- tables
    def table(self, header, rows, widths_cm, right=(), status_col=None):
        """Repeating header, zebra rows, wrapped cells. ``rows``: list of lists of str / Paragraph-ready markup."""
        from reportlab.lib.units import cm
        from reportlab.platypus import Paragraph, Table, TableStyle
        colors = self.colors
        data = [[Paragraph(h, self.head_r if i in right else self.head) for i, h in enumerate(header)]]
        for row in rows:
            data.append([Paragraph(str(c), self.cell_r if i in right else self.cell) for i, c in enumerate(row)])
        total = sum(widths_cm)
        widths = [w * cm * (self.width / (total * cm)) for w in widths_cm]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(self.NAVY)),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                 ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(self.RULE)),
                 ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor(self.RULE))]
        for i in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor(self.ZEBRA)))
        table.setStyle(TableStyle(style))
        return table

    def figure(self, png, width_in, height_in, caption):
        """A full-width figure kept together with its caption."""
        import io
        from reportlab.lib.units import inch
        from reportlab.platypus import Image, KeepTogether, Spacer
        return KeepTogether([Spacer(1, 6), Image(io.BytesIO(png), width=width_in * inch, height=height_in * inch),
                             self.figure_caption(caption)])

    def image_row(self, cells):
        """``cells``: list of (png_bytes, width_in, height_in, caption_markup); 1 or 2 per row, side by side."""
        import io
        from reportlab.lib.units import inch
        from reportlab.platypus import Image, KeepTogether, Table, TableStyle
        parts = []
        for png, w, h, caption in cells:
            parts.append([Image(io.BytesIO(png), width=w * inch, height=h * inch), self.figure_caption(caption)])
        widths = [self.width / 2.0] * 2 if len(parts) > 1 else [self.width]
        row = Table([parts], colWidths=widths, hAlign="LEFT")
        row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 0),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        return KeepTogether([row])

    def status(self, status):
        color = self.STATUS.get(status, self.INK)
        return f'<font color="{color}"><b>{_e(status)}</b></font>'


def _pct(value, digits=None):
    """Utilization as text: 0.4% keeps its decimal, 37% does not (``digits`` forces the number of decimals)."""
    pct = 100 * value
    return f"{pct:.{digits}f}%" if digits is not None else (f"{pct:.1f}%" if pct < 10 else f"{pct:.0f}%")


def _na(text=NA):
    return f'<font color="#6b7280">{_e(text)}</font>'


def _cfg(row):
    """'Multiprocessing x4' style label of an experiment row."""
    return RM.config_label(row.mode, row.n_workers, row.scheduling if row.mode != "sequential" else None,
                           None, show_sched=row.mode != "sequential" and row.scheduling not in (None, "-"),
                           show_chunk=False)


def _chart_label(mode, n_workers, scheduling, chunk, show_sched, show_chunk):
    """Axis label of a configuration: 'mp', 'x2', 'chunk 25,000' on separate lines (no cryptic abbreviations)."""
    text = RM.short_config_label(mode, n_workers, scheduling, None, show_sched, False).replace(" \u00d7", "\n\u00d7")
    if show_chunk and RM.is_number(chunk):
        text += f"\nchunk {int(chunk):,}"
    return text


def _row_label(row):
    """One-line chart label: 'Engine  config  #id'."""
    return _axis_label(row).replace("\n", "  ")


def _axis_label(row):
    """Three short lines for a chart axis: engine, configuration, experiment id suffix (links to the tables)."""
    engine = row.engine_label.split(" \u00b7 ")[0]
    return f"{engine}\n{RM.short_config_label(row.mode, row.n_workers)}\n#{row.short_id.rsplit('_', 1)[-1]}"


def _story(model, title, width):
    from reportlab.lib.units import cm
    from reportlab.platypus import Spacer

    kit = _Kit(width)
    story = [_banner(kit, model, title), Spacer(1, 10)]
    if not model.is_empty:
        story += [_kpi_tiles(kit, model), Spacer(1, 4)]
    n = [0]

    def h1(text):
        n[0] += 1
        return _Heading(kit.section(n[0], text))

    if model.is_empty:
        story += h1("Summary")
        story.append(kit.P("No experiments were selected, so there is nothing to report. Run an experiment from "
                           "<b>Configure &amp; Run</b> and export again."))
        return story

    story += _lead(h1("Executive Summary"), _summary(kit, model))
    story += _lead(h1("Experiment Overview"), _overview(kit, model) + _coverage(kit, model))
    if model.groups:
        story += _lead(h1("Performance Comparison"), _groups(kit, model) + _scalability(kit, model))
    story += _lead(h1("Resource Utilization"), _resources(kit, model))
    story += _lead(h1("Task Execution Analysis"), _task_execution(kit, model))
    story += _lead(h1("Worker Analysis"), _worker_analysis(kit, model))
    problems = _problems(kit, model)
    if problems:
        story += _lead(h1("Failures, fault events and excluded records"), problems)
    insights = _insights(kit, model)
    if insights:
        story += _lead(h1("Technical Insights and Conclusions"), insights)
    story += _lead(h1("Definitions and Measurement Notes"), _appendix(kit, h1, model))
    return _guard_h2(story, kit)


def _guard_h2(story, kit):
    """A sub-heading needs room for itself plus a table header and two rows (4 cm), else it moves to the next page."""
    from reportlab.lib.units import cm
    from reportlab.platypus import CondPageBreak, Paragraph
    out = []
    for flowable in story:
        if isinstance(flowable, Paragraph) and flowable.style.name == kit.h2.name:
            out.append(CondPageBreak(4 * cm))
        out.append(flowable)
    return out


class _Heading(list):
    """A section heading (list of flowables) that ``_lead`` keeps together with the content that follows."""


def _lead(heading, content, keep=2, width=17.4 * 28.3465, limit=7.5 * 28.3465):
    """heading + the first ``keep`` flowables of the section as one unit, so a heading is never stranded.

    When that unit is taller than ``limit`` (a long table) keeping it together would leave a big gap at the page
    bottom, so only a minimum-room check is used and the table is free to split (its header row repeats).
    """
    from reportlab.lib.units import cm
    from reportlab.platypus import CondPageBreak, KeepTogether
    head = list(heading)
    first = list(content[:keep])
    try:
        height = sum(f.wrap(width, 10 ** 4)[1] + getattr(f, "getSpaceBefore", lambda: 0)() for f in head + first)
    except Exception:                                                   # never let layout estimation break a report
        height = 0
    if height > limit:
        return [CondPageBreak(5 * cm)] + head + list(content)
    return [KeepTogether(head + first)] + list(content[keep:])


# ====================================================================== sections
def _banner(kit, model, title):
    """Dark title banner: report title, one-line description, generation time."""
    from reportlab.platypus import Table, TableStyle
    colors = kit.colors
    inner = [kit.P(_e(title), kit.title),
             kit.P("Execution time, speedup, efficiency, resource usage, task execution and worker distribution. "
                   "Every value is a stored measurement or is derived from stored values; anything unavailable is "
                   "marked and explained.", kit.subtitle),
             kit.P(_banner_meta(model), kit.banner_meta)]
    table = Table([[inner]], colWidths=[kit.width])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(kit.NAVY)),
                               ("LINEBELOW", (0, 0), (-1, -1), 4, colors.HexColor(kit.ACCENT)),
                               ("LEFTPADDING", (0, 0), (-1, -1), 16), ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                               ("TOPPADDING", (0, 0), (-1, -1), 16), ("BOTTOMPADDING", (0, 0), (-1, -1), 14)]))
    return table


def _host_text():
    import psutil
    try:
        ram = f", {psutil.virtual_memory().total / 1024 ** 3:.1f} GB RAM"
    except Exception:                                                    # never let a probe break the report
        ram = ""
    return f"{os.cpu_count() or '?'} CPU core(s){ram} ({platform.system()})"


def _banner_meta(model):
    first, last = model.date_range
    period = "" if not first else (first if first == last else f"{first} to {last}")
    parts = [f"Generated {model.generated_at:%Y-%m-%d %H:%M}", f"{len(model.experiments)} experiment(s)"]
    if model.engines_used:
        parts.append("Engines: " + ", ".join(model.engines_used))
    if model.modes_used:
        parts.append("Modes: " + ", ".join(model.modes_used))
    if period:
        parts.append(f"Run {period}")
    parts.append(f"PDF created on {_host_text()}")
    return _e("  \u00b7  ".join(parts))


def _kpi_tiles(kit, model):
    """Four headline tiles (see ``report_data.headline_kpis``): facts of the stored data, or an explicit N/A."""
    from reportlab.platypus import Table, TableStyle
    colors = kit.colors
    tiles = D.headline_kpis(model)
    gap = 0.28 * 28.3465
    tile_w = (kit.width - gap * (len(tiles) - 1)) / len(tiles)
    row, widths = [], []
    for i, t in enumerate(tiles):
        value_style = kit.tile_value
        if t.tone == "na":
            value_style = kit.tile_value.clone("tile_na", textColor=colors.HexColor("#9aa4b2"))
        elif t.tone == "warn":
            value_style = kit.tile_value.clone("tile_warn", textColor=colors.HexColor("#b45309"))
        row.append([kit.P(_e(t.label.upper()), kit.tile_label), kit.P(_e(t.value), value_style),
                    kit.P(_e(t.sub), kit.tile_sub)])
        widths.append(tile_w)
        if i < len(tiles) - 1:
            row.append("")
            widths.append(gap)
    table = Table([row], colWidths=widths)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 8),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 9), ("LEFTPADDING", (0, 0), (-1, -1), 10),
             ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    for i in range(0, len(row), 2):
        accent = {"ok": kit.ACCENT, "warn": "#d97706", "na": "#cbd5e1"}[tiles[i // 2].tone]
        style += [("BACKGROUND", (i, 0), (i, 0), colors.HexColor(kit.TILE)),
                  ("LINEBEFORE", (i, 0), (i, 0), 3, colors.HexColor(accent))]
    table.setStyle(TableStyle(style))
    return table


def _summary(kit, model):
    counts = model.status_counts
    order = [s for s in ("completed", "partial", "failed", "cancelled") if s in counts] + \
            [s for s in counts if s not in ("completed", "partial", "failed", "cancelled")]
    status_text = ", ".join(f"{counts[s]} {_e(s)}" for s in order)
    items = [f"<b>{len(model.experiments)}</b> experiment(s): {status_text}."]

    for g in model.groups:
        compared = [r for r in g.rows if r.role == "compared"]
        baseline = next((r for r in g.rows if r.role == "baseline"), None)
        if compared:
            best = max(compared, key=lambda r: r.data["speedup"])
            d = best.data
            cfg = RM.config_label(d["mode"], d["n_workers"], d["scheduling"], d["chunk_size"], True, False)
            s = d["speedup"]
            if s >= 1.0:
                sentence = (f"<b>{_e(g.label)}</b>: best configuration {_e(cfg)} ran in "
                            f"{D.f_seconds(d['execution_time'])} against a sequential baseline of "
                            f"{D.f_seconds(best.baseline_time)}: speedup {s:.2f}\u00d7, efficiency "
                            f"{D.f_pct(d['efficiency'], ratio=True)}.")
            else:
                sentence = (f"<b>{_e(g.label)}</b>: <b>no parallel configuration beat the sequential baseline</b> "
                            f"({D.f_seconds(best.baseline_time)}). The closest, {_e(cfg)}, took "
                            f"{D.f_seconds(d['execution_time'])}: speedup {s:.2f}\u00d7 ({1 / s:.0f}\u00d7 slower), "
                            f"efficiency {D.f_pct(d['efficiency'], ratio=True)}.")
            items.append(sentence)
        elif any(r.role == "no_baseline" for r in g.rows):
            items.append(f"<b>{_e(g.label)}</b>: speedup and efficiency are <b>N/A</b> "
                         f"(no sequential run of this engine and size in the report).")
        elif baseline is not None:
            items.append(f"<b>{_e(g.label)}</b>: sequential run only ({D.f_seconds(baseline.data['execution_time'])}); "
                         f"no parallel run to compare.")

    parallel = [r for r in model.experiments if not r.is_sequential]
    with_workers = [r for r in parallel if r.workers.available]
    with_imbalance = [r for r in parallel if r.workers.imbalance is not None]
    if parallel:
        items.append(f"Per-worker utilization is stored for <b>{len(with_workers)}</b> of {len(parallel)} parallel "
                     f"experiment(s); load imbalance could be determined for <b>{len(with_imbalance)}</b>.")
    if model.excluded:
        items.append(f"{len(model.excluded)} repetition record(s) were excluded from speedup/efficiency because they "
                     f"are not clean runs (details in the last sections).")
    return kit.bullets(items) + [kit.P(_e(note), kit.note) for note in model.notes]


def _overview(kit, model):
    rows = []
    for r in model.experiments:
        chunk = D.f_int(r.chunk_resolved) if r.chunk_resolved else (D.f_int(r.chunk_configured, "auto")
                                                                    if r.reps_recorded == 0 else "none")
        exec_cell = D.f_seconds(r.exec_median) if r.exec_median is not None else _na()
        if r.reps_recorded > 1 and r.exec_min is not None:
            exec_cell += f"<br/><font color='#6b7280'>{D.f_seconds(r.exec_min)} \u2013 {D.f_seconds(r.exec_max)}</font>"
        size = f"{D.f_int(r.data_size)}<br/><font color='#6b7280'>chunk {chunk}</font>"
        rows.append([_e(r.short_id), _e(r.engine_label), _e(_cfg(r)),
                     size, f"{r.reps_recorded}/{r.reps_configured}", exec_cell, kit.status(r.status)])
    table = kit.table(["Experiment", "Engine", "Mode", "Size / chunk", "Reps", "Exec. time (median)", "Status"], rows,
                      [3.6, 2.9, 2.8, 2.2, 1.1, 2.7, 2.1], right=(3, 4, 5))
    text = ("Execution time = the engine's timed phase. Where an engine reports pool / cluster start-up separately it "
            "is excluded and shown in the start-up column; the graph multiprocessing engine does not, so its "
            "execution time includes creating and closing the pool. With several repetitions the median is shown "
            "with the min\u2013max range. Reps = recorded / configured repetitions. Chunk = chunk size actually used "
            "by the engine (none = not chunked).")
    return [table, kit.P(text, kit.note)]


def _coverage(kit, model):
    """Which measurements exist for each experiment: makes every N/A of the report visible at a glance."""
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, Table, TableStyle
    rows = [r for r in model.experiments if r.reps_recorded > 0]
    if not rows:
        return []
    colors = kit.colors
    cols = D.COVERAGE_COLUMNS
    data = [[Paragraph("Experiment", kit.head)] + [Paragraph(c, kit.head_c) for c in cols]]
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(kit.NAVY)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
             ("LINEBELOW", (0, 0), (-1, -1), 1.5, colors.white), ("LINEBEFORE", (1, 0), (-1, -1), 1.5, colors.white)]
    for i, r in enumerate(rows, 1):
        line = [Paragraph(_e(r.short_id), kit.cell)]
        for j, (_col, state) in enumerate(D.coverage_row(r), 1):
            bg, fg, text = kit.COVER[state]
            line.append(Paragraph(f"<font color='{fg}'><b>{text}</b></font>", kit.cell_c))
            style.append(("BACKGROUND", (j, i), (j, i), colors.HexColor(bg)))
        data.append(line)
    widths = [4.2 * cm] + [(kit.width - 4.2 * cm) / len(cols)] * len(cols)
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle(style))
    note = kit.P("<b>Yes</b> = stored; <b>N/A</b> = not stored, so it is left blank everywhere in this report; "
                 "<b>\u2014</b> = does not apply (e.g. a sequential run has no pool start-up, no inter-process "
                 "overhead and one worker); <b>In time</b> = start-up is part of the execution time; "
                 "<b>Too short</b> = run too short for the CPU timer, CPU values withheld.", kit.note)
    return [kit.P("Measurement coverage", kit.h2), table, note]


def _groups(kit, model):
    out = []
    startup_ids = {r.id for r in model.experiments if r.timing_includes_startup}
    end_to_end = False
    for g in model.groups:
        out.append(kit.P(_e(g.label), kit.h2))
        show_sched, show_chunk = RM.group_axis_options(g.view_group)
        rows = []
        for r in g.rows:
            d = r.data
            cfg = RM.config_label(d["mode"], d["n_workers"], d["scheduling"], d["chunk_size"], True, show_chunk)
            time_cell = D.f_seconds(d["execution_time"])
            if (d.get("repetitions") or 1) > 1:
                time_cell += f"<br/><font color='#6b7280'>{int(d['repetitions'])} reps</font>"
            if r.role == "baseline":
                base, sp, ef = "\u2014", "<i>baseline</i>", "\u2014"
            elif r.role == "compared":
                s = d["speedup"]
                base = f"{D.f_seconds(r.baseline_time)}<br/><font color='#6b7280'>{_e(r.baseline_match)}</font>"
                sp = f"<b>{s:.2f}\u00d7</b>"
                if s < 1.0:
                    sp += f"<br/><font color='#b91c1c'>{1 / s:.0f}\u00d7 slower</font>"
                ef = D.f_pct(d["efficiency"], ratio=True)
                if d["experiment_id"] in startup_ids:
                    end_to_end = True
                    time_cell += "<br/><font color='#6b7280'>incl. pool start-up</font>"
            else:
                base, sp, ef = _na("no baseline"), _na(), _na()
            rows.append([_e(d["short_id"]), _e(cfg), str(int(d["n_workers"])), time_cell, base, sp, ef])
        out.append(kit.table(["Experiment", "Configuration", "Workers", "Exec. time (median)", "Sequential baseline",
                              "Speedup", "Efficiency"], rows, [3.5, 3.3, 1.5, 2.4, 3.1, 1.6, 1.9], right=(2, 3, 5, 6)))
        reasons = sorted({r.reason for r in g.rows if r.role == "no_baseline"})
        for reason in reasons:
            out.append(kit.P(f"N/A: {_e(reason)}.", kit.note))
        out += _group_charts(kit, g, show_sched, show_chunk)
    text = ("Speedup S = T_seq / T_par; efficiency E = S / workers (1.0 = ideal). T_seq is the median execution time of "
            "the sequential run of the same engine and data size (same chunk size; otherwise the fastest sequential "
            "run of that engine and size). Every row is one stored experiment; experiments are never pooled.")
    if end_to_end:
        text += (" Rows marked <i>incl. pool start-up</i> are end-to-end times: the engine times the creation and "
                 "closing of the worker pool together with the work.")
    out.append(kit.P(text, kit.note))
    return out


def _group_charts(kit, g, show_sched, show_chunk):
    """One dashboard per workload, drawn whenever there are at least two configurations to compare visually."""
    rows = g.rows
    if len(rows) < 2:
        return []
    labels = [_chart_label(r.data["mode"], r.data["n_workers"], r.data["scheduling"], r.data["chunk_size"],
                           show_sched, show_chunk) for r in rows]
    times = [r.data["execution_time"] for r in rows]
    whiskers = [(r.data.get("execution_time_min"), r.data.get("execution_time_max"))
                if (r.data.get("repetitions") or 1) > 1 else None for r in rows]
    speedups = [r.data["speedup"] if r.role == "compared" else None for r in rows]
    effs = [r.data["efficiency"] if r.role == "compared" else None for r in rows]
    png = C.comparison_dashboard(labels, [r.data["mode"] for r in rows], times, whiskers,
                                 [int(r.data["n_workers"]) for r in rows], speedups, effs)
    cap = f"{_e(g.label)}. Execution time (median"
    cap += "; whiskers = min\u2013max over repetitions)" if any(whiskers) else ")"
    if any(v is not None for v in speedups):
        cap += (", speedup against the sequential baseline (dashed marker = ideal speedup, equal to the number of "
                "workers) and parallel efficiency (dashed line = 100%).")
    else:
        cap += "."
    return [kit.figure(png, C.FULL_W, 2.7, cap)]


def _scalability(kit, model):
    """Scalability: speedup against the number of workers, and execution time against data size.

    A curve is drawn only when there are enough distinct configurations to call it one (3+ worker counts, 2+ data
    sizes); otherwise the section says what is missing instead of presenting a two-point comparison as scaling.
    """
    from reportlab.lib.units import cm
    from reportlab.platypus import CondPageBreak
    out, cells = [], []

    charts, notes = D.worker_scaling(model)
    for c in charts:
        top = c["max_workers"]
        png = C.line_chart(c["series"], f"Speedup vs workers", "Workers", "Speedup (T_seq / T_par)",
                           ideal=list(range(1, top + 1)), width=C.HALF_W, height=2.6)
        cells.append((png, C.HALF_W, 2.6, f"{_e(c['label'])}: measured speedup against the number of workers "
                                          f"(dashed line = ideal linear speedup; the sequential baseline is the "
                                          f"point at 1 worker)."))

    df = model.comparison_df
    size_notes = []
    if df is not None and len(df):
        for engine in sorted(df["engine"].unique()):
            sub = df[df["engine"] == engine]
            if sub["data_size"].nunique() < 2:
                continue
            series = {}
            for mode in ("sequential", "multiprocessing", "distributed"):
                m = sub[sub["mode"] == mode]
                if m.empty:
                    continue
                best = m.groupby("data_size")["execution_time"].min().sort_index()
                series[mode] = list(zip(best.index.astype(float), best.values.astype(float)))
            if series:
                label = D.engine_display(engine)
                cells.append((C.scalability_chart(series, f"Scalability: {label}"), C.HALF_W, 2.6,
                              f"{_e(label)}: execution time against data size (fastest configuration per mode, "
                              f"log-log axes)."))
        if not cells:
            size_notes.append("Only one data size per workload was run, so no data-size scaling curve is drawn.")

    out.append(CondPageBreak(5 * cm))
    out.append(kit.P("Scalability", kit.h2))
    if cells:
        for i in range(0, len(cells), 2):
            out.append(kit.image_row(cells[i:i + 2]))
    for text in notes + size_notes:
        out.append(kit.P(_e(text), kit.note))
    if notes and not charts:
        out.append(kit.P("Two configurations (a sequential run and one parallel run) are enough for a speedup "
                         "comparison but not for a scalability claim: that needs the same workload run with several "
                         "worker counts (for example 1, 2, 4, 8).", kit.note))
    return out


def _resources(kit, model):
    rows, used, short = [], [], {}
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        used.append(r)
        basis = {D.CPU_BASIS_SYSTEM: "system-wide", D.CPU_BASIS_TREE: "experiment processes",
                 D.CPU_BASIS_UNKNOWN: "unspecified"}[r.cpu_basis]
        cores = f"{r.cpu_cores:.2f}" if r.cpu_cores is not None else _na()
        rows.append([_e(r.short_id), _e(_cfg(r)), D.f_pct(r.cpu_avg, digits=1), D.f_pct(r.cpu_peak, digits=1), cores,
                     _e(basis) if r.cpu_avg is not None else _na(), D.f_mb(r.peak_memory_mb),
                     D.f_mb(r.memory_increase_mb)])
        if r.cpu_note:
            short.setdefault(r.cpu_note, []).append(r.short_id)
    if not rows:
        return [kit.P("No repetition with resource measurements was recorded.")]
    notes = ("Over the repetitions: Avg CPU = median, Peak CPU, Peak memory and Increase = highest value. CPU % is the "
             "share of all logical cores of the machine that ran the experiment (its core count is not stored; the "
             "hardware in the header is the exporting machine); Cores used = CPU seconds \u00f7 monitored seconds. "
             "The CPU basis depends on the engine: <i>system-wide</i> includes other programs, <i>experiment "
             "processes</i> counts only the driver and its workers; the two must not be compared with each other. "
             "Peak memory = driver plus all workers (upper bound, not per worker) and includes what the driver already "
             "held before the run; Increase = peak minus that starting level. N/A = not stored.")
    out = [kit.table(["Experiment", "Configuration", "Avg CPU", "Peak CPU", "Cores used", "CPU basis", "Peak memory",
                      "Increase"], rows, [3.5, 3.0, 1.4, 1.4, 1.4, 2.5, 1.8, 1.7], right=(2, 3, 4, 6, 7)),
           kit.P(notes, kit.note)]
    for text, ids in short.items():
        out.append(kit.P(f"{', '.join(_e(i) for i in ids)}: CPU N/A \u2013 {_e(text)}.", kit.note))

    shown = used[:MAX_BREAKDOWN_ROWS]
    has_data = [r for r in shown if r.cpu_avg is not None or r.peak_memory_mb is not None]
    if len(has_data) >= 2:                     # a chart needs at least two experiments to compare
        height = max(2.3, 0.46 * len(has_data) + 1.3)
        png = C.resource_chart([_row_label(r) for r in has_data], [r.cpu_avg for r in has_data],
                               [r.cpu_peak for r in has_data], [r.cpu_basis == D.CPU_BASIS_SYSTEM for r in has_data],
                               [r.peak_memory_mb for r in has_data], height=height)
        cap = ("CPU usage (average and peak) and peak memory per experiment; row labels give the engine, the "
               "configuration and the experiment id suffix. Hatched CPU bars are <i>system-wide</i> readings and "
               "are not comparable with the other bars; the experiments may be different workloads.")
        out.append(kit.figure(png, C.FULL_W, height, cap))
        if len(used) > len(shown):
            out.append(kit.P(f"The chart shows the first {len(shown)} of {len(used)} experiments; the table lists all.",
                             kit.note))
    return out


def _task_execution(kit, model):
    """Task execution and timing: the per-experiment table, the startup/overhead breakdown chart, and the
    task-duration distribution charts (box plot across experiments, detailed profile of the busiest one)."""
    out = []
    rows = []
    startup_notes = {}       # reason -> experiment ids (identical notes are printed once)
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        tasks = (f"{D.f_int(r.tasks_per_rep)} / {D.f_int(r.failed_per_rep, '0')}"
                 if r.tasks_per_rep is not None else _na())
        if r.is_sequential:
            startup = _na(NOT_APPLICABLE)
        elif r.timing_includes_startup and r.startup_median is not None:
            startup = f"{D.f_seconds(r.startup_median)}<br/><font color='#3730a3'>inside exec. time</font>"
        elif r.startup_median is not None:
            startup = f"{D.f_seconds(r.startup_median)}<br/><font color='#6b7280'>separate phase</font>"
        elif r.timing_includes_startup:
            startup = "<font color='#3730a3'>in exec. time</font>"
        else:
            startup = _na()
            startup_notes.setdefault(r.startup_note or "not stored in the experiment record", []).append(r.short_id)
        ts = r.task_stats
        task_time = (f"{D.f_seconds(ts['mean'])}<br/><font color='#6b7280'>{D.f_seconds(ts['min'])} \u2013 "
                     f"{D.f_seconds(ts['max'])}</font>") if ts else _na()
        if r.overhead is not None:
            over = D.f_seconds(r.overhead)
            if r.overhead_fraction is not None:
                over += f"<br/><font color='#6b7280'>{D.f_pct(r.overhead_fraction, ratio=True)} of compute</font>"
        else:
            over = _na(NOT_APPLICABLE if r.is_sequential else NA)
        rows.append([_e(r.short_id), _e(_cfg(r)), tasks, startup, task_time, over])
    if rows:
        out.append(kit.P("Task execution and timing", kit.h2))
        out.append(kit.table(["Experiment", "Configuration", "Tasks per repetition done / failed", "Start-up",
                              "Task time mean (min\u2013max)", "Est. non-compute overhead"], rows,
                             [3.5, 3.2, 2.2, 1.9, 3.1, 3.2], right=(2, 3, 4, 5)))
        out.append(kit.P("\u2014 = not applicable (sequential run); N/A = not stored. Tasks are counted per repetition "
                         "(a sequential run is one task: the whole job). Overhead is the engine's <i>estimate</i> of "
                         "non-compute time (dispatch, transfer, idle waiting, imbalance), <b>not</b> a measured "
                         "communication time = compute phase \u2212 (sum of task times \u00f7 workers).", kit.note))
        for text, ids in startup_notes.items():
            out.append(kit.P(f"{', '.join(_e(i) for i in ids)}: start-up N/A \u2013 {_e(text)}.", kit.note))

    breakdown = D.time_breakdown_rows(model)[:MAX_BREAKDOWN_ROWS]
    if breakdown:
        height = max(1.9, 0.5 * len(breakdown) + 1.35)
        png = C.time_breakdown_chart([_row_label(r) for r, *_ in breakdown],
                                     [b[1] for b in breakdown], [b[2] for b in breakdown], [b[3] for b in breakdown],
                                     [b[4] for b in breakdown], height=height)
        out.append(kit.figure(png, C.FULL_W, height,
                              "Start-up and overhead breakdown. Compute + driver work = the timed phase minus the "
                              "engine's <i>estimated</i> non-compute overhead (dispatch, transfer, idle waiting, "
                              "imbalance) and minus start-up. Start-up is stacked in front of the execution time "
                              "when the engine reports it separately (Dask, K-Means); a hatched start-up segment is "
                              "already part of the timed phase (graph multiprocessing creates and closes its pool "
                              "inside it). Start-up is drawn only where it was recorded."))

    with_tasks = [r for r in model.experiments if len(r.task_times) >= 3]
    with_tasks.sort(key=lambda r: -len(r.task_times))
    profiles = with_tasks[:MAX_TASK_PROFILES]
    boxed = with_tasks[:MAX_TASK_BOXES]
    if len(boxed) >= 2:
        png, height = C.task_box_chart([_row_label(r) for r in boxed], [r.task_times for r in boxed])
        out.append(kit.figure(png, C.FULL_W, height,
                              "Distribution of task durations per experiment (box = middle 50% of tasks, line = "
                              "median, whiskers = 1.5 \u00d7 IQR, dots = outliers; all repetitions pooled). Only "
                              "experiments with at least 3 recorded task times are drawn; they may be different "
                              "workloads, so compare spread rather than absolute duration."))
    for r in profiles:
        out.append(kit.figure(C.task_profile_chart(r.task_times, f"{r.engine_label} \u00b7 {_cfg(r)}", height=2.25),
                              C.FULL_W, 2.25,
                              f"{_e(r.short_id)}: durations of the {len(r.task_times)} recorded tasks (all "
                              f"repetitions). Left: distribution with mean and median; right: the same tasks sorted "
                              f"from longest to shortest."))
    if len(with_tasks) > len(boxed):
        out.append(kit.P(f"Task-time charts are shown for {len(boxed)} of {len(with_tasks)} experiments "
                         f"(those with the most recorded tasks); the detailed profile is the one with the most tasks.",
                         kit.note))
    if not rows and not with_tasks:
        out.append(kit.P("No task execution measurements were recorded."))
    return out


def _worker_analysis(kit, model):
    """Worker distribution: per-experiment coverage, per-worker busy values, and the utilization chart grid."""
    out = []
    wrows = []
    grouped = {}       # reason -> experiment ids (identical notes are printed once)
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        w = r.workers
        if w.available:
            utils = [x.utilization for x in w.rows]
            observed = f"{w.observed_workers} / {D.f_int(r.n_workers)}"
            util = (f"{_pct(min(utils))} \u2013 {_pct(max(utils))}" if len(utils) > 1 else _pct(utils[0]))
            counts = [x.tasks for x in w.rows if x.tasks is not None]
            tasks_cell = (f"{min(counts)} \u2013 {max(counts)}" if len(counts) == len(w.rows) and min(counts) != max(counts)
                          else (str(counts[0]) if len(counts) == len(w.rows) else _na()))
        elif r.is_sequential:
            observed, util, tasks_cell = _na(NOT_APPLICABLE), _na(NOT_APPLICABLE), _na(NOT_APPLICABLE)
        else:
            observed, util, tasks_cell = _na(f"N/A / {D.f_int(r.n_workers)}"), _na(), _na()
        if w.imbalance is not None:
            imb = f"{w.imbalance:.2f}" + ("" if w.imbalance_status == "derived" else " <font color='#6b7280'>(reported)</font>")
        elif w.imbalance_status == "not_applicable":
            imb = _na(NOT_APPLICABLE)
        else:
            imb = _na()
        wrows.append([_e(r.short_id), _e(_cfg(r)), observed, tasks_cell, util, imb,
                      _e(f"rep {w.rep_index} of {w.rep_total}") if w.available
                      else (_na(NOT_APPLICABLE) if r.is_sequential else _na())])
        if w.available and w.imbalance is None and w.imbalance_status != "not_applicable" and w.imbalance_reason:
            grouped.setdefault(f"load imbalance N/A \u2013 {_e(w.imbalance_reason)}", []).append(r.short_id)
        if not w.available and w.reason and not r.is_sequential:
            grouped.setdefault(f"worker utilization N/A \u2013 {_e(w.reason)}", []).append(r.short_id)
        for n in w.notes:
            grouped.setdefault(_e(n), []).append(r.short_id)
    if wrows:
        out.append(kit.P("Worker distribution", kit.h2))
        out.append(kit.table(["Experiment", "Configuration", "Workers seen / configured", "Tasks per worker (min\u2013max)",
                              "Utilization (min\u2013max)", "Load imbalance", "Repetition shown"], wrows,
                             [3.4, 3.0, 2.0, 2.3, 2.4, 1.8, 2.0], right=(2, 3, 4, 5)))
        out.append(kit.P("Load imbalance = max(busy) \u00f7 mean(busy); 1.00 = balanced. \u2014 = not applicable (single "
                         "worker); N/A = cannot be determined from the stored data. Workers are different processes in "
                         "every repetition, so nothing is averaged across repetitions: the repetition closest to the median "
                         "execution time is shown.", kit.note))
        for text, ids in grouped.items():
            out.append(kit.P(f"{', '.join(_e(i) for i in ids)}: {text}.", kit.note))

    # A utilization chart compares workers, so it needs at least two observed ones; a single worker's value is
    # already in the table above (a one-bar chart adds nothing and was mistaken for a data error).
    charted = [r for r in model.experiments if r.workers.available and r.workers.observed_workers >= 2]
    charted.sort(key=lambda r: (-r.workers.observed_workers, -(r.exec_median or 0)))
    shown = charted[:MAX_UTILIZATION_CHARTS]

    if shown:
        # the chart carries the worker ids only as an image: repeat them (and the exact values) as compact text
        detail = []
        for r in shown:
            parts = [f"{_e(x.label)} \u00b7 {_pct(x.utilization, 1)}"
                     + (f" \u00b7 {D.f_seconds(x.busy)} busy" if x.busy is not None else "")
                     + (f" \u00b7 {x.tasks} task{'s' if x.tasks != 1 else ''}" if x.tasks is not None else "")
                     for x in r.workers.rows]
            detail.append([_e(r.short_id), _e(_cfg(r)), "<br/>".join(parts)])
        out.append(kit.P("Per-worker values", kit.h2))
        out.append(kit.table(["Experiment", "Configuration", "Worker process \u00b7 utilization \u00b7 busy time \u00b7 tasks"],
                             detail, [3.6, 3.2, 10.6]))
        out.append(kit.P("Worker = the process id the engine stored (PID). Utilization = busy time \u00f7 compute-phase "
                         "time of that worker, for the repetition named in the table above. Only workers that ran "
                         "tasks appear; configured workers that ran nothing were not recorded and are not invented.",
                         kit.note))
        panels = [(f"{r.short_id.rsplit('_', 1)[-1]} \u00b7 {_cfg(r)} \u00b7 rep {r.workers.rep_index}/{r.workers.rep_total}",
                   [x.label for x in r.workers.rows], [x.utilization for x in r.workers.rows],
                   [x.tasks for x in r.workers.rows]) for r in shown]
        png, height, axis_max = C.utilization_grid(panels)
        ids = ", ".join(_e(r.short_id) for r in shown)
        axis = ("a 0\u2013100% axis" if axis_max == 100 else
                f"one common 0\u2013{axis_max:g}% axis (shortened because no worker was busy for even half of the "
                f"compute phase; a full 0\u2013100% axis would hide the differences)")
        out.append(kit.figure(png, C.FULL_W, height,
                              f"Worker utilization and task distribution: one panel per experiment, one bar per worker "
                              f"process that ran tasks, labelled with its utilization and task count (panel titles: "
                              f"experiment id suffix, configuration, repetition shown; full ids: {ids}). All panels share "
                              f"{axis}."))
    if len(charted) > len(shown):
        out.append(kit.P(f"Charts and per-worker values are shown for {len(shown)} of {len(charted)} experiments with "
                         f"two or more observed workers (those with the most workers); all of them are in the "
                         f"distribution table above.", kit.note))
    single = sum(1 for r in model.experiments if r.workers.available and r.workers.observed_workers < 2)
    if single:
        out.append(kit.P(f"{single} experiment(s) with a single observed worker have no utilization chart: "
                         f"there is nothing to compare, and the value is in the distribution table above.", kit.note))
    if not wrows:
        out.append(kit.P("No worker-distribution measurements were recorded."))
    return out


def _problems(kit, model):
    out = []
    failed = [r for r in model.experiments if r.error or r.status in ("failed", "partial", "cancelled")]
    if failed:
        out.append(kit.P("Experiments that did not complete cleanly", kit.h2))
        rows = []
        for r in failed:
            err = (r.error or "no error message stored")
            err = err if len(err) <= MAX_ERROR_CHARS else err[:MAX_ERROR_CHARS] + " \u2026"
            rows.append([_e(r.short_id), _e(r.engine_label), kit.status(r.status),
                         f"{r.reps_recorded}/{r.reps_configured}", _e(err)])
        out.append(kit.table(["Experiment", "Engine", "Status", "Reps", "Message"], rows, [3.6, 3.0, 1.6, 1.1, 8.1],
                             right=(3,)))
    events = [r for r in model.experiments if r.fault_events or r.fault_summary]
    if events:
        out.append(kit.P("Fault tolerance indicators", kit.h2))
        rows = []
        for r in events:
            s = r.fault_summary

            def val(key, s=s):
                return NA if not s or s.get(key) is None else D.f_int(s[key])
            rows.append([_e(r.short_id), val("retries"), val("recoveries"), val("failures"),
                         val("workers_lost"), val("recovered_tasks")])
        out.append(kit.table(["Experiment", "Retries", "Recoveries", "Failures", "Workers lost", "Recovered tasks"],
                             rows, [4.0, 2.2, 2.6, 2.2, 3.0, 3.4], right=(1, 2, 3, 4, 5)))
        out.append(kit.P("Totals over all repetitions, counted from the event categories (retry / recovery / "
                         "failure). N/A = no fault data stored for that experiment.", kit.note))
    for r in events:
        if not r.fault_events:
            continue
        out.append(kit.P(f"Fault events \u2013 {_e(r.short_id)}", kit.h2))
        rows = []
        for ev in r.fault_events[:40]:
            is_d = isinstance(ev, dict)
            detail = RM.describe_fault_event(ev)
            detail = detail if len(detail) <= 300 else detail[:300] + " \u2026"     # truncate BEFORE escaping
            rep = ev.get("repetition") if is_d else None
            rows.append([D.f_num(ev.get("time") if is_d else None, 2), _e(str(rep) if rep is not None else NA),
                         _e((ev.get("category") or NA) if is_d else NA),
                         _e(ev.get("event", "event") if is_d else "event"), _e(detail)])
        out.append(kit.table(["Time (s)", "Rep", "Category", "Event", "Details"], rows,
                             [1.6, 1.0, 2.2, 3.0, 9.6], right=(0, 1)))
        hidden = max(0, len(r.fault_events) - 40) + r.events_truncated
        if hidden:
            out.append(kit.P(f"... and {hidden} more events (see the stored experiment); the indicators above "
                             f"count all of them.", kit.note))
    if model.excluded:
        out.append(kit.P("Records excluded from speedup and efficiency", kit.h2))
        out.append(kit.table(["Experiment", "Repetition", "Reason"],
                             [[_e(a), str(b), _e(c)] for a, b, c in model.excluded], [4.0, 2.0, 11.4], right=(1,)))
        out.append(kit.P("Only clean runs (completed, no failed tasks, no fault injection, valid time) enter a "
                         "comparison, so that a fault-tolerance demo cannot distort a speedup.", kit.note))
    return out


def _insights(kit, model):
    """Technical Insights and Conclusions: a short synthesis of facts already shown earlier in the report.

    Nothing here is computed from anything but ``model``'s own fields (the same ones the tables above draw from);
    this section only restates the most load-bearing of them as prose so a reader does not have to assemble the
    story from the tables themselves. It adds no new measurement and never estimates a value.
    """
    out = []
    items = []
    for g in model.groups:
        compared = [r for r in g.rows if r.role == "compared"]
        if not compared:
            continue
        best = max(compared, key=lambda r: r.data["speedup"])
        worst_eff = min(compared, key=lambda r: r.data["efficiency"])
        if best.data["speedup"] < 1.0:
            items.append(f"For <b>{_e(g.label)}</b>, every parallel configuration measured was slower than the "
                         f"sequential baseline (best: {best.data['speedup']:.2f}\u00d7). At this data size the "
                         f"work is too small for the fixed cost of starting and coordinating workers to pay off; "
                         f"a larger data size would be needed before parallelism is expected to help.")
        elif worst_eff.data["efficiency"] < 0.5:
            items.append(f"For <b>{_e(g.label)}</b>, parallel efficiency falls below 50% "
                         f"({D.f_pct(worst_eff.data['efficiency'], ratio=True)} at "
                         f"{RM.config_label(worst_eff.data['mode'], worst_eff.data['n_workers'], None, None, True, False)}), "
                         f"meaning less than half of the added workers' capacity is converted into useful speedup.")
    parallel = [r for r in model.experiments if not r.is_sequential and r.reps_recorded]
    with_mem = [r for r in parallel if r.memory_increase_mb is not None]
    if with_mem:
        worst = max(with_mem, key=lambda r: r.memory_increase_mb)
        items.append(f"Peak memory grew most for <b>{_e(worst.short_id)}</b> ({_e(_cfg(worst))}): "
                     f"+{D.f_mb(worst.memory_increase_mb)} over its starting level.")
    imbalanced = [r for r in parallel if r.workers.imbalance is not None and r.workers.imbalance > 1.2]
    if imbalanced:
        worst = max(imbalanced, key=lambda r: r.workers.imbalance)
        items.append(f"<b>{_e(worst.short_id)}</b> ({_e(_cfg(worst))}) shows the most load imbalance across workers "
                     f"(max(busy)\u00f7mean(busy) = {worst.workers.imbalance:.2f}); its busiest worker did "
                     f"noticeably more work than the average.")
    low = [r for r in parallel if r.workers.available and r.workers.observed_workers >= 1
           and max(x.utilization for x in r.workers.rows) < 0.25]
    if low:
        worst = min(low, key=lambda r: max(x.utilization for x in r.workers.rows))
        top = max(x.utilization for x in worst.workers.rows)
        items.append(f"Workers were mostly idle: in <b>{_e(worst.short_id)}</b> ({_e(_cfg(worst))}) even the busiest "
                     f"worker was executing tasks for only {_pct(top)} of the compute phase (the rest is dispatch, "
                     f"data transfer and waiting). {len(low)} of {len(parallel)} parallel experiment(s) stay below "
                     f"25% for every worker.")
    balanced = [r for r in parallel if r.workers.imbalance is not None and r.workers.imbalance <= 1.2]
    if balanced and not imbalanced:
        items.append(f"Work was evenly spread: load imbalance stays at or below 1.20 in all {len(balanced)} parallel "
                     f"experiment(s) where it could be computed.")
    missing = [r for r in parallel if not r.workers.available or not r.task_stats]
    if missing:
        items.append(f"Task and worker measurements are missing for {len(missing)} of {len(parallel)} parallel "
                     f"experiment(s) ({', '.join(_e(r.short_id) for r in missing)}); the reason is stated next to "
                     f"each table. They are N/A, not zero.")
    failed = sum(1 for r in model.experiments if r.error or r.status in ("failed", "partial", "cancelled"))
    if failed:
        items.append(f"{failed} of {len(model.experiments)} experiment(s) did not complete cleanly; see the "
                     f"failures section for details.")
    if not items:
        return []
    out.append(kit.P("These observations follow directly from the measurements already tabulated above; no value "
                     "here is estimated or inferred beyond what the stored experiments record.", kit.note))
    out += kit.bullets(items)
    return out


def _appendix(kit, h1, model):
    """Definitions and Measurement Notes: a compact glossary (term | meaning), the measurement-support matrix of the
    engines, and the environment notes. The same wording appears next to the table it explains earlier in the report;
    this section is the single reference for someone reading out of order or citing a definition on its own."""
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, Table, TableStyle
    colors = kit.colors
    glossary = [
        ("Execution time", "The engine's timed compute phase. Where an engine reports pool or cluster start-up "
                           "separately it is excluded and shown in its own column; graph multiprocessing times pool "
                           "creation and closing together with the work. With several repetitions the <b>median</b> "
                           "is shown with the min\u2013max range."),
        ("Speedup / efficiency", "S = T_seq / T_par; E = S / workers (1.0 = ideal). T_seq is the median execution "
                                 "time of the sequential run of the same engine and data size (same chunk size; "
                                 "otherwise the fastest sequential run of that engine and size). No theoretical or "
                                 "substituted baseline is ever used; every row is one stored experiment, never pooled."),
        ("Scalability", "Speedup against the number of workers (or time against data size). A curve is drawn only "
                        "with at least 3 distinct worker counts (2 data sizes); fewer is a comparison, not scaling."),
        ("CPU", "Reported on the engine's own basis: <i>system-wide</i> (includes other programs) or <i>experiment "
                "processes</i> (driver and workers only); the two are not comparable. Withheld for runs shorter than "
                "100 ms, where the OS CPU counter (about 16 ms steps) is too coarse."),
        ("Memory", "Peak resident memory of the driver plus all worker processes (an upper bound, not per worker); "
                   "<i>increase</i> = that peak minus the level held before the run."),
        ("Task time", "Seconds one task spent running, read with <i>perf_counter</i> inside the worker process that "
                      "executed it, together with that process's id (PID)."),
        ("Worker utilization", "A worker process's busy time (sum of its task times) \u00f7 the compute-phase time. "
                               "Short tasks inside a long phase give a low utilization; that is a measurement, not an error."),
        ("Load imbalance", "max(busy) \u00f7 mean(busy) over the workers that ran tasks; 1.00 = perfectly balanced. "
                           "Computed only when at least two workers with recorded busy time exist."),
        ("Non-compute overhead", "The engine's <i>estimate</i> of dispatch, transfer, idle waiting and imbalance: "
                                 "compute phase \u2212 (sum of task times \u00f7 workers). Not a measured "
                                 "communication time."),
        ("N/A and \u2014", "<b>N/A</b>: not recorded, or not derivable from what was stored; never replaced by an "
                           "estimate. <b>\u2014</b>: does not apply (a sequential run has no pool, one worker, no "
                           "imbalance)."),
    ]
    rows = [[Paragraph(f"<b>{_e(k)}</b>", kit.cell), Paragraph(v, kit.cell)] for k, v in glossary]
    gloss = Table(rows, colWidths=[3.3 * cm, kit.width - 3.3 * cm], hAlign="LEFT")
    gloss.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 4),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                               ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(kit.RULE)),
                               ("LINEABOVE", (0, 0), (-1, 0), 0.4, colors.HexColor(kit.RULE))]))

    states = {"yes": ("#dcfce7", "#166534", "Recorded"), "est.": ("#dcfce7", "#166534", "Estimate"),
              "in time": ("#e0e7ff", "#3730a3", "In exec. time"), "no": ("#fef3c7", "#92400e", "Not recorded"),
              "-": ("#eef1f5", "#6b7280", "\u2014")}
    head = [Paragraph("Engine \u00b7 mode", kit.head)] + [Paragraph(c, kit.head_c) for c in D.SUPPORT_COLUMNS]
    data, style = [head], [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(kit.NAVY)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                           ("LINEBELOW", (0, 0), (-1, -1), 1.5, colors.white),
                           ("LINEBEFORE", (1, 0), (-1, -1), 1.5, colors.white)]
    for i, (name, cells) in enumerate(D.SUPPORT_MATRIX, 1):
        line = [Paragraph(_e(name), kit.cell)]
        for j, value in enumerate(cells, 1):
            key = value.split(" (")[0]
            bg, fg, text = states.get(key, states["no"])
            extra = f" ({_e(value.split(' (', 1)[1])}" if " (" in value else ""
            line.append(Paragraph(f"<font color='{fg}'><b>{text}</b>{extra}</font>", kit.cell_c))
            style.append(("BACKGROUND", (j, i), (j, i), colors.HexColor(bg)))
        data.append(line)
    first = 5.4 * cm
    support = Table(data, colWidths=[first] + [(kit.width - first) / len(D.SUPPORT_COLUMNS)] * len(D.SUPPORT_COLUMNS),
                    hAlign="LEFT", repeatRows=1)
    support.setStyle(TableStyle(style))
    return [
        kit.P("Glossary", kit.h2), gloss,
        kit.P("Measurement support by engine", kit.h2), support,
        kit.P("What each engine records in this version of the software (checked by running every engine in every "
              "mode). A value an engine does not record stays N/A in the report; it is never filled in. Sequential "
              "graph and K-Means runs are a single process, so they have no per-worker data. The Fault Tolerance demo "
              "does not record CPU, memory or an overhead estimate.", kit.note),
        kit.P("Environment", kit.h2),
        kit.P(f"This PDF was created on a machine with {_e(_host_text())}. The CPU count and RAM describe the machine "
              f"that created the PDF; the experiments may have run on another one. Speedup above 1\u00d7 needs more than "
              f"one physical core, so results from a machine with few cores should not be read as the behaviour of a "
              f"many-core machine.", kit.body),
    ]
