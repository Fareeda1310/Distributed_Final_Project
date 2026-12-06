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
             "na": ("#eef1f5", "#6b7280", "\u2014")}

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


def _na(text=NA):
    return f'<font color="#6b7280">{_e(text)}</font>'


def _cfg(row):
    """'Multiprocessing x4' style label of an experiment row."""
    return RM.config_label(row.mode, row.n_workers, row.scheduling if row.mode != "sequential" else None,
                           None, show_sched=row.mode != "sequential" and row.scheduling not in (None, "-"),
                           show_chunk=False)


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
        story += [_kpi_tiles(kit, model), Spacer(1, 8)]
    story.append(_facts_table(kit, model))
    n = [0]

    def h1(text):
        n[0] += 1
        return _Heading(kit.section(n[0], text))

    if model.is_empty:
        story += h1("Summary")
        story.append(kit.P("No experiments were selected, so there is nothing to report. Run an experiment from "
                           "<b>Configure &amp; Run</b> and export again."))
        story += _appendix(kit, h1, model)
        return story

    story += _lead(h1("Summary"), _summary(kit, model))
    story += _lead(h1("Experiments"), _overview(kit, model) + _coverage(kit, model))
    if model.groups:
        story += _lead(h1("Speedup, efficiency and scalability"), _groups(kit, model) + _scalability(kit, model))
    story += _lead(h1("Resource usage"), _resources(kit, model))
    story += _lead(h1("Task execution and worker distribution"), _tasks_and_workers(kit, model))
    problems = _problems(kit, model)
    if problems:
        story += _lead(h1("Failures, fault events and excluded records"), problems)
    story += _appendix(kit, h1, model)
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
             kit.P("Execution time, speedup, efficiency, resource usage and worker distribution of the stored "
                   "experiments. Every value is read from a stored experiment or derived from stored values; "
                   "unavailable values are marked and explained.", kit.subtitle),
             kit.P(f"Generated {model.generated_at:%Y-%m-%d %H:%M} &nbsp;\u00b7&nbsp; "
                   f"{len(model.experiments)} experiment(s)", kit.banner_meta)]
    table = Table([[inner]], colWidths=[kit.width])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(kit.NAVY)),
                               ("LINEBELOW", (0, 0), (-1, -1), 4, colors.HexColor(kit.ACCENT)),
                               ("LEFTPADDING", (0, 0), (-1, -1), 16), ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                               ("TOPPADDING", (0, 0), (-1, -1), 16), ("BOTTOMPADDING", (0, 0), (-1, -1), 14)]))
    return table


def _kpi_tiles(kit, model):
    """Four headline tiles (see ``report_data.headline_kpis``): facts of the stored data, or an explicit N/A."""
    from reportlab.platypus import Table, TableStyle
    colors = kit.colors
    tiles = D.headline_kpis(model)
    gap = 0.28 * 28.3465
    tile_w = (kit.width - gap * (len(tiles) - 1)) / len(tiles)
    row, widths = [], []
    for i, t in enumerate(tiles):
        value_style = kit.tile_value if t.available else kit.tile_value.clone(
            "tile_na", textColor=colors.HexColor("#9aa4b2"))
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
        style += [("BACKGROUND", (i, 0), (i, 0), colors.HexColor(kit.TILE)),
                  ("LINEBEFORE", (i, 0), (i, 0), 3, colors.HexColor(kit.ACCENT if tiles[i // 2].available
                                                                       else "#cbd5e1"))]
    table.setStyle(TableStyle(style))
    return table


def _facts_table(kit, model):
    from reportlab.platypus import Table, TableStyle
    import psutil
    colors = kit.colors
    first, last = model.date_range
    period = "N/A" if not first else (first if first == last else f"{first} to {last}")
    host = (f"{os.cpu_count() or '?'} CPU cores, {psutil.virtual_memory().total / 1024 ** 3:.1f} GB RAM "
            f"({platform.system()}). Machine that created this PDF; the experiments may have run elsewhere.")
    rows = [["Engines", ", ".join(model.engines_used) or "N/A", "Modes", ", ".join(model.modes_used) or "N/A"],
            ["Created", period, "Exported on", host]]
    data = [[kit.P(f"<b>{_e(a)}</b>", kit.small), kit.P(_e(b), kit.small), kit.P(f"<b>{_e(c)}</b>", kit.small),
             kit.P(_e(d), kit.small)] for a, b, c, d in rows]
    table = Table(data, colWidths=[kit.width * f for f in (0.11, 0.33, 0.13, 0.43)], hAlign="LEFT")
    table.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(kit.RULE)),
                               ("LINEABOVE", (0, 0), (-1, 0), 0.4, colors.HexColor(kit.RULE)),
                               ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                               ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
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
            cfg = RM.config_label(d["mode"], d["n_workers"], d["scheduling"], d["chunk_size"], False, False)
            sentence = (f"<b>{_e(g.label)}</b>: best configuration {_e(cfg)} ran in {D.f_seconds(d['execution_time'])} "
                        f"against a sequential baseline of {D.f_seconds(best.baseline_time)}: "
                        f"speedup {d['speedup']:.2f}\u00d7, efficiency {D.f_pct(d['efficiency'], ratio=True)}.")
            if d["speedup"] < 1.0:
                sentence += " The parallel run was <b>slower</b> than sequential."
            items.append(sentence)
        elif any(r.role == "no_baseline" for r in g.rows):
            items.append(f"<b>{_e(g.label)}</b>: speedup and efficiency are <b>N/A</b> "
                         f"(no sequential run of this engine and size in the report).")
        elif baseline is not None:
            items.append(f"<b>{_e(g.label)}</b>: sequential run only ({D.f_seconds(baseline.data['execution_time'])}); "
                         f"no parallel run to compare.")

    with_workers = [r for r in model.experiments if r.workers.available]
    with_imbalance = [r for r in model.experiments if r.workers.imbalance is not None]
    items.append(f"Per-worker utilization was recorded for <b>{len(with_workers)}</b> of {len(model.experiments)} "
                 f"experiment(s); load imbalance could be determined for <b>{len(with_imbalance)}</b>.")
    if model.excluded:
        items.append(f"{len(model.excluded)} repetition record(s) were excluded from speedup/efficiency because they "
                     f"are not clean runs (details in the last sections).")
    return kit.bullets(items) + [kit.P(_e(note), kit.note) for note in model.notes]


def _overview(kit, model):
    rows = []
    for r in model.experiments:
        chunk = D.f_int(r.chunk_resolved) if r.chunk_resolved else (D.f_int(r.chunk_configured, "auto")
                                                                    if r.reps_recorded == 0 else NA)
        exec_cell = D.f_seconds(r.exec_median) if r.exec_median is not None else _na()
        if r.reps_recorded > 1 and r.exec_min is not None:
            exec_cell += f"<br/><font color='#6b7280'>{D.f_seconds(r.exec_min)} \u2013 {D.f_seconds(r.exec_max)}</font>"
        size = f"{D.f_int(r.data_size)}<br/><font color='#6b7280'>chunk {chunk}</font>"
        rows.append([_e(r.short_id), _e(r.engine_label), _e(RM.config_label(r.mode, r.n_workers, None, None, False,
                                                                            False)),
                     size, f"{r.reps_recorded}/{r.reps_configured}", exec_cell, kit.status(r.status)])
    table = kit.table(["Experiment", "Engine", "Mode", "Size / chunk", "Reps", "Exec. time (median)", "Status"], rows,
                      [3.6, 2.9, 2.8, 2.2, 1.1, 2.7, 2.1], right=(3, 4, 5))
    legend = kit.P("Execution time = compute phase only (start-up of the worker pool / cluster is reported "
                   "separately). With several repetitions the median is shown with the min\u2013max range. "
                   "Reps = recorded / configured repetitions. Chunk = chunk size actually used by the engine.",
                   kit.note)
    return [table, legend]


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
    note = kit.P("<b>Yes</b> = recorded by the engine; <b>N/A</b> = not recorded, so it is left blank everywhere in "
                 "this report; <b>\u2014</b> = does not apply (e.g. a sequential run has no pool start-up and no "
                 "inter-process overhead).", kit.note)
    return [kit.P("Measurement coverage", kit.h2), table, note]


def _groups(kit, model):
    out = []
    for g in model.groups:
        out.append(kit.P(_e(g.label), kit.h2))
        show_sched, show_chunk = RM.group_axis_options(g.view_group)
        rows = []
        for r in g.rows:
            d = r.data
            cfg = RM.config_label(d["mode"], d["n_workers"], d["scheduling"], d["chunk_size"], show_sched, show_chunk)
            time_cell = D.f_seconds(d["execution_time"])
            if (d.get("repetitions") or 1) > 1:
                time_cell += f"<br/><font color='#6b7280'>{int(d['repetitions'])} reps</font>"
            if r.role == "baseline":
                base, sp, ef = "\u2014", f"<i>baseline</i>", "\u2014"
            elif r.role == "compared":
                base = f"{D.f_seconds(r.baseline_time)}<br/><font color='#6b7280'>{_e(r.baseline_match)}</font>"
                sp, ef = f"<b>{d['speedup']:.2f}\u00d7</b>", D.f_pct(d["efficiency"], ratio=True)
            else:
                base, sp, ef = _na("no baseline"), _na(), _na()
            rows.append([_e(cfg), str(int(d["n_workers"])), time_cell, base, sp, ef])
        out.append(kit.table(["Configuration", "Workers", "Exec. time (median)", "Sequential baseline",
                              "Speedup", "Efficiency"], rows, [4.6, 1.5, 2.7, 4.2, 2.0, 2.0], right=(1, 2, 4, 5)))
        reasons = sorted({r.reason for r in g.rows if r.role == "no_baseline"})
        for reason in reasons:
            out.append(kit.P(f"N/A: {_e(reason)}.", kit.note))
        out += _group_charts(kit, g, show_sched, show_chunk)
    out.append(kit.P("Speedup S = T_seq / T_par; efficiency E = S / workers (1.0 = ideal). "
                     "T_seq is the median execution time of the sequential run of the same engine and data "
                     "size (same chunk size; otherwise the fastest sequential run of that engine and size).",
                     kit.note))
    return out


def _group_charts(kit, g, show_sched, show_chunk):
    """One dashboard per workload, only when there is something to compare (two or more configurations)."""
    rows = g.rows
    if len(rows) < 2:
        return []
    labels = [RM.short_config_label(r.data["mode"], r.data["n_workers"], r.data["scheduling"], r.data["chunk_size"],
                                    show_sched, show_chunk).replace(" \u00d7", "\n\u00d7") for r in rows]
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
    df = model.comparison_df
    if df is None or not len(df):
        return []
    out, cells = [], []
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
    from reportlab.lib.units import cm
    from reportlab.platypus import CondPageBreak
    for i in range(0, len(cells), 2):
        if i == 0:
            out += [CondPageBreak(9.5 * cm), kit.P("Scalability with data size", kit.h2)]
        out.append(kit.image_row(cells[i:i + 2]))
    return out


def _resources(kit, model):
    rows, used = [], []
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        used.append(r)
        basis = {D.CPU_BASIS_SYSTEM: "system-wide", D.CPU_BASIS_TREE: "experiment processes",
                 D.CPU_BASIS_UNKNOWN: "unspecified"}[r.cpu_basis]
        rows.append([_e(r.short_id), _e(_cfg(r)), D.f_pct(r.cpu_avg, digits=1), D.f_pct(r.cpu_peak, digits=1),
                     _e(basis) if r.cpu_avg is not None else _na(), D.f_mb(r.peak_memory_mb)])
    if not rows:
        return [kit.P("No repetition with resource measurements was recorded.")]
    notes = ("The CPU basis depends on the engine and is shown per row: <i>system-wide</i> includes other programs, "
             "<i>experiment processes</i> counts only the driver and its workers. Neither is per worker, and the two "
             "must not be compared with each other. Memory is the peak of the driver plus all workers (upper bound; "
             "not per worker). N/A = not recorded by the engine.")
    out = [kit.table(["Experiment", "Configuration", "Avg CPU", "Peak CPU", "CPU basis", "Peak memory"], rows,
                     [3.7, 3.6, 1.7, 1.7, 3.4, 2.4], right=(2, 3, 5)), kit.P(notes, kit.note)]

    shown = used[:MAX_BREAKDOWN_ROWS]
    has_data = [r for r in shown if r.cpu_avg is not None or r.peak_memory_mb is not None]
    if len(has_data) >= 2:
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


def _tasks_and_workers(kit, model):
    out = []
    rows = []
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        tasks = (f"{D.f_int(r.completed_tasks)} / {D.f_int(r.failed_tasks)}"
                 if r.completed_tasks is not None else _na())
        startup = (_na(NOT_APPLICABLE) if r.is_sequential else
                   D.f_seconds(r.startup_median) if r.startup_median is not None else _na())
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
        out.append(kit.table(["Experiment", "Configuration", "Tasks done / failed", "Start-up",
                              "Task time mean (min\u2013max)", "Est. non-compute overhead"], rows,
                             [3.5, 3.2, 2.2, 1.9, 3.1, 3.2], right=(2, 3, 4, 5)))
        out.append(kit.P("\u2014 = not applicable (sequential run); N/A = not recorded by the engine. Overhead is the "
                         "engine's <i>estimate</i> of non-compute time (dispatch, transfer, idle waiting, imbalance), "
                         "<b>not</b> a measured communication time.", kit.note))

    breakdown = D.time_breakdown_rows(model)[:MAX_BREAKDOWN_ROWS]
    if breakdown:
        png = C.time_breakdown_chart([_row_label(r) for r, *_ in breakdown],
                                     [b[1] for b in breakdown], [b[2] for b in breakdown], [b[3] for b in breakdown])
        height = max(1.5, 0.55 * len(breakdown) + 1.0)
        out.append(kit.figure(png, C.FULL_W, height,
                              "Split of the compute phase into task work and the engine's estimated non-compute "
                              "overhead (dispatch, transfer, idle waiting, imbalance). Task work = execution time "
                              "minus that estimate. Pool start-up is a separate phase and is shown only where the "
                              "engine recorded it."))

    wrows, notes = [], []
    for r in model.experiments:
        if r.reps_recorded == 0:
            continue
        w = r.workers
        if w.available:
            utils = [x.utilization for x in w.rows]
            observed = f"{w.observed_workers} / {D.f_int(r.n_workers)}"
            util = (f"{D.f_pct(min(utils), ratio=True)} \u2013 {D.f_pct(max(utils), ratio=True)}" if len(utils) > 1
                    else D.f_pct(utils[0], ratio=True))
        else:
            observed, util = _na(), _na()
        if w.imbalance is not None:
            imb = f"{w.imbalance:.2f}" + ("" if w.imbalance_status == "derived" else " <font color='#6b7280'>(reported)</font>")
        elif w.imbalance_status == "not_applicable":
            imb = _na(NOT_APPLICABLE)
        else:
            imb = _na()
        wrows.append([_e(r.short_id), _e(_cfg(r)), observed, util, imb,
                      _e(f"rep {w.rep_index} of {w.rep_total}") if w.available else _na()])
        if w.imbalance is None and w.imbalance_status != "not_applicable" and w.imbalance_reason:
            notes.append(f"{_e(r.short_id)}: load imbalance N/A \u2013 {_e(w.imbalance_reason)}.")
        if not w.available and w.reason:
            notes.append(f"{_e(r.short_id)}: worker utilization N/A \u2013 {_e(w.reason)}.")
        notes += [f"{_e(r.short_id)}: {_e(n)}." for n in w.notes]
    if wrows:
        out.append(kit.P("Worker distribution", kit.h2))
        out.append(kit.table(["Experiment", "Configuration", "Workers seen / configured", "Utilization (min\u2013max)",
                              "Load imbalance", "Repetition shown"], wrows, [3.5, 3.2, 2.5, 2.6, 2.0, 2.2],
                             right=(2, 3, 4)))
        out.append(kit.P("Load imbalance = max(busy) \u00f7 mean(busy); 1.00 = balanced. \u2014 = not applicable (single "
                         "worker); N/A = cannot be determined from the stored data. Workers are different processes in "
                         "every repetition, so nothing is averaged across repetitions: the repetition with the median "
                         "execution time is shown.", kit.note))
        for text in notes:
            out.append(kit.P(text, kit.note))

    # A utilization chart compares workers, so it needs at least two observed ones; a single worker's value is
    # already in the table above (a one-bar chart adds nothing and was mistaken for a data error).
    charted = [r for r in model.experiments if r.workers.available and r.workers.observed_workers >= 2]
    charted.sort(key=lambda r: (-r.workers.observed_workers, -(r.exec_median or 0)))
    shown = charted[:MAX_UTILIZATION_CHARTS]
    with_tasks = [r for r in model.experiments if len(r.task_times) >= 3]
    with_tasks.sort(key=lambda r: -len(r.task_times))
    profiles = with_tasks[:MAX_TASK_PROFILES]

    if shown:
        # the chart carries the worker ids only as an image: repeat them (and the exact values) as compact text
        detail = []
        for r in shown:
            parts = [f"{_e(x.label)} \u00b7 {D.f_pct(x.utilization, ratio=True, digits=1)}"
                     + (f" ({D.f_seconds(x.busy)} busy)" if x.busy is not None else "") for x in r.workers.rows]
            detail.append([_e(r.short_id), _e(_cfg(r)), "<br/>".join(parts)])
        out.append(kit.P("Per-worker values", kit.h2))
        out.append(kit.table(["Experiment", "Configuration", "Worker process \u00b7 utilization (busy time)"], detail,
                             [4.0, 3.6, 9.8]))
        out.append(kit.P("Worker = the process id the engine stored (PID). Utilization = busy time \u00f7 compute-phase "
                         "time of that worker, for the repetition named in the table above. Only workers that ran "
                         "tasks appear; configured workers that ran nothing were not recorded and are not invented.",
                         kit.note))
        panels = [(f"{r.short_id.rsplit('_', 1)[-1]} \u00b7 {_cfg(r)} \u00b7 rep {r.workers.rep_index}/{r.workers.rep_total}",
                   [x.label for x in r.workers.rows], [x.utilization for x in r.workers.rows]) for r in shown]
        png, height = C.utilization_grid(panels)
        ids = ", ".join(_e(r.short_id) for r in shown)
        out.append(kit.figure(png, C.FULL_W, height,
                              f"Utilization of each worker process that ran tasks, one panel per experiment "
                              f"(panel titles: experiment id suffix, configuration, repetition shown; full ids: {ids}). "
                              f"All panels share a 0\u2013100% axis."))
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
    if len(charted) > len(shown):
        out.append(kit.P(f"Charts and per-worker values are shown for {len(shown)} of {len(charted)} experiments with "
                         f"two or more observed workers (those with the most workers); all of them are in the "
                         f"distribution table above.", kit.note))
    single = sum(1 for r in model.experiments if r.workers.available and r.workers.observed_workers < 2)
    if single:
        out.append(kit.P(f"{single} experiment(s) with a single observed worker have no utilization chart: "
                         f"there is nothing to compare, and the value is in the distribution table above.", kit.note))
    if len(with_tasks) > len(boxed):
        out.append(kit.P(f"Task-time charts are shown for {len(boxed)} of {len(with_tasks)} experiments "
                         f"(those with the most recorded tasks); the detailed profile is the one with the most tasks.",
                         kit.note))
    if not profiles and not shown and not breakdown:
        out.append(kit.P("No chart is drawn for this section: the stored data has no per-task durations, no "
                         "per-worker utilization from two or more workers and no overhead estimate to plot.",
                         kit.note))
    if not rows and not wrows:
        out.append(kit.P("No task or worker measurements were recorded."))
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
    events = [r for r in model.experiments if r.fault_events]
    for r in events:
        out.append(kit.P(f"Fault events \u2013 {_e(r.short_id)}", kit.h2))
        rows = []
        for ev in r.fault_events[:40]:
            is_d = isinstance(ev, dict)
            detail = RM.describe_fault_event(ev)
            detail = detail if len(detail) <= 300 else detail[:300] + " \u2026"     # truncate BEFORE escaping
            rows.append([D.f_num(ev.get("time") if is_d else None, 2), _e(ev.get("event", "event") if is_d else "event"),
                         _e(detail)])
        out.append(kit.table(["Time (s)", "Event", "Details"], rows, [1.8, 3.2, 12.4], right=(0,)))
        if len(r.fault_events) > 40:
            out.append(kit.P(f"... and {len(r.fault_events) - 40} more events (see the stored experiment).", kit.note))
    if model.excluded:
        out.append(kit.P("Records excluded from speedup and efficiency", kit.h2))
        out.append(kit.table(["Experiment", "Repetition", "Reason"],
                             [[_e(a), str(b), _e(c)] for a, b, c in model.excluded], [4.0, 2.0, 11.4], right=(1,)))
        out.append(kit.P("Only clean runs (completed, no failed tasks, no fault injection, valid time) enter a "
                         "comparison, so that a fault-tolerance demo cannot distort a speedup.", kit.note))
    return out


def _appendix(kit, h1, model):
    items = [
        "<b>Execution time</b>: compute phase only, after the workers are ready. <b>Start-up time</b>: one-off cost "
        "of creating the pool or cluster (0 for sequential; not reported by every engine). With repetitions the "
        "<b>median</b> is used.",
        "<b>Speedup</b> S = T_seq / T_par and <b>efficiency</b> E = S / p, computed by "
        "<i>performance.analysis.build_comparison</i> and shown only when a sequential run of the same engine and "
        "data size exists in the report. No theoretical or substituted baseline is ever used; otherwise N/A.",
        "<b>CPU</b>: Monte Carlo reports system-wide CPU load; Graph and K-Means report the CPU share of the "
        "experiment's own processes. <b>Memory</b>: peak resident memory of the driver plus all worker "
        "processes (upper bound). Neither is per worker.",
        "<b>Worker utilization</b>: busy time \u00f7 compute-phase time per worker process, as stored. <b>Load "
        "imbalance</b>: max(busy) \u00f7 mean(busy) over the workers that ran tasks (project definition, "
        "<i>performance.metrics.load_imbalance</i>); only reported with at least two measured workers.",
        "<b>Estimated non-compute overhead</b>: compute phase \u2212 (sum of task times \u00f7 workers). An estimate "
        "that includes dispatch, transfer, idle waiting and imbalance; not a direct communication measurement.",
        "<b>N/A</b> means the value was not recorded or cannot be derived from stored data; <b>\u2014</b> means "
        "the metric does not apply. No value in this report is estimated to fill a gap.",
    ]
    compact = kit.small.clone("defs", spaceAfter=3, leftIndent=10, bulletIndent=1, leading=10.6)
    from reportlab.platypus import Paragraph
    block = [Paragraph(t, compact, bulletText="\u2022") for t in items]
    return _lead(h1("Definitions and data notes"), block)         # may split: the heading stays with 2 bullets