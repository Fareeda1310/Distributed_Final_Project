"""CSV and PDF export of experiments (Screen 6)."""

import csv
import os
import tempfile
from datetime import datetime

from . import fault_summary

MAX_PDF_EVENTS = 40             # raw events listed per experiment; the indicators table has the totals


def _short_id(exp_id):
    """exp_20261206_101530_<32 hex>  ->  20261206_101530_<first 8 hex> (readable in a table)."""
    parts = str(exp_id).split("_")
    if len(parts) >= 3 and len(parts[-1]) > 8:
        parts[-1] = parts[-1][:8]
    return "_".join(parts[1:] if parts[0] == "exp" else parts)


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fault_summary_of(exp):
    """The experiment's fault_summary (computed from its events when the key is missing); None = N/A."""
    if "fault_summary" in exp:
        return exp["fault_summary"]
    return fault_summary.summarize_events(exp.get("fault_events"))


def export_history_csv(experiments, path):
    """One row per experiment: configuration + averaged results."""
    columns = ["id", "name", "created_at", "engine", "algorithm", "mode", "n_workers", "data_size",
               "chunk_size", "scheduling", "repetitions", "seed", "status", "execution_time",
               "peak_memory_mb", "avg_cpu_percent", "completed_tasks", "failed_tasks",
               "communication_overhead", "load_imbalance", "error",
               # fault-tolerance indicators (appended last so tools reading columns by position keep working)
               "retried_tasks", "lost_tasks", "worker_failures", "fault_injected", "fault_events",
               # Phase 3: totals over ALL repetitions from the experiment's fault_summary (blank = not available)
               "retries", "recoveries", "failures"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for e in experiments:
            c, recs = e["config"], e["records"]
            row = {k: c.get(k) for k in ("engine", "algorithm", "mode", "n_workers", "data_size",
                                         "chunk_size", "scheduling", "repetitions", "seed")}
            row.update(id=e["id"], name=e["name"], created_at=e["created_at"],
                       status=e["status"], error=e["error"])
            for key in ("execution_time", "peak_memory_mb", "avg_cpu_percent", "completed_tasks",
                        "failed_tasks", "communication_overhead", "load_imbalance"):
                row[key] = _mean([r.get(key) for r in recs])
            for key in ("retried_tasks", "lost_tasks", "worker_failures"):      # stored top-level or under "extra"
                row[key] = _mean([r.get(key, (r.get("extra") or {}).get(key)) for r in recs])
            row["fault_injected"] = any(bool(r.get("fault_injected")) for r in recs)
            row["fault_events"] = len(e.get("fault_events") or [])
            summary = _fault_summary_of(e)
            for key in ("retries", "recoveries", "failures"):
                row[key] = summary[key] if summary else None
            writer.writerow(row)
    return path


def export_pdf_report(experiments, path, title):
    """PDF: experiments table, speedup/efficiency table, charts, fault events, errors."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from distributed_infrastructure import get_system_info
    from performance import charts

    from .comparison import build_comparison, comparable_records

    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("small", fontSize=7, leading=9)

    def table(rows, widths=None):
        t = Table(rows, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                               ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 7),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.grey)]))
        return t

    def fmt(v, digits=3):
        return "-" if v is None or v != v else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))

    info = get_system_info()
    story = [Paragraph(title, styles["Title"]),
             Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M} | CPU cores: {info['cpu_cores']} | "
                       f"RAM: {info['total_memory'] / 1024 ** 3:.1f} GB | experiments: {len(experiments)}",
                       styles["Normal"]), Spacer(1, 0.5 * cm)]

    # 1. experiments
    story.append(Paragraph("1. Experiments", styles["Heading2"]))
    rows = [["ID", "Engine", "Mode", "Workers", "Size", "Chunk", "Reps", "Time (s)", "Status"]]
    for e in experiments:
        c = e["config"]
        engine = str(c.get("engine")) + (f"/{c['algorithm']}" if c.get("algorithm") else "")
        size = c.get("data_size")
        rows.append([_short_id(e["id"]), engine, c.get("mode"), c.get("n_workers"),
                     f"{size:,}" if isinstance(size, int) else str(size),
                     fmt(c.get("chunk_size")), c.get("repetitions"),
                     fmt(_mean([r.get("execution_time") for r in e["records"] if isinstance(r, dict)])),
                     e["status"]])
    story.append(table(rows))

    # 2. comparison + charts
    records = comparable_records(experiments)          # completed, not fault-injected, valid
    df = build_comparison(experiments) if records else None
    if records and not df.empty:
        story += [Spacer(1, 0.5 * cm), Paragraph("2. Speedup and efficiency", styles["Heading2"])]
        rows = [["Engine", "Mode", "Workers", "Size", "Time (s)", "Speedup", "Efficiency", "Peak MB"]]
        for _, r in df.iterrows():
            rows.append([r["engine"], r["mode"], int(r["n_workers"]), f"{int(r['data_size']):,}",
                         fmt(r["execution_time"]), fmt(r["speedup"], 2), fmt(r["efficiency"], 2),
                         fmt(r["peak_memory_mb"], 1)])
        story.append(table(rows))
        story.append(Paragraph("Only completed, non-fault-injected experiments are compared. Speedup and "
                               "efficiency need a sequential run of the same engine, size, seed and "
                               "parameters.", small))

        with tempfile.TemporaryDirectory() as tmp:
            paths = charts.generate_all_charts(df, records, tmp)
            if paths:
                story += [Spacer(1, 0.5 * cm), Paragraph("3. Charts", styles["Heading2"])]
            for p in list(paths.values())[:12]:
                story.append(Image(p, width=12 * cm, height=7.5 * cm))
            doc = SimpleDocTemplate(path, pagesize=A4, title=title)
            story += _fault_and_error_sections(experiments, styles, small, table, fmt)
            doc.build(story)
        return path

    story += _fault_and_error_sections(experiments, styles, small, table, fmt)
    SimpleDocTemplate(path, pagesize=A4, title=title).build(story)
    return path


def _fault_and_error_sections(experiments, styles, small, table, fmt):
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, Spacer

    story = []
    with_faults = [e for e in experiments if e["fault_events"]]
    if with_faults:
        story += [Spacer(1, 0.5 * cm), Paragraph("4. Fault tolerance indicators", styles["Heading2"])]
        rows = [["Experiment", "Retries", "Recoveries", "Failures", "Workers lost", "Recovered tasks"]]
        for e in with_faults:
            s = _fault_summary_of(e)

            def val(key, s=s):
                return "N/A" if not s or s.get(key) is None else str(s[key])
            rows.append([Paragraph(str(e["name"]), small), val("retries"), val("recoveries"),
                         val("failures"), val("workers_lost"), val("recovered_tasks")])
        story.append(table(rows, [5.8 * cm, 2 * cm, 2.2 * cm, 2 * cm, 2.4 * cm, 2.6 * cm]))
        story.append(Paragraph("Totals over all repetitions, counted from the event categories.", small))

        story += [Spacer(1, 0.3 * cm), Paragraph("Fault tolerance events", styles["Heading3"])]
        for e in with_faults:
            story.append(Paragraph(f"{e['name']} ({e['status']})", styles["Heading4"]))
            rows = [["Time (s)", "Rep", "Category", "Event", "Details"]]
            for ev in e["fault_events"][:MAX_PDF_EVENTS]:
                details = ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}"
                                    for k, v in ev.items()
                                    if k not in ("event", "time", "wall_clock", "category", "schema", "repetition"))
                rows.append([fmt(ev.get("time"), 2), ev.get("repetition", "N/A"),
                             ev.get("category") or "N/A", ev["event"], Paragraph(details[:200], small)])
            story.append(table(rows, [1.8 * cm, 1.1 * cm, 2.3 * cm, 3.6 * cm, 8.2 * cm]))
            hidden = max(0, len(e["fault_events"]) - MAX_PDF_EVENTS) + (e.get("events_truncated") or 0)
            if hidden > 0:
                story.append(Paragraph(f"... {hidden} more event(s) not shown (see the indicators above).", small))

    errors = [e for e in experiments if e["error"]]
    if errors:
        story += [Spacer(1, 0.5 * cm), Paragraph("5. Failed experiments", styles["Heading2"])]
        for e in errors:
            story.append(Paragraph(f"<b>{e['name']}</b>: {e['error']}", small))
    return story
