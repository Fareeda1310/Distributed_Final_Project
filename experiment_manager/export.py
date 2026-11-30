"""CSV and PDF export of experiments (Screen 6)."""

import csv
import os
import tempfile
from datetime import datetime


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def export_history_csv(experiments, path):
    """One row per experiment: configuration + averaged results."""
    columns = ["id", "name", "created_at", "engine", "algorithm", "mode", "n_workers", "data_size",
               "chunk_size", "scheduling", "repetitions", "seed", "status", "execution_time",
               "peak_memory_mb", "avg_cpu_percent", "completed_tasks", "failed_tasks",
               "communication_overhead", "load_imbalance", "error"]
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
    from performance import analysis, charts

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
        engine = c["engine"] + (f"/{c['algorithm']}" if c.get("algorithm") else "")
        rows.append([e["id"][4:], engine, c["mode"], c["n_workers"], f"{c['data_size']:,}",
                     fmt(c["chunk_size"]), c["repetitions"],
                     fmt(_mean([r["execution_time"] for r in e["records"]])), e["status"]])
    story.append(table(rows))

    # 2. comparison + charts
    records = [r for e in experiments for r in e["records"]]
    if records:
        df = analysis.build_comparison(records)
        story += [Spacer(1, 0.5 * cm), Paragraph("2. Speedup and efficiency", styles["Heading2"])]
        rows = [["Engine", "Mode", "Workers", "Size", "Time (s)", "Speedup", "Efficiency", "Peak MB"]]
        for _, r in df.iterrows():
            rows.append([r["engine"], r["mode"], int(r["n_workers"]), f"{int(r['data_size']):,}",
                         fmt(r["execution_time"]), fmt(r["speedup"], 2), fmt(r["efficiency"], 2),
                         fmt(r["peak_memory_mb"], 1)])
        story.append(table(rows))
        story.append(Paragraph("Speedup and efficiency need a sequential run of the same engine and size.", small))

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
        story += [Spacer(1, 0.5 * cm), Paragraph("4. Fault tolerance events", styles["Heading2"])]
        for e in with_faults:
            story.append(Paragraph(f"{e['name']} ({e['status']})", styles["Heading4"]))
            rows = [["Time (s)", "Event", "Details"]]
            for ev in e["fault_events"]:
                details = ", ".join(f"{k}={fmt(v) if isinstance(v, float) else v}"
                                    for k, v in ev.items() if k not in ("event", "time", "wall_clock"))
                rows.append([fmt(ev.get("time"), 2), ev["event"], Paragraph(details[:200], small)])
            story.append(table(rows, [2 * cm, 4 * cm, 11 * cm]))

    errors = [e for e in experiments if e["error"]]
    if errors:
        story += [Spacer(1, 0.5 * cm), Paragraph("5. Failed experiments", styles["Heading2"])]
        for e in errors:
            story.append(Paragraph(f"<b>{e['name']}</b>: {e['error']}", small))
    return story
