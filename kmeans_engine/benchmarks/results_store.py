"""Automatic saving and reporting of K-Means benchmark results (Problem 1).

Source of truth : kmeans_engine/benchmarks/results/kmeans_results.csv   (append-only, never rewritten)
Derived output  : kmeans_engine/benchmarks/results/kmeans_report.md     (regenerated from the CSV after every save)

Only the standard library is used, so this module imports without numpy / pandas / dask.

Run from the project root:

    python -m kmeans_engine.benchmarks.results_store

That registers the already-measured 10K / 100K results (idempotent) and regenerates the report. No experiment is run.

Column definitions (the project's existing timing definitions are unchanged):
    Execution Time - fit-loop time (data transfer + computation), excludes worker start-up.
    Startup Time   - worker / cluster start-up (0 for Sequential).
    Total Time     - Startup Time + Execution Time.
    Speedup        - Sequential Total Time / this mode's Total Time (Sequential = 1.0). This is the definition under
                     which the supplied 10K / 100K figures were produced, and it equals the benchmark's `speedup_total`.
"""

import argparse
import csv
import io
import math
import os
import tempfile
from datetime import datetime

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CSV_FILENAME = "kmeans_results.csv"
REPORT_FILENAME = "kmeans_report.md"

LEGACY_COLUMNS = [
    "Dataset Size", "Mode", "Iterations", "Converged", "Execution Time", "Startup Time",
    "Total Time", "Inertia", "Speedup", "Experiment Date and Time",
]
DETAIL_COLUMNS = [
    "Experiment", "Run ID", "Number of Clusters", "Number of Workers", "Number of Chunks", "Chunk Size",
    "Max Iterations", "Tolerance", "Data Transfer Time", "Computation Time", "Timing Repeats",
    "Empty Cluster Events", "Validation Passed",
]
CSV_COLUMNS = LEGACY_COLUMNS + DETAIL_COLUMNS
TIME_DETAIL_COLUMNS = ("Data Transfer Time", "Computation Time")
INTEGER_DETAIL_COLUMNS = (
    "Number of Clusters", "Number of Workers", "Number of Chunks", "Chunk Size", "Max Iterations", "Timing Repeats",
    "Empty Cluster Events",
)
PRIMARY_EXPERIMENTS = ("", "dataset_size")
EXPECTED_EXPERIMENTS = [
    "demo", "synthetic", "cold_warm_sequential", "cold_warm_multiprocessing", "cold_warm_dask_cold",
    "cold_warm_dask_warm", "dataset_size", "cluster_count", "workers", "chunk_size", "max_iterations", "tolerance",
]
SINGLE_MODE_EXPERIMENTS = {
    "cold_warm_sequential": ("Sequential",),
    "cold_warm_multiprocessing": ("Multiprocessing",),
    "cold_warm_dask_cold": ("Dask",),
    "cold_warm_dask_warm": ("Dask",),
}
LEGACY_EXPERIMENT_LABEL = "legacy (no experiment name)"
MODE_LABELS = {"sequential": "Sequential", "multiprocessing": "Multiprocessing", "dask": "Dask"}
MODE_ORDER = ["Sequential", "Multiprocessing", "Dask"]
NUMERIC_FIELDS = ["Execution Time", "Startup Time", "Total Time", "Inertia", "Speedup"]
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
INERTIA_RELATIVE_TOLERANCE = 1e-9
NOT_PERFORMED_SIZE = 1_000_000

# Results measured before this system existed. Recorded exactly as supplied; they must never be re-measured.
EXISTING_RESULTS = [
    (10_000, "Sequential", 13, True, "0.017482", "0", "0.017482", "17231.752702", "1.000000"),
    (10_000, "Multiprocessing", 13, True, "0.018927", "3.669301", "3.688229", "17231.752702", "0.004740"),
    (10_000, "Dask", 13, True, "0.512076", "1.383179", "1.895255", "17231.752702", "0.009224"),
    (100_000, "Sequential", 15, True, "0.679215", "0", "0.679215", "172142.895215", "1.000000"),
    (100_000, "Multiprocessing", 15, True, "0.343139", "6.215811", "6.558950", "172142.895215", "0.103555"),
    (100_000, "Dask", 15, True, "1.018589", "2.221481", "3.240070", "172142.895215", "0.209630"),
]


# --------------------------------------------------------------------------------------------- paths / formatting
def csv_path(results_dir=None):
    return os.path.join(results_dir or RESULTS_DIR, CSV_FILENAME)


def report_path(results_dir=None):
    return os.path.join(results_dir or RESULTS_DIR, REPORT_FILENAME)


def format_number(value):
    """Fixed 6-decimal text; exact zero is written as '0' (matches the supplied start-up value for Sequential)."""
    value = float(value)
    return "0" if value == 0 else f"{value:.6f}"


def _now():
    return datetime.now().strftime(TIMESTAMP_FORMAT)


def timestamp_now():
    return _now()


def _format_detail(column, value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return ""
    if isinstance(value, bool):
        return str(value)
    if column in TIME_DETAIL_COLUMNS:
        return format_number(value)
    if column == "Tolerance":
        return repr(float(value))
    if column in INTEGER_DETAIL_COLUMNS:
        return str(int(value))
    return str(value)


def make_row(dataset_size, mode, iterations, converged, execution_time, startup_time, total_time, inertia, speedup,
             timestamp=None, details=None):
    """Build one normalised CSV row (all values as text, in CSV_COLUMNS order)."""
    mode = MODE_LABELS.get(str(mode).lower(), str(mode))
    if mode not in MODE_ORDER:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODE_ORDER}")
    row = {
        "Dataset Size": str(int(dataset_size)),
        "Mode": mode,
        "Iterations": str(int(iterations)),
        "Converged": str(bool(converged)),
        "Execution Time": format_number(execution_time),
        "Startup Time": format_number(startup_time),
        "Total Time": format_number(total_time),
        "Inertia": format_number(inertia),
        "Speedup": format_number(speedup),
        "Experiment Date and Time": timestamp or _now(),
    }
    details = details or {}
    for column in DETAIL_COLUMNS:
        row[column] = _format_detail(column, details.get(column))
    return row


def record_to_row(record, timestamp=None):
    """Convert one dict produced by benchmark.build_records() into a CSV row. Timing definitions are not changed:
    Startup = cluster_startup_time, Total = total_time, Speedup = speedup_total (sequential total / mode total)."""
    details = {
        "Experiment": record.get("experiment"),
        "Run ID": record.get("run_id"),
        "Number of Clusters": record.get("n_clusters"),
        "Number of Workers": record.get("n_workers"),
        "Number of Chunks": record.get("n_chunks"),
        "Chunk Size": record.get("chunk_size_used"),
        "Max Iterations": record.get("max_iterations"),
        "Tolerance": record.get("tolerance"),
        "Data Transfer Time": record.get("data_transfer_time"),
        "Computation Time": record.get("computation_time"),
        "Timing Repeats": record.get("timing_repeats"),
        "Empty Cluster Events": record.get("empty_cluster_events"),
        "Validation Passed": record.get("validation_passed"),
    }
    return make_row(
        record["n_rows"], record["mode"], record["iterations"], record["converged"], record["execution_time"],
        record["cluster_startup_time"], record["total_time"], record["inertia"], record["speedup_total"],
        timestamp or record.get("timestamp"), details,
    )


def duplicate_key(row):
    """Identity of a measurement: everything except the timestamp. Re-saving identical results is a no-op, while a
    fresh run (different timings) is a new record."""
    run_id = (row.get("Run ID") or "").strip()
    if run_id:
        return ("run", run_id, row["Mode"])
    return (
        int(row["Dataset Size"]), row["Mode"], int(row["Iterations"]), row["Converged"].strip().lower() == "true",
        *(round(float(row[field]), 6) for field in NUMERIC_FIELDS),
    )


# --------------------------------------------------------------------------------------------------- CSV handling
def _read_header(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle), [])


def _migrate_legacy_file(path):
    with open(path, "rb") as handle:
        content = handle.read()
    lines = content.splitlines(keepends=True)
    padding = b"," * len(DETAIL_COLUMNS)
    migrated = [(",".join(CSV_COLUMNS) + "\r\n").encode("utf-8")]
    for line in lines[1:]:
        body = line.rstrip(b"\r\n")
        migrated.append(body + padding + line[len(body):] if body else line)
    migrated_content = b"".join(migrated)
    original_rows = list(csv.reader(io.StringIO(content.decode("utf-8"), newline="")))
    migrated_rows = list(csv.reader(io.StringIO(migrated_content.decode("utf-8"), newline="")))
    if [row[:len(LEGACY_COLUMNS)] for row in original_rows[1:]] != [row[:len(LEGACY_COLUMNS)] for row in migrated_rows[1:]]:
        raise RuntimeError(f"Refusing to migrate {path}: the existing records would not be preserved exactly.")
    descriptor, temporary = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(migrated_content)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def ensure_results_files(results_dir=None):
    """Create the results folder and an empty CSV (header only) if missing."""
    results_dir = results_dir or RESULTS_DIR
    os.makedirs(results_dir, exist_ok=True)
    path = csv_path(results_dir)
    if not os.path.exists(path):
        with open(path, "x", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=CSV_COLUMNS).writeheader()
    elif _read_header(path) == LEGACY_COLUMNS:
        _migrate_legacy_file(path)
    return path


def read_results(results_dir=None):
    path = csv_path(results_dir)
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames not in (LEGACY_COLUMNS, CSV_COLUMNS):
            raise ValueError(
                f"{path} has unexpected columns {reader.fieldnames}; refusing to modify it (expected {CSV_COLUMNS})."
            )
        return [{column: row.get(column) or "" for column in CSV_COLUMNS} for row in reader]


def append_results(rows, results_dir=None, update_report=True):
    """Append rows that are not already stored. Existing lines are never rewritten or removed.

    Returns (added, skipped) row counts. The Markdown report is regenerated afterwards."""
    results_dir = results_dir or RESULTS_DIR
    path = ensure_results_files(results_dir)
    seen = {duplicate_key(row) for row in read_results(results_dir)}
    new_rows = []
    for row in rows:
        normalised = make_row(
            *(row[column] for column in LEGACY_COLUMNS[:9]), timestamp=row[LEGACY_COLUMNS[9]],
            details={column: row.get(column) for column in DETAIL_COLUMNS},
        )
        key = duplicate_key(normalised)
        if key not in seen:
            seen.add(key)
            new_rows.append(normalised)
    if new_rows:
        with open(path, "rb") as handle:  # make sure the last existing line is terminated before appending
            content = handle.read()
        with open(path, "a", newline="", encoding="utf-8") as handle:
            if content and not content.endswith(b"\n"):
                handle.write("\r\n")
            csv.DictWriter(handle, fieldnames=CSV_COLUMNS).writerows(new_rows)
    if update_report:
        generate_report(results_dir)
    return len(new_rows), len(rows) - len(new_rows)


def register_existing_results(results_dir=None, timestamp=None):
    """Record the supplied 10K / 100K results exactly as given (idempotent). The timestamp is the registration time,
    because the original measurement time was not supplied."""
    timestamp = timestamp or _now()
    rows = [make_row(*values, timestamp=timestamp) for values in EXISTING_RESULTS]
    return append_results(rows, results_dir)


def save_benchmark_records(records, results_dir=None, timestamp=None):
    """Save benchmark.build_records() output (one dict per mode) to the CSV and refresh the report."""
    return append_results([record_to_row(record, timestamp) for record in records], results_dir)


# ------------------------------------------------------------------------------------------------ Markdown report
def _typed(row):
    return {
        "size": int(row["Dataset Size"]), "mode": row["Mode"], "iterations": int(row["Iterations"]),
        "converged": row["Converged"].strip().lower() == "true", "execution": float(row["Execution Time"]),
        "startup": float(row["Startup Time"]), "total": float(row["Total Time"]), "inertia": float(row["Inertia"]),
        "speedup": float(row["Speedup"]), "when": row["Experiment Date and Time"], "raw": row,
        "experiment": row["Experiment"].strip(), "workers": row["Number of Workers"].strip(),
        "group": row["Run ID"].strip() or f"legacy:{row['Experiment Date and Time']}",
    }


def _latest_per_size(rows):
    """{size: {mode: row}} for each dataset size."""
    groups = {}
    for row in rows:
        groups.setdefault((row["size"], row["group"]), {})[row["mode"]] = row
    latest = {}
    for (size, _), by_mode in groups.items():
        latest[size] = by_mode
    return dict(sorted(latest.items()))


def _table(headers, body, align_right_from=1):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" if i < align_right_from else "---:" for i in range(len(headers))) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in body]
    return "\n".join(lines)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def _relative_inertia_difference(baseline, candidate):
    difference = abs(candidate - baseline)
    reference = abs(baseline) or abs(candidate)
    if reference > 0:
        return difference / reference
    return 0.0 if difference == 0 else float("nan")


def build_report(rows):
    """Return the Markdown report text for a list of CSV rows (dicts keyed by CSV_COLUMNS)."""
    all_runs = [_typed(row) for row in rows]
    data = [run for run in all_runs if run["experiment"] in PRIMARY_EXPERIMENTS]
    latest = _latest_per_size(data)
    sizes = list(latest)
    out = [
        "# K-Means Benchmark Report (Problem 1: Large-Scale K-Means)",
        "",
        "_Generated automatically from `kmeans_results.csv`. Do not edit by hand: the file is regenerated after every "
        "benchmark save._",
        "",
        "## 1. Project and experiment overview",
        "",
        "Problem 1 clusters a large synthetic investor dataset with K-Means, implemented three ways that share the same "
        "algorithm and the same initial centroids: **Sequential** (single process), **Multiprocessing** (a pool of "
        "worker processes) and **Dask** (a `LocalCluster`). The experiment measures how each mode behaves as the "
        "dataset grows and whether parallelism pays off once worker start-up is counted.",
        "",
        "Column definitions (existing timing definitions, unchanged):",
        "",
        "- **Execution Time**: the K-Means fit loop (data transfer + computation); excludes worker start-up.",
        "- **Startup Time**: bringing up the workers (process pool or Dask cluster); 0 for Sequential.",
        "- **Total Time**: Startup Time + Execution Time (end-to-end cost).",
        "- **Speedup**: Sequential Total Time / the mode's Total Time (Sequential = 1.0). Values below 1.0 mean the mode "
        "was slower end-to-end than Sequential.",
        "- **Inertia**: final sum of squared distances to the assigned centroids.",
        "",
    ]
    if not all_runs:
        out += ["_No results have been recorded yet. Run `python -m kmeans_engine.benchmarks.results_store`._", ""]
        return "\n".join(out)

    if not data:
        out += ["## 2. Tested dataset sizes", "", "_No dataset-size results have been recorded yet._", ""]
    else:
        out += _build_dataset_size_sections(data, latest, sizes)

    out += ["## 8. All recorded runs (chronological, append-only)", ""]
    body = [(r["when"], f"{r['size']:,}", r["mode"], r["iterations"], r["converged"], f"{r['execution']:.6f}",
             f"{r['startup']:.6f}", f"{r['total']:.6f}", f"{r['inertia']:.6f}", f"{r['speedup']:.6f}",
             r["experiment"] or "N/A", r["workers"] or "N/A") for r in all_runs]
    out += [_table(["Date and time", "Dataset size", "Mode", "Iterations", "Converged", "Execution (s)", "Startup (s)",
                    "Total (s)", "Inertia", "Speedup", "Experiment", "Workers"], body, align_right_from=3), ""]
    supplied = sum(1 for r in all_runs if not r["experiment"])
    if supplied:
        out += [f"Note: the {supplied} row(s) with Experiment N/A are measurements supplied to the project and "
                "registered as-is; their timestamp is the time of registration, not of measurement.", ""]
    out += _build_experiment_overview(all_runs)
    return "\n".join(out)


def _build_experiment_overview(all_runs):
    by_experiment = {}
    for run in all_runs:
        by_experiment.setdefault(run["experiment"] or LEGACY_EXPERIMENT_LABEL, {}).setdefault(run["group"], set()).add(
            run["mode"]
        )
    names = EXPECTED_EXPERIMENTS + sorted(name for name in by_experiment if name not in EXPECTED_EXPERIMENTS)
    body = []
    for name in names:
        groups = by_experiment.get(name)
        if not groups:
            body.append((name, 0, 0, "N/A"))
            continue
        expected = set(SINGLE_MODE_EXPERIMENTS.get(name, MODE_ORDER))
        complete = all(expected <= modes for modes in groups.values())
        body.append((name, len(groups), sum(len(modes) for modes in groups.values()),
                     "COMPLETE" if complete else "INCOMPLETE"))
    return ["## 9. Recorded experiments and completeness", "",
            "Runs are groups of modes recorded together; N/A means no result of that experiment is in the CSV.", "",
            _table(["Experiment", "Runs", "Records", "Status"], body, align_right_from=1), ""]


def _build_dataset_size_sections(data, latest, sizes):
    out = [
        "## 2. Tested dataset sizes",
        "",
        "Dataset sizes with recorded results: " + ", ".join(f"**{size:,}** rows" for size in sizes) + ".",
        "",
    ]
    if NOT_PERFORMED_SIZE in sizes:
        out += [f"Results for the {NOT_PERFORMED_SIZE:,}-row experiment are present in the CSV.", ""]
    else:
        out += [f"> **The {NOT_PERFORMED_SIZE:,}-row experiment was NOT performed.** No {NOT_PERFORMED_SIZE:,}-row "
                "results exist, and no conclusion in this report should be extrapolated to that size.", ""]

    out += ["## 3. Benchmark results per dataset size", "",
            "When a size was measured more than once, the most recent record is shown here; every record is listed in "
            "section 8.", ""]
    for size, by_mode in latest.items():
        out += [f"### {size:,} rows", ""]
        body = [
            (m, r["iterations"], r["converged"], f"{r['execution']:.6f}", f"{r['startup']:.6f}", f"{r['total']:.6f}",
             f"{r['inertia']:.6f}", f"{r['speedup']:.6f}")
            for m in MODE_ORDER if (r := by_mode.get(m))
        ]
        out += [_table(["Mode", "Iterations", "Converged", "Execution (s)", "Startup (s)", "Total (s)", "Inertia",
                        "Speedup"], body), ""]

    out += ["## 4. Performance comparison: Sequential vs Multiprocessing vs Dask", ""]
    body = []
    for size, by_mode in latest.items():
        if not all(m in by_mode for m in MODE_ORDER):
            body.append((f"{size:,}", "INCOMPLETE", "INCOMPLETE", "N/A", "N/A"))
            continue
        fastest_exec = min(MODE_ORDER, key=lambda m: by_mode[m]["execution"])
        fastest_total = min(MODE_ORDER, key=lambda m: by_mode[m]["total"])
        seq_total = by_mode["Sequential"]["total"]
        body.append((
            f"{size:,}", fastest_exec, fastest_total,
            f"{_ratio(by_mode['Multiprocessing']['total'], seq_total):.1f}x",
            f"{_ratio(by_mode['Dask']['total'], seq_total):.1f}x",
        ))
    out += [_table(["Dataset size", "Fastest by execution time", "Fastest by total time",
                    "Multiprocessing total / Sequential total", "Dask total / Sequential total"], body), ""]
    for size, by_mode in latest.items():
        if not all(m in by_mode for m in MODE_ORDER):
            continue
        seq = by_mode["Sequential"]
        mp, dk = by_mode["Multiprocessing"], by_mode["Dask"]
        out.append(
            f"- **{size:,} rows:** execution-only speedup vs Sequential is {_ratio(seq['execution'], mp['execution']):.2f}x "
            f"for Multiprocessing and {_ratio(seq['execution'], dk['execution']):.2f}x for Dask; end-to-end (Speedup "
            f"column) it is {mp['speedup']:.3f}x and {dk['speedup']:.3f}x."
        )
    out.append("")

    out += ["## 5. Execution time versus startup overhead", "",
            "Share of Total Time spent on worker start-up (Startup / Total). Sequential has no start-up.", ""]
    body = []
    for size, by_mode in latest.items():
        for m in MODE_ORDER:
            if m in by_mode and m != "Sequential":
                r = by_mode[m]
                body.append((f"{size:,}", m, f"{r['execution']:.6f}", f"{r['startup']:.6f}",
                             f"{100 * _ratio(r['startup'], r['total']):.1f}%",
                             f"{_ratio(r['startup'], r['execution']):.1f}x"))
    out += [_table(["Dataset size", "Mode", "Execution (s)", "Startup (s)", "Startup share of total",
                    "Startup / execution"], body, align_right_from=2), ""]
    for size, by_mode in latest.items():
        seq = by_mode.get("Sequential")
        for m in ("Multiprocessing", "Dask"):
            r = by_mode.get(m)
            if seq and r:
                verdict = "pays off" if r["total"] < seq["total"] else "does not pay off"
                compute = "faster" if r["execution"] < seq["execution"] else "slower"
                out.append(
                    f"- {size:,} rows, {m}: the fit loop alone is {compute} than Sequential "
                    f"({r['execution']:.6f}s vs {seq['execution']:.6f}s), but with {r['startup']:.3f}s of start-up the "
                    f"end-to-end time is {r['total']:.6f}s vs {seq['total']:.6f}s, so parallelism {verdict} at this size."
                )
    out.append("")

    out += ["## 6. Convergence and inertia consistency checks", "",
            "All modes start from the same centroids, so they should converge in the same number of iterations to the "
            f"same inertia (relative tolerance {INERTIA_RELATIVE_TOLERANCE:g}).", ""]
    body = []
    for size, by_mode in latest.items():
        if not all(m in by_mode for m in MODE_ORDER):
            body.append((f"{size:,}", "INCOMPLETE", "INCOMPLETE", "N/A", "INCOMPLETE"))
            continue
        seq = by_mode["Sequential"]
        others = [by_mode[m] for m in MODE_ORDER]
        same_iterations = len({r["iterations"] for r in others}) == 1
        all_converged = all(r["converged"] for r in others)
        worst = max(_relative_inertia_difference(seq["inertia"], r["inertia"]) for r in others)
        consistent = math.isfinite(worst) and worst <= INERTIA_RELATIVE_TOLERANCE
        body.append((f"{size:,}", "PASS" if same_iterations else "FAIL", "PASS" if all_converged else "FAIL",
                     f"{worst:.2e}", "PASS" if consistent else "FAIL"))
    out += [_table(["Dataset size", "Same iterations in all modes", "All converged", "Max relative inertia difference",
                    "Inertia consistent"], body), ""]

    out += ["## 7. Conclusions", ""]
    complete = [(s, b) for s, b in latest.items() if all(m in b for m in MODE_ORDER)]
    incomplete = [s for s, b in latest.items() if not all(m in b for m in MODE_ORDER)]
    if complete:
        wins = sum(1 for _, b in complete if min(MODE_ORDER, key=lambda m: b[m]["total"]) == "Sequential")
        out.append(f"- Sequential had the lowest end-to-end Total Time at {wins} of {len(complete)} tested dataset "
                   "sizes.")
    if incomplete:
        out.append("- Results are INCOMPLETE (not all three modes recorded) for: "
                   + ", ".join(f"{size:,}" for size in incomplete) + "; no comparison is reported for these sizes.")
    parallel = [r for r in data if r["mode"] != "Sequential"]
    if parallel:
        larger = sum(1 for r in parallel if r["startup"] > r["execution"])
        out.append(f"- Worker start-up was larger than the fit-loop Execution Time in {larger} of {len(parallel)} "
                   "recorded parallel runs.")
    out += [
            "- Parallel results are numerically consistent with Sequential wherever section 6 reports PASS.",
            f"- Only the sizes listed in section 2 were tested; nothing is claimed for untested sizes, in particular "
            f"{NOT_PERFORMED_SIZE:,} rows." if NOT_PERFORMED_SIZE not in sizes else
            "- Only the sizes listed in section 2 were tested.", ""]
    return out


def generate_report(results_dir=None):
    """Regenerate the Markdown report from the CSV (atomic replace, so a crash never leaves a half-written report)."""
    results_dir = results_dir or RESULTS_DIR
    ensure_results_files(results_dir)
    text = build_report(read_results(results_dir))
    path = report_path(results_dir)
    descriptor, temporary = tempfile.mkstemp(dir=results_dir, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise
    return path


# ------------------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Register the existing 10K/100K K-Means results (idempotent) and regenerate the Markdown report. "
                    "Does not run any experiment.")
    parser.add_argument("--results-dir", default=None, help="Override the results folder (default: benchmarks/results).")
    args = parser.parse_args(argv)
    added, skipped = register_existing_results(args.results_dir)
    print(f"Existing results: {added} added, {skipped} already present.")
    print(f"CSV:    {csv_path(args.results_dir)}")
    print(f"Report: {report_path(args.results_dir)}")


if __name__ == "__main__":
    main()
