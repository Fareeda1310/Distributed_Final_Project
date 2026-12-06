"""Data layer of the Performance PDF report. No reportlab, no matplotlib, no Tk: fully unit-testable.

Every number the report shows is either

* read from a stored experiment (``results/experiments/<id>.json``)           -> "measured",
* produced by ``performance.analysis.build_comparison`` (speedup, efficiency)  -> "derived",
* recomputed here from stored values with a formula that is documented in
  ``performance/metrics.py``                                                   -> "derived",
* or explicitly unavailable / not applicable, with a reason.

Nothing is estimated, interpolated or invented. In particular:

* Worker identifiers are the keys the engine stored (``"pid-16460"``). They are shown in full
  ("PID 16460"), never truncated and never renamed.
* Load imbalance is the project's documented ``max(busy) / mean(busy)``
  (``performance.metrics.load_imbalance``; 1.0 = balanced). It is only reported when at least two
  workers with a positive total busy time were observed; otherwise it is unavailable with a reason.
  (``metrics.load_imbalance`` itself returns 1.0 for empty / zero-load input, which would read as
  "perfectly balanced" for something that was never measured, so that fallback is NOT used here.)
* Speedup / efficiency come from ``analysis.build_comparison`` and are shown only when its baseline
  rule (same engine + data size, same chunk size, else the fastest sequential run of that engine and
  size) found a sequential run. Otherwise ``N/A`` plus the reason.
"""

import math
from dataclasses import dataclass, field
from datetime import datetime

from performance import analysis
from ..services.results_model import comparison_input as _comparison_input
from performance.metrics import load_imbalance as documented_load_imbalance

from ..services import results_model as RM
from ..services.formatting import is_number

NA = "N/A"                  # not recorded / not computable for this run
NOT_APPLICABLE = "\u2014"   # em dash: the metric does not apply (e.g. a sequential run has no workers to balance)

MODE_ORDER = RM.MODE_ORDER
REL_TOL = 1e-6              # tolerance when comparing a stored value with its recomputation
UTIL_TOL = 1e-6             # utilisation must lie in [0, 1 + UTIL_TOL]

# Which processes the stored ``avg_cpu_percent`` / ``peak_cpu_percent`` describe. This is a property
# of the ENGINE that produced the record (verified in source, see GUI report notes):
#   monte_carlo/engine.py   avg_cpu_percent = psutil.cpu_percent  -> SYSTEM-WIDE (other programs included)
#   performance/monitor.py  avg_cpu_percent = cpu seconds of driver + children / (elapsed * cores)
#                           -> share of the whole machine used by the experiment's process tree
CPU_BASIS_SYSTEM = "system-wide"
CPU_BASIS_TREE = "process tree"
CPU_BASIS_UNKNOWN = "unspecified"


def cpu_basis(record_engine):
    engine = str(record_engine or "")
    if engine == "monte_carlo":
        return CPU_BASIS_SYSTEM
    if engine.startswith("graph_") or engine in ("graph", "graph_analytics", "kmeans"):
        return CPU_BASIS_TREE
    return CPU_BASIS_UNKNOWN


# ====================================================================== small helpers
_ENGINE_NAMES = {"monte_carlo": "Monte Carlo", "kmeans": "K-Means", "fault_tolerance": "Fault Tolerance Demo",
                 "graph": "Graph Analytics", "graph_analytics": "Graph Analytics"}


def engine_display(record_engine, engines=None):
    """Friendly engine name: from the GUI's engine catalogue when given, else from a fixed name table."""
    engines = engines or {}
    text = str(record_engine or "")
    if text in engines or (text.startswith("graph_") and "graph" in engines):
        return RM.record_engine_label(text, engines)
    if text in _ENGINE_NAMES:
        return _ENGINE_NAMES[text]
    if text.startswith("graph_"):
        return f"Graph Analytics \u00b7 {text[6:].replace('_', ' ').capitalize()}"
    return text or "unknown engine"


def worker_label(key):
    """Readable form of an engine-stored worker key. Never truncates; never invents an id.

    ``"pid-16460"`` -> ``"PID 16460"``; ``3`` / ``"3"`` -> ``"W3"``; anything else is returned as is.
    """
    text = str(key)
    lowered = text.lower()
    if lowered.startswith("pid-") and lowered[4:].isdigit():
        return f"PID {lowered[4:]}"
    if isinstance(key, int) or text.isdigit():
        return f"W{text}"
    return text


def short_id(exp_id):
    """'exp_20261205_223537_7279' -> '20261205_223537_7279' (the 'exp_' prefix carries no information)."""
    text = str(exp_id or "")
    return text[4:] if text.startswith("exp_") else text


def representative_record(records):
    """The repetition whose execution time is the (lower) median. A REAL stored record, so per-worker
    values stay internally consistent; per-repetition worker ids are different processes and are never merged."""
    valid = [r for r in records if is_number(r.get("execution_time"))]
    if not valid:
        return (records[0], 0) if records else (None, None)
    ordered = sorted(range(len(valid)), key=lambda i: valid[i]["execution_time"])
    pick = valid[ordered[(len(valid) - 1) // 2]]
    return pick, records.index(pick)


def _median(values):
    return RM.median(values)


# ====================================================================== worker-level data
@dataclass
class WorkerRow:
    key: str
    label: str
    utilization: float
    busy: float = None


@dataclass
class WorkerData:
    """Per-worker measurements of ONE repetition (``rep_index`` of ``rep_total``), or why there are none."""
    available: bool = False
    reason: str = ""                       # why unavailable (empty when available)
    rows: list = field(default_factory=list)
    rep_index: int = None                  # 1-based
    rep_total: int = 0
    configured_workers: int = None
    observed_workers: int = 0
    imbalance: float = None                # max(busy)/mean(busy); None = unavailable
    imbalance_reason: str = ""             # why None
    imbalance_status: str = "unavailable"  # derived | reported | unavailable | not_applicable
    notes: list = field(default_factory=list)


def analyse_workers(records, configured_workers, mode):
    """Validate and extract the worker-level measurements of the representative repetition."""
    data = WorkerData(rep_total=len(records), configured_workers=configured_workers)
    rec, idx = representative_record(records)
    if rec is None:
        data.reason = "no repetition was recorded"
        data.imbalance_reason = data.reason
        return data
    data.rep_index = idx + 1

    util = rec.get("worker_utilization")
    busy = rec.get("worker_busy") if isinstance(rec.get("worker_busy"), dict) else {}
    if not isinstance(util, dict) or not util:
        data.reason = "the engine did not record per-worker utilization for this run"
        _imbalance_without_workers(data, rec, mode)
        return data

    rows, dropped = [], 0
    for key, value in util.items():
        if is_number(value) and 0.0 <= value <= 1.0 + UTIL_TOL:
            b = busy.get(key)
            rows.append(WorkerRow(str(key), worker_label(key), min(1.0, float(value)),
                                  float(b) if is_number(b) and b >= 0 else None))
        else:
            dropped += 1
    if dropped:
        data.notes.append(f"{dropped} stored utilization value(s) outside 0-100% were ignored")
    if not rows:
        data.reason = "all stored utilization values are invalid (outside 0-100% or not numeric)"
        data.imbalance_reason = data.reason
        return data

    def sort_key(row):
        digits = "".join(ch for ch in row.key if ch.isdigit())
        return (0, int(digits), row.key) if digits else (1, 0, row.key)

    data.rows = sorted(rows, key=sort_key)
    data.available = True
    data.observed_workers = len(data.rows)

    # ---- load imbalance: documented formula max(busy) / mean(busy), only with >= 2 measured workers
    busy_values = [r.busy for r in data.rows if r.busy is not None]
    stored = rec.get("load_imbalance")
    if mode == "sequential" or (configured_workers or 1) == 1 and data.observed_workers == 1:
        data.imbalance_status = "not_applicable"
        data.imbalance_reason = "single worker: there is nothing to balance"
    elif len(busy_values) < 2 or len(busy_values) != data.observed_workers:
        if data.observed_workers == 1 and (configured_workers or 1) > 1:
            data.imbalance_reason = (f"only 1 of {configured_workers} configured workers executed tasks, "
                                     "so imbalance cannot be computed from one observed worker")
        else:
            data.imbalance_reason = "per-worker busy times were not stored, so the imbalance cannot be verified"
        if is_number(stored) and len(busy_values) < 2 and data.observed_workers > 1:
            data.imbalance, data.imbalance_status = float(stored), "reported"
            data.imbalance_reason = "value reported by the engine; per-worker busy times were not stored to verify it"
    elif sum(busy_values) <= 0:
        data.imbalance_reason = "total busy time is zero, so max/mean is undefined"
    else:
        computed = documented_load_imbalance(busy_values)
        data.imbalance, data.imbalance_status = computed, "derived"
        if is_number(stored) and abs(stored - computed) > REL_TOL * max(1.0, computed):
            data.notes.append(f"stored load imbalance ({stored:.4f}) differs from max/mean of the stored "
                              f"busy times ({computed:.4f}); the recomputed value is shown")
    if data.observed_workers > 1 and configured_workers and data.observed_workers < configured_workers:
        data.notes.append(f"only {data.observed_workers} of {configured_workers} configured workers executed "
                          "tasks; workers that ran nothing are not in the stored data, so the imbalance may "
                          "understate the true skew")

    # utilisation consistency: busy / util = the engine's compute-phase time, which must not exceed execution_time
    exec_time = rec.get("execution_time")
    for row in data.rows:
        if row.busy and row.utilization > 0 and is_number(exec_time):
            implied_compute = row.busy / row.utilization
            if implied_compute > exec_time * 1.05:
                data.notes.append("stored utilization implies a compute phase longer than the execution time "
                                  f"for {row.label}; values are shown as stored")
                break
    return data


def _imbalance_without_workers(data, rec, mode):
    stored = rec.get("load_imbalance")
    if mode == "sequential":
        data.imbalance_status = "not_applicable"
        data.imbalance_reason = "single worker: there is nothing to balance"
    elif is_number(stored):
        data.imbalance, data.imbalance_status = float(stored), "reported"
        data.imbalance_reason = "value reported by the engine; per-worker measurements were not stored to verify it"
    else:
        data.imbalance_reason = "the engine recorded no per-worker measurements"


# ====================================================================== one experiment
@dataclass
class ExperimentRow:
    id: str
    short_id: str
    name: str
    created_at: str
    status: str
    error: str
    engine_key: str                 # config engine ("graph")
    record_engine: str              # record engine ("graph_pagerank"); falls back to the config engine
    engine_label: str
    mode: str
    n_workers: int
    data_size: int
    scheduling: str
    chunk_configured: int
    chunk_resolved: int
    reps_configured: int
    reps_recorded: int
    wall_time: float
    exec_median: float
    exec_min: float
    exec_max: float
    startup_median: float
    startup_note: str
    peak_memory_mb: float
    cpu_avg: float
    cpu_peak: float
    cpu_basis: str
    completed_tasks: int
    failed_tasks: int
    n_tasks: int
    overhead: float
    overhead_fraction: float
    overhead_note: str
    task_stats: dict
    task_times: list
    workers: WorkerData
    fault_events: list
    fault_injected: bool

    @property
    def is_sequential(self):
        return self.mode == "sequential"


def _startup(records, mode, record_engine):
    """(median startup, note). Sequential start-up is 0 by the timing contract (not a measurement)."""
    values = [r.get("startup_time") for r in records]
    value = _median(values)
    if value is not None:
        return value, ""
    if mode == "sequential":
        return None, "not applicable (sequential)"
    if str(record_engine).startswith("graph_") and mode == "multiprocessing":
        return None, "the graph multiprocessing engine creates its pool inside the timed region and does not report it"
    return None, "not recorded by this engine"


def _overhead(records, mode, record_engine):
    """(overhead seconds, fraction, note). The stored value is an ESTIMATE (engine docs): wall/compute time minus
    sum(task times)/workers, so it also contains idle waiting and imbalance; it is not a network measurement."""
    if mode == "sequential":
        return None, None, "not applicable (sequential: no inter-process communication)"
    value = _median([r.get("communication_overhead") for r in records])
    if value is None:
        return None, None, "not recorded by this engine"
    fraction = _median([r.get("overhead_fraction") for r in records]) if record_engine == "monte_carlo" else None
    return value, fraction, "estimate: dispatch + transfer + idle waiting + imbalance"


def _task_stats(records):
    values = []
    for r in records:
        values.extend(float(v) for v in (r.get("task_times") or []) if is_number(v))
    if not values:
        return {}, []
    mean = sum(values) / len(values)
    return {"count": len(values), "mean": mean, "min": min(values), "max": max(values)}, values


def summarize_experiment_for_report(exp, engines=None):
    cfg = exp.get("config") or {}
    recs = [r for r in (exp.get("records") or []) if isinstance(r, dict)]
    engines = engines or {}
    engine_key = cfg.get("engine") or ""
    record_engine = next((r.get("engine") for r in recs if r.get("engine")), None) or (
        f"{engine_key}_{cfg.get('algorithm')}" if cfg.get("algorithm") else engine_key)
    mode = cfg.get("mode") or ""
    n_workers = cfg.get("n_workers") if is_number(cfg.get("n_workers")) else None
    peaks = RM.finite([r.get("peak_memory_mb") for r in recs])
    peak_cpu = RM.finite([r.get("peak_cpu_percent") for r in recs])
    chunks = [c for c in (r.get("chunk_size") for r in recs) if is_number(c)]
    execs = RM.finite([r.get("execution_time") for r in recs])
    startup, startup_note = _startup(recs, mode, record_engine)
    overhead, fraction, overhead_note = _overhead(recs, mode, record_engine)
    stats, times = _task_stats(recs)
    exp_id = exp.get("id") or ""
    return ExperimentRow(
        id=exp_id, short_id=short_id(exp_id), name=exp.get("name") or exp_id, created_at=exp.get("created_at") or "",
        status=exp.get("status") or "unknown", error=exp.get("error"), engine_key=engine_key,
        record_engine=record_engine, engine_label=engine_display(record_engine, engines),
        mode=mode, n_workers=int(n_workers) if n_workers is not None else None,
        data_size=cfg.get("data_size") if is_number(cfg.get("data_size")) else None,
        scheduling=cfg.get("scheduling"), chunk_configured=cfg.get("chunk_size"),
        chunk_resolved=int(chunks[0]) if chunks else None, reps_configured=cfg.get("repetitions") or 1,
        reps_recorded=len(recs), wall_time=RM.clean(exp.get("wall_time")),
        exec_median=_median(execs), exec_min=min(execs, default=None), exec_max=max(execs, default=None),
        startup_median=startup, startup_note=startup_note,
        peak_memory_mb=max(peaks) if peaks else None, cpu_avg=_median([r.get("avg_cpu_percent") for r in recs]),
        cpu_peak=max(peak_cpu) if peak_cpu else None, cpu_basis=cpu_basis(record_engine),
        completed_tasks=RM._sum_or_none([r.get("completed_tasks") for r in recs]),
        failed_tasks=RM._sum_or_none([r.get("failed_tasks") for r in recs]),
        n_tasks=RM._sum_or_none([r.get("n_tasks") for r in recs]),
        overhead=overhead, overhead_fraction=fraction, overhead_note=overhead_note,
        task_stats=stats, task_times=times, workers=analyse_workers(recs, n_workers, mode),
        fault_events=list(exp.get("fault_events") or []),
        fault_injected=any(r.get("fault_injected") for r in recs))


# ====================================================================== comparison groups with baseline provenance
@dataclass
class ReportRow:
    """One configuration row of the analysis DataFrame plus the provenance of its baseline."""
    data: dict                    # COMPARISON_FIELDS values (None = unavailable)
    role: str                     # "baseline" | "compared" | "no_baseline"
    baseline_time: float = None   # T_seq = speedup x time (derived from the analysis' own speedup)
    baseline_match: str = ""      # "same chunk size" | "fastest sequential run (different chunk size)"
    reason: str = ""              # why speedup/efficiency are N/A


@dataclass
class ReportGroup:
    engine: str
    data_size: int
    label: str
    rows: list
    view_group: object            # RM.ComparisonGroup (reused for the chart series)
    has_speedup: bool

    @property
    def n_parallel(self):
        return sum(1 for r in self.rows if r.role != "baseline")


def _baseline_provenance(row, seq_rows):
    """(baseline_time, match description) for a non-sequential row that has a speedup."""
    speedup, t = row["speedup"], row["execution_time"]
    if speedup is None or t is None:
        return None, ""
    t_seq = speedup * t
    exact = [s for s in seq_rows if s["chunk_size"] == row["chunk_size"]]
    match = "same chunk size" if exact else "fastest sequential run (different chunk size)"
    return t_seq, match


_SIZE_UNITS = {"monte_carlo": "simulations", "kmeans": "points", "fault_tolerance": "tasks"}


def _group_label(group, engines):
    """'Graph Analytics - Degree centrality . 5,000 nodes' (catalogue names when available)."""
    info = engines.get(group.engine) or engines.get("graph" if str(group.engine).startswith("graph_") else "")
    unit = info.size_label.lower() if info else ("nodes" if str(group.engine).startswith("graph_")
                                                   else _SIZE_UNITS.get(group.engine, "items"))
    return f"{engine_display(group.engine, engines)} \u00b7 {group.data_size:,} {unit}"


def build_groups(df, engines):
    view = RM.build_comparison_view(df, engines)
    groups = []
    for g in view.groups:
        seq_rows = [r for r in g.rows if r["mode"] == "sequential"]
        rows = []
        for r in g.rows:
            if r["mode"] == "sequential":
                rows.append(ReportRow(r, "baseline"))
            elif r["speedup"] is not None:
                t_seq, match = _baseline_provenance(r, seq_rows)
                rows.append(ReportRow(r, "compared", t_seq, match))
            else:
                reason = ("no sequential run of the same engine and data size is part of this report"
                          if not seq_rows else "speedup could not be computed (invalid time)")
                rows.append(ReportRow(r, "no_baseline", reason=reason))
        groups.append(ReportGroup(g.engine, g.data_size, _group_label(g, engines), rows, g, g.has_speedup))
    groups.sort(key=lambda x: (x.label, x.data_size))
    return groups


def excluded_records(experiments):
    """[(short exp id, repetition, reason)] for every record ``analysis.is_clean`` rejects."""
    out = []
    for exp in experiments:
        if not isinstance(exp, dict):
            continue
        for i, rec in enumerate(exp.get("records") or [], 1):
            if not isinstance(rec, dict) or analysis.is_clean(rec):
                continue
            if (rec.get("status") or "completed") != "completed":
                reason = f"status '{rec.get('status')}'"
            elif (rec.get("failed_tasks") or 0) > 0:
                reason = f"{rec.get('failed_tasks')} failed task(s)"
            elif rec.get("fault_injected"):
                reason = "fault injection was enabled"
            else:
                reason = "invalid execution time"
            out.append((short_id(exp.get("id")), i, reason))
    return out


# ====================================================================== the whole report
@dataclass
class ReportModel:
    generated_at: datetime
    experiments: list                       # ExperimentRow, oldest first
    groups: list                            # ReportGroup
    excluded: list                          # (short id, rep, reason)
    notes: list                             # honest caveats about how the data may be compared
    status_counts: dict
    engines_used: list
    modes_used: list
    date_range: tuple                       # (first, last) ISO dates or (None, None)
    comparison_df: object = None

    @property
    def is_empty(self):
        return not self.experiments


def build_report(experiments, engines=None, generated_at=None):
    """Assemble everything the PDF shows from stored experiment dicts. Never raises for partial data:
    an unreadable experiment is skipped by the caller; a missing metric simply stays unavailable."""
    engines = engines or {}
    rows = [summarize_experiment_for_report(e, engines) for e in experiments if isinstance(e, dict)]
    rows.sort(key=lambda r: (r.created_at, r.id))

    records = [r for e in experiments if isinstance(e, dict) for r in (e.get("records") or []) if isinstance(r, dict)]
    df = analysis.build_comparison(_comparison_input(records)) if records else None
    groups = build_groups(df, engines) if df is not None and len(df) else []

    counts = {}
    for r in rows:
        counts[r.status] = counts.get(r.status, 0) + 1
    dates = sorted({r.created_at[:10] for r in rows if r.created_at})

    notes = []
    if len(dates) > 1:
        notes.append(f"The experiments were created on different dates ({dates[0]} to {dates[-1]}). "
                     "Baselines are matched only by engine, data size and chunk size; the comparison does not "
                     "verify that the runs used the same machine or load.")
    if any(g.rows and any(r.role == "compared" and r.baseline_match.startswith("fastest") for r in g.rows)
           for g in groups):
        notes.append("Where no sequential run with the same chunk size exists, the analysis module falls back to the "
                     "fastest sequential run of that engine and data size (marked in the Baseline column).")

    return ReportModel(
        generated_at=generated_at or datetime.now(), experiments=rows, groups=groups,
        excluded=excluded_records(experiments), notes=notes, status_counts=counts,
        engines_used=sorted({r.engine_label for r in rows}),
        modes_used=sorted({r.mode for r in rows if r.mode}, key=lambda m: MODE_ORDER.get(m, 9)),
        date_range=(dates[0], dates[-1]) if dates else (None, None), comparison_df=df)


# ====================================================================== headline figures and data coverage (report v2)
@dataclass
class Kpi:
    """One headline tile. ``value`` is already formatted; ``available`` False means the value is N/A."""
    label: str
    value: str
    sub: str = ""
    available: bool = True


def headline_kpis(model):
    """Four tiles, every one a plain fact of the stored data (or an explicit N/A with the reason)."""
    exps = model.experiments
    done = model.status_counts.get("completed", 0)
    others = len(exps) - done
    kpis = [Kpi("Experiments", str(len(exps)),
                f"{done} completed" + (f", {others} not clean" if others else ""))]

    compared = [(g, r) for g in model.groups for r in g.rows if r.role == "compared"]
    if compared:
        g, best = max(compared, key=lambda x: x[1].data["speedup"])
        d = best.data
        kpis.append(Kpi("Best speedup", f"{d['speedup']:.2f}\u00d7",
                        f"{RM.config_label(d['mode'], d['n_workers'], None, None, False, False)}, "
                        f"efficiency {f_pct(d['efficiency'], ratio=True)}"))
    else:
        why = ("no sequential baseline in this report" if any(r.role == "no_baseline" for g in model.groups
                                                             for r in g.rows) else "no parallel run to compare")
        kpis.append(Kpi("Best speedup", NA, why, available=False))

    mem = [(r.peak_memory_mb, r) for r in exps if r.peak_memory_mb is not None]
    if mem:
        value, row = max(mem, key=lambda x: x[0])
        kpis.append(Kpi("Highest peak memory", f_mb(value), f"{row.engine_label}, {row.mode}"))
    else:
        kpis.append(Kpi("Highest peak memory", NA, "not recorded", available=False))

    completed = RM._sum_or_none([r.completed_tasks for r in exps])
    failed = RM._sum_or_none([r.failed_tasks for r in exps])
    if completed is not None:
        kpis.append(Kpi("Tasks executed", f_int(completed), f"{f_int(failed, '0')} failed"))
    else:
        kpis.append(Kpi("Tasks executed", NA, "not recorded", available=False))
    return kpis


COVERAGE_COLUMNS = ("Time", "Start-up", "CPU", "Memory", "Task times", "Worker data", "Overhead")
# cell states: "yes" recorded | "na" the metric does not apply to this run | "missing" not recorded by the engine


def coverage_row(r):
    """[(column, state)] for one experiment: which measurements exist, so every N/A in the report is visible at once."""
    seq = r.is_sequential
    return [("Time", "yes" if r.exec_median is not None else "missing"),
            ("Start-up", "na" if seq else ("yes" if r.startup_median is not None else "missing")),
            ("CPU", "yes" if r.cpu_avg is not None else "missing"),
            ("Memory", "yes" if r.peak_memory_mb is not None else "missing"),
            ("Task times", "yes" if r.task_stats else "missing"),
            ("Worker data", "yes" if r.workers.available else "missing"),
            ("Overhead", "na" if seq else ("yes" if r.overhead is not None else "missing"))]


def time_breakdown_rows(model):
    """Experiments whose stored overhead lets the compute phase be split into task work and overhead.

    (row, startup or None, work, overhead). work = execution time - estimated overhead; rows where that would be
    negative (inconsistent data) are left out rather than clamped.
    """
    out = []
    for r in model.experiments:
        if r.is_sequential or r.overhead is None or r.exec_median is None:
            continue
        work = r.exec_median - r.overhead
        if work < 0 or r.overhead < 0:
            continue
        out.append((r, r.startup_median, work, r.overhead))
    return out


# ====================================================================== formatting shared by the PDF tables
def f_num(value, digits=3, na=NA):
    return f"{value:.{digits}f}" if is_number(value) else na


def f_seconds(value, na=NA):
    if not is_number(value):
        return na
    if value < 0.01:
        return f"{value * 1000:.2f} ms"
    if value < 100:
        return f"{value:.3f} s"
    return f"{value:.1f} s"


def f_mb(value, na=NA):
    if not is_number(value):
        return na
    return f"{value / 1024:.2f} GB" if value >= 1024 else f"{value:.1f} MB"


def f_pct(value, ratio=False, digits=0, na=NA):
    if not is_number(value):
        return na
    return f"{(value * 100 if ratio else value):.{digits}f}%"


def f_int(value, na=NA):
    return f"{int(value):,}" if is_number(value) else na