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
* Speedup / efficiency are computed per EXPERIMENT (one row per stored experiment; repetitions of one
  experiment are summarised by ``analysis.build_comparison`` with the median, experiments are never pooled)
  with the formulas of ``performance.metrics``. Baseline rule (same as ``analysis``): the sequential run of the
  same engine + data size with the same chunk size, else the fastest sequential run of that engine and size.
  No sequential run -> ``N/A`` plus the reason.
* CPU values of runs that are too short for the CPU timer are N/A with the reason (see ``cpu_reliability``).
"""

import math
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from performance import analysis
from ..services.results_model import comparison_input as _comparison_input
from performance.metrics import (karp_flatt, load_imbalance as documented_load_imbalance, safe_efficiency,
                                 safe_speedup)

from ..services import results_model as RM
from ..services.formatting import is_number

NA = "N/A"                  # not recorded / not computable for this run
NOT_APPLICABLE = "\u2014"   # em dash: the metric does not apply (e.g. a sequential run has no workers to balance)

MODE_ORDER = RM.MODE_ORDER
REL_TOL = 1e-6              # tolerance when comparing a stored value with its recomputation
UTIL_TOL = 1e-6             # utilisation must lie in [0, 1 + UTIL_TOL]
# CPU values come from CPU-second counters (15.6 ms steps on Windows) divided by the monitor's own start-to-stop
# window, which is longer than the run itself. Below CPU_MIN_EXEC_S, or when the window is more than
# CPU_MAX_WINDOW_RATIO times the execution time, the values are noise and are reported as N/A with the reason.
CPU_MIN_EXEC_S = 0.1
CPU_MAX_WINDOW_RATIO = 1.5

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


SHORT_HEX = 6          # hex digits kept from a long random id suffix


def short_id(exp_id, hex_digits=SHORT_HEX):
    """'exp_20261205_223537_7279' -> '20261205_223537_7279' (the 'exp_' prefix carries no information).

    A long random suffix (more than 8 characters, e.g. a 32-hex uuid) is cut to its first ``hex_digits`` characters:
    '20261207_033651_cf7461b0a90e44e78205cbdfd5f969b6' -> '20261207_033651_cf7461'. Short ids are not changed."""
    text = str(exp_id or "")
    text = text[4:] if text.startswith("exp_") else text
    head, sep, tail = text.rpartition("_")
    if sep and len(tail) > 8:
        return f"{head}_{tail[:max(1, hex_digits)]}"
    return text


def unique_short_ids(ids):
    """{full id: short id} with every short id unique inside ``ids``. Two different ids that collide get their random
    suffix extended (one character at a time, up to the full suffix); identical ids map to one short id."""
    ids = list(dict.fromkeys(i for i in ids if i))
    out = {i: short_id(i) for i in ids}
    n = SHORT_HEX
    while n < 64:
        seen = {}
        for i, sid in out.items():
            seen.setdefault(sid, []).append(i)
        clashes = [group for group in seen.values() if len(group) > 1]
        if not clashes:
            break
        n += 1
        for group in clashes:
            for i in group:
                out[i] = short_id(i, n)
        if all(short_id(i, n) == short_id(i, n - 1) for g in clashes for i in g):
            break                                    # nothing left to extend (suffix already complete)
    return out


def representative_record(records):
    """The repetition whose execution time is closest to the median execution time (the lower one on a tie).

    A REAL stored record, so per-worker values stay internally consistent; per-repetition worker ids are
    different processes and are never merged. With an odd number of repetitions this is exactly the median
    repetition; with an even number no repetition has the median time and the closest one is used.
    """
    valid = [r for r in records if is_number(r.get("execution_time"))]
    if not valid:
        return (records[0], 0) if records else (None, None)
    target = _median([r["execution_time"] for r in valid])
    pick = min(valid, key=lambda r: (abs(r["execution_time"] - target), r["execution_time"]))
    return pick, next(i for i, r in enumerate(records) if r is pick)


def _median(values):
    return RM.median(values)


# ====================================================================== worker-level data
@dataclass
class WorkerRow:
    key: str
    label: str
    utilization: float
    busy: float = None
    tasks: int = None                      # tasks this worker executed (None = not stored)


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
        data.reason = "the engine did not record per-worker utilization for this run (none is stored)"
        _imbalance_without_workers(data, rec, mode)
        return data

    counts = (rec.get("extra") or {}).get("worker_task_counts")
    counts = counts if isinstance(counts, dict) else {}
    rows, dropped = [], 0
    for key, value in util.items():
        if is_number(value) and 0.0 <= value <= 1.0 + UTIL_TOL:
            b = busy.get(key)
            n = counts.get(key)
            rows.append(WorkerRow(str(key), worker_label(key), min(1.0, float(value)),
                                  float(b) if is_number(b) and b >= 0 else None,
                                  int(n) if is_number(n) and n >= 0 else None))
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

    attributed = [r.tasks for r in data.rows if r.tasks is not None]
    done = rec.get("completed_tasks")
    if attributed and len(attributed) == len(data.rows) and is_number(done) and sum(attributed) != done:
        data.notes.append(f"per-worker task counts add up to {sum(attributed)} but the repetition completed "
                          f"{int(done)} task(s); counts are shown as stored")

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
def _fault_summary_of(exp):
    """The stored ``fault_summary``; for older files it is counted from the events; None = nothing to report."""
    stored = exp.get("fault_summary")
    if isinstance(stored, dict):
        return stored
    events = exp.get("fault_events") or []
    if not events:
        return None
    try:
        from experiment_manager import fault_summary as _fs
        return _fs.summarize_events(events)
    except Exception:       # noqa: BLE001  (report must never fail because of this optional summary)
        return None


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
    timing_includes_startup: bool = False   # execution time contains pool creation/shutdown (not reported separately)
    memory_increase_mb: float = None        # highest (peak - baseline) over the repetitions
    cpu_cores: float = None                 # median cores_used (cpu seconds / monitored seconds); None if unreliable
    cpu_note: str = ""                      # why CPU values are N/A
    tasks_per_rep: int = None               # median completed tasks of ONE repetition
    failed_per_rep: int = None              # highest failed-task count of one repetition
    legacy: bool = False                    # stored before per-task / per-worker measurement existed
    fault_summary: dict = None              # Phase 3: totals over ALL repetitions (retries, recoveries, ...); None = N/A
    events_truncated: int = 0               # fault events the manager cut off (cap per experiment)

    @property
    def is_sequential(self):
        return self.mode == "sequential"


LEGACY_NOTE = ("stored by an older version of the software, before per-task and per-worker measurement existed; "
               "it was never measured for this experiment (re-run the experiment to collect it)")


def _is_legacy(records):
    """True when no record carries the measurement-schema marker (``performance.adapters.MEASUREMENT_SCHEMA``)."""
    return bool(records) and not any((r.get("extra") or {}).get("measurement_schema") for r in records)


def _startup_inside_execution(records, mode, record_engine):
    """The engine times pool creation / shutdown together with the work (graph multiprocessing)."""
    if mode != "multiprocessing" or not str(record_engine).startswith("graph_"):
        return False
    flags = [(r.get("extra") or {}).get("startup_included_in_execution") for r in records]
    return True if any(flags) else all(r.get("startup_time") is None for r in records)


def _startup(records, mode, record_engine):
    """Return startup time using the correct aggregation for each execution model."""
    values = [r.get("startup_time") for r in records]
    values = RM.finite(values)

    if mode == "sequential":
        return None, "not applicable (sequential)"

    if not values:
        if _is_legacy(records):
            return None, LEGACY_NOTE
        if str(record_engine).startswith("graph_") and mode == "multiprocessing":
            return None, "the graph multiprocessing engine creates its pool inside the timed region and does not report it"
        return None, "not stored in the experiment record"

    # Dask reuses the same cluster across repetitions.
    # Only the first repetition includes cluster startup.
    if record_engine == "kmeans" and mode == "distributed":
        return float(sum(values)), ""

    return _median(values), ""


def _overhead(records, mode, record_engine):
    """(overhead seconds, fraction, note). The stored value is an ESTIMATE (engine docs): wall/compute time minus
    sum(task times)/workers, so it also contains idle waiting and imbalance; it is not a network measurement."""
    if mode == "sequential":
        return None, None, "not applicable (sequential: no inter-process communication)"
    value = _median([r.get("communication_overhead") for r in records])
    if value is None:
        return None, None, "not stored in the experiment record"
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


def cpu_reliability(recs, exec_median):
    """(reliable, reason). CPU percentages of very short runs are counter / window artefacts, not measurements."""
    if exec_median is None:
        return True, ""
    if exec_median < CPU_MIN_EXEC_S:
        return False, (f"run too short ({f_seconds(exec_median)}): CPU time is counted in steps of about 16 ms and "
                       f"the monitored window is longer than the run, so the stored CPU values are not meaningful "
                       f"(shown only for runs of at least {CPU_MIN_EXEC_S * 1000:.0f} ms)")
    ratios = []
    for r in recs:
        secs, cores, ex = r.get("cpu_seconds"), r.get("cores_used"), r.get("execution_time")
        if is_number(secs) and is_number(cores) and is_number(ex) and cores > 0 and ex > 0:
            ratios.append(secs / cores / ex)
    ratio = _median(ratios)
    if ratio is not None and ratio > CPU_MAX_WINDOW_RATIO:
        return False, (f"the monitored window was {ratio:.1f}x longer than the execution time, so the stored CPU "
                       f"values do not describe the timed phase")
    return True, ""


def _workers_with_provenance(recs, n_workers, mode, legacy):
    """``analyse_workers`` plus the honest reason when the record simply predates worker measurement."""
    data = analyse_workers(recs, n_workers, mode)
    if legacy and mode != "sequential" and not data.available:
        data.reason = LEGACY_NOTE
        if data.imbalance is None and data.imbalance_status == "unavailable":
            data.imbalance_reason = LEGACY_NOTE
    return data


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
    legacy = _is_legacy(recs)
    in_exec = _startup_inside_execution(recs, mode, record_engine)
    overhead, fraction, overhead_note = _overhead(recs, mode, record_engine)
    if legacy and mode != "sequential" and overhead is None:
        overhead_note = LEGACY_NOTE
    stats, times = _task_stats(recs)
    cpu_ok, cpu_note = cpu_reliability(recs, _median(execs))
    scheds = [r.get("scheduling") for r in recs if r.get("scheduling") not in (None, "", "-")]
    increases = RM.finite([r.get("memory_increase_mb") for r in recs])
    failed_each = RM.finite([r.get("failed_tasks") for r in recs])
    exp_id = exp.get("id") or ""
    return ExperimentRow(
        id=exp_id, short_id=short_id(exp_id), name=exp.get("name") or exp_id, created_at=exp.get("created_at") or "",
        status=exp.get("status") or "unknown", error=exp.get("error"), engine_key=engine_key,
        record_engine=record_engine, engine_label=engine_display(record_engine, engines),
        mode=mode, n_workers=int(n_workers) if n_workers is not None else None,
        data_size=cfg.get("data_size") if is_number(cfg.get("data_size")) else None,
        scheduling=(scheds[0] if scheds else None), chunk_configured=cfg.get("chunk_size"),
        chunk_resolved=int(chunks[0]) if chunks else None, reps_configured=cfg.get("repetitions") or 1,
        reps_recorded=len(recs), wall_time=RM.clean(exp.get("wall_time")),
        exec_median=_median(execs), exec_min=min(execs, default=None), exec_max=max(execs, default=None),
        startup_median=startup, startup_note=startup_note,
        peak_memory_mb=max(peaks) if peaks else None,
        cpu_avg=_median([r.get("avg_cpu_percent") for r in recs]) if cpu_ok else None,
        cpu_peak=(max(peak_cpu) if peak_cpu else None) if cpu_ok else None, cpu_basis=cpu_basis(record_engine),
        completed_tasks=RM._sum_or_none([r.get("completed_tasks") for r in recs]),
        failed_tasks=RM._sum_or_none([r.get("failed_tasks") for r in recs]),
        n_tasks=RM._sum_or_none([r.get("n_tasks") for r in recs]),
        overhead=overhead, overhead_fraction=fraction, overhead_note=overhead_note,
        task_stats=stats, task_times=times, workers=_workers_with_provenance(recs, n_workers, mode, legacy),
        fault_events=list(exp.get("fault_events") or []),
        fault_injected=any(r.get("fault_injected") for r in recs),
        timing_includes_startup=in_exec, legacy=legacy and mode != "sequential",
        memory_increase_mb=max(increases) if increases else None,
        cpu_cores=_median([r.get("cores_used") for r in recs]) if cpu_ok else None, cpu_note=cpu_note,
        tasks_per_rep=(int(_median([r.get("completed_tasks") for r in recs]))
                       if _median([r.get("completed_tasks") for r in recs]) is not None else None),
        failed_per_rep=int(max(failed_each)) if failed_each else None,
        fault_summary=_fault_summary_of(exp), events_truncated=int(exp.get("events_truncated") or 0))


# ====================================================================== comparison groups with baseline provenance
@dataclass
class ReportRow:
    """One configuration row of the analysis DataFrame plus the provenance of its baseline."""
    data: dict                    # COMPARISON_FIELDS values (None = unavailable)
    role: str                     # "baseline" | "compared" | "no_baseline"
    baseline_time: float = None   # T_seq actually used for this row (carried, never reconstructed)
    baseline_match: str = ""      # "same chunk size" | "same configuration (no chunking)" | "fastest sequential run (...)"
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


def _is_chunk(value):
    return is_number(value)


def _pick_baseline(row, seq_rows):
    """(sequential row, description) for a parallel row. Same rule as ``analysis.build_comparison``: the sequential
    run with the same chunk size, else the fastest sequential run of the engine and data size (several candidates:
    the fastest). Sequential runs of the graph / K-Means engines are not chunked, so for them the fallback is the
    normal case and is described as such instead of as a chunk-size mismatch."""
    if not seq_rows:
        return None, ""
    exact = [s for s in seq_rows if s["chunk_size"] == row["chunk_size"]]
    if exact:
        label = "same chunk size" if _is_chunk(row["chunk_size"]) else "same configuration (no chunking)"
        return min(exact, key=lambda s: s["execution_time"]), label
    best = min(seq_rows, key=lambda s: s["execution_time"])
    if not any(_is_chunk(s["chunk_size"]) for s in seq_rows):
        return best, "fastest sequential run (sequential runs are not chunked)"
    return best, "fastest sequential run (different chunk size)"


_SIZE_UNITS = {"monte_carlo": "simulations", "kmeans": "points", "fault_tolerance": "tasks"}


def _group_label(group, engines):
    """'Graph Analytics - Degree centrality . 5,000 nodes' (catalogue names when available)."""
    info = engines.get(group.engine) or engines.get("graph" if str(group.engine).startswith("graph_") else "")
    unit = info.size_label.lower() if info else ("nodes" if str(group.engine).startswith("graph_")
                                                   else _SIZE_UNITS.get(group.engine, "items"))
    if unit.startswith("number of "):          # catalogue label "Number of nodes" -> "50,000 nodes"
        unit = unit[len("number of "):]
    return f"{engine_display(group.engine, engines)} \u00b7 {group.data_size:,} {unit}"


def comparison_rows(experiments):
    """One comparison row per stored experiment (never pooled across experiments) plus a combined DataFrame.

    ``analysis.build_comparison`` summarises the repetitions of ONE experiment (median, min, max). Its own pooling
    by configuration is not used across experiments: two experiments with the same configuration would be merged
    into one row whose median belongs to neither.
    """
    rows, frames, offset = [], [], 0
    for exp in experiments:
        if not isinstance(exp, dict):
            continue
        recs = [r for r in (exp.get("records") or []) if isinstance(r, dict)]
        if not recs:
            continue
        df = analysis.build_comparison(_comparison_input(recs))
        if df is None or not len(df):
            continue
        exp_id = exp.get("id") or ""
        frames.append(df.assign(experiment_id=exp_id))
        for i, rec in enumerate(df.to_dict("records")):
            row = {k: RM.clean(rec.get(k)) for k in RM.COMPARISON_FIELDS}
            row.update(n_workers=int(rec["n_workers"]), data_size=int(rec["data_size"]), experiment_id=exp_id,
                       short_id=short_id(exp_id), created_at=exp.get("created_at") or "", _df_index=offset + i)
            rows.append(row)
        offset += len(df)
    combined = pd.concat(frames, ignore_index=True) if frames else None
    return rows, combined


def build_groups(rows, engines):
    """Group the per-experiment rows by (engine, data size) and attach speedup, efficiency and the baseline used."""
    engines = engines or {}
    by_key = {}
    for row in rows:
        by_key.setdefault((row["engine"], row["data_size"]), []).append(row)
    groups = []
    for (engine, size), grows in by_key.items():
        grows.sort(key=lambda r: (RM.MODE_ORDER.get(r["mode"], 9), r["n_workers"], r["created_at"], r["experiment_id"]))
        seq_rows = [r for r in grows if r["mode"] == "sequential"]
        out = []
        for r in grows:
            if r["mode"] == "sequential":
                r.update(speedup=None, efficiency=None, serial_fraction=None)
                out.append(ReportRow(r, "baseline"))
                continue
            base, match = _pick_baseline(r, seq_rows)
            s = safe_speedup(base["execution_time"], r["execution_time"]) if base else float("nan")
            if base is None or not math.isfinite(s):
                r.update(speedup=None, efficiency=None, serial_fraction=None)
                reason = ("no sequential run of the same engine and data size is part of this report"
                          if not seq_rows else "speedup could not be computed (invalid time)")
                out.append(ReportRow(r, "no_baseline", reason=reason))
                continue
            eff = safe_efficiency(base["execution_time"], r["execution_time"], r["n_workers"])
            r.update(speedup=s, efficiency=eff if math.isfinite(eff) else None,
                     serial_fraction=karp_flatt(s, r["n_workers"]) if r["n_workers"] > 1 and s > 0 else None)
            out.append(ReportRow(r, "compared", base["execution_time"], match))
        view = RM.ComparisonGroup(engine, size, "", [x.data for x in out],
                                  has_sequential=bool(seq_rows), has_parallel=any(r["mode"] != "sequential" for r in grows))
        view.label = _group_label(view, engines)
        groups.append(ReportGroup(engine, size, view.label, out, view, view.has_speedup))
    groups.sort(key=lambda x: (x.label, x.data_size))
    return groups


def excluded_records(experiments, short_ids=None):
    """[(short exp id, repetition, reason)] for every record ``analysis.is_clean`` rejects.
    ``short_ids`` = optional {full id: unique short id} of the report (see ``unique_short_ids``)."""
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
            out.append(((short_ids or {}).get(exp.get("id")) or short_id(exp.get("id")), i, reason))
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
    sids = unique_short_ids(r.id for r in rows)
    for r in rows:
        r.short_id = sids.get(r.id, r.short_id)

    comparison, df = comparison_rows([e for e in experiments if isinstance(e, dict)])
    for c in comparison:
        c["short_id"] = sids.get(c.get("experiment_id"), c.get("short_id"))
    groups = build_groups(comparison, engines) if comparison else []
    if df is not None:                          # the DataFrame carries the same speedup values as the report rows
        for r in comparison:
            for col in ("speedup", "efficiency", "serial_fraction"):
                df.loc[r["_df_index"], col] = float("nan") if r.get(col) is None else r[col]

    counts = {}
    for r in rows:
        counts[r.status] = counts.get(r.status, 0) + 1
    dates = sorted({r.created_at[:10] for r in rows if r.created_at})

    notes = []
    if len(dates) > 1:
        notes.append(f"The experiments were created on different dates ({dates[0]} to {dates[-1]}). "
                     "Baselines are matched only by engine, data size and chunk size; the comparison does not "
                     "verify that the runs used the same machine or load.")
    if any(r.timing_includes_startup for r in rows):
        notes.append("Graph multiprocessing: the timed phase includes creating and closing the worker pool (the engine "
                     "times it together with the work), so its speedup is end-to-end, not a compute-only speedup.")
    legacy = [r.short_id for r in rows if r.legacy and r.reps_recorded and (not r.task_stats or not r.workers.available)]
    if legacy:
        notes.append("Stored before per-task and per-worker measurement existed (these values were never measured, "
                     f"so they are N/A; re-run to collect them): {', '.join(legacy)}.")

    return ReportModel(
        generated_at=generated_at or datetime.now(), experiments=rows, groups=groups,
        excluded=excluded_records(experiments, sids), notes=notes, status_counts=counts,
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
    tone: str = "ok"            # "ok" | "warn" (a real value that needs a caveat, e.g. a slowdown) | "na"


def _e2e_kpi_suffix(model, report_row):
    e = end_to_end(model, report_row)
    if not e:
        return ""
    return f"; compute phase only. End-to-end incl. start-up: {e['speedup']:.2f}\u00d7"


def end_to_end(model, report_row):
    """End-to-end figures for a compared row whose pool / cluster start-up is recorded as a SEPARATE phase.

    Returns ``{"startup", "time", "speedup"}`` or ``None`` (start-up not recorded, already inside the execution time,
    or no valid baseline). Only stored values are combined: time = median start-up + median execution time,
    speedup = the baseline time already used for this row / that time. The compute-phase speedup is untouched."""
    d = report_row.data
    if report_row.role != "compared" or not report_row.baseline_time:
        return None
    exp = next((r for r in model.experiments if r.id == d.get("experiment_id")), None)
    if exp is None or exp.startup_median is None or exp.timing_includes_startup or not d.get("execution_time"):
        return None
    total = exp.startup_median + d["execution_time"]
    if not (total > 0 and math.isfinite(total)):
        return None
    return {"startup": exp.startup_median, "time": total, "speedup": report_row.baseline_time / total}


def headline_kpis(model):
    """Four tiles, every one a plain fact of the stored data (or an explicit N/A with the reason)."""
    exps = model.experiments
    done = model.status_counts.get("completed", 0)
    others = len(exps) - done
    kpis = [Kpi("Experiments", str(len(exps)),
                f"{done} completed" + (f", {others} not clean" if others else ""))]

    compared = [(g, r) for g in model.groups for r in g.rows if r.role == "compared"]
    gains = [(g, r) for g, r in compared if r.data["speedup"] >= 1.0]
    if gains:
        g, best = max(gains, key=lambda x: x[1].data["speedup"])
        d = best.data
        kpis.append(Kpi("Best speedup", f"{d['speedup']:.2f}\u00d7",
                        f"{RM.config_label(d['mode'], d['n_workers'], None, None, False, False)}, "
                        f"efficiency {f_pct(d['efficiency'], ratio=True)}" + _e2e_kpi_suffix(model, best)))
    elif compared:
        g, near = max(compared, key=lambda x: x[1].data["speedup"])
        d = near.data
        cfg = RM.config_label(d["mode"], d["n_workers"], None, None, False, False)
        # The tile shows the same measured number as the comparison table; the caveat says it is a slowdown.
        kpis.append(Kpi("Best speedup", f"{d['speedup']:.2f}\u00d7",
                        f"below 1\u00d7: no parallel run beat sequential; {cfg} was {f_slower(d['speedup'])}\u00d7 slower",
                        tone="warn"))
    else:
        why = ("no sequential baseline in this report" if any(r.role == "no_baseline" for g in model.groups
                                                             for r in g.rows) else "no parallel run to compare")
        kpis.append(Kpi("Best speedup", NA, why, available=False, tone="na"))

    mem = [(r.peak_memory_mb, r) for r in exps if r.peak_memory_mb is not None]
    if mem:
        value, row = max(mem, key=lambda x: x[0])
        cfg = RM.config_label(row.mode, row.n_workers, None, None, False, False)
        grow = f", +{f_mb(row.memory_increase_mb)} over start" if row.memory_increase_mb is not None else ""
        kpis.append(Kpi("Highest peak memory", f_mb(value), f"{row.engine_label}, {cfg}{grow}"))
    else:
        kpis.append(Kpi("Highest peak memory", NA, "not recorded", available=False, tone="na"))

    reps = sum(r.reps_recorded for r in exps)
    failed = RM._sum_or_none([r.failed_tasks for r in exps])
    if reps:
        kpis.append(Kpi("Repetitions recorded", f_int(reps),
                        f"{f_int(failed, '0')} failed task(s); task counts are per repetition"))
    else:
        kpis.append(Kpi("Repetitions recorded", NA, "none recorded", available=False, tone="na"))
    return kpis


# cell states: "yes" stored | "na" does not apply | "missing" not stored | "incl" | "short" (see coverage_row)
COVERAGE_COLUMNS = ("Time", "Start-up", "CPU", "Memory", "Task times", "Worker data", "Overhead")


def coverage_row(r):
    """[(column, state)] for one experiment: which measurements exist, so every N/A in the report is visible at once.

    States: yes | na (does not apply) | missing (not stored) | incl (start-up is part of the execution time) |
    short (run too short for the CPU timer).
    """
    seq = r.is_sequential
    startup = "na" if seq else ("incl" if r.timing_includes_startup else
                                ("yes" if r.startup_median is not None else "missing"))
    cpu = "yes" if r.cpu_avg is not None else ("short" if r.cpu_note else "missing")
    workers = "yes" if r.workers.available else ("na" if seq else "missing")
    return [("Time", "yes" if r.exec_median is not None else "missing"),
            ("Start-up", startup), ("CPU", cpu),
            ("Memory", "yes" if r.peak_memory_mb is not None else "missing"),
            ("Task times", "yes" if r.task_stats else "missing"),
            ("Worker data", workers),
            ("Overhead", "na" if seq else ("yes" if r.overhead is not None else "missing"))]


def time_breakdown_rows(model):
    """Experiments whose stored overhead lets the compute phase be split into task work and overhead.

    (row, startup or None, work, overhead, startup_inside). ``work`` = everything in the timed phase that is neither
    start-up nor estimated overhead (task work plus driver-side prep / merge); rows where that would be negative
    (inconsistent data) are left out rather than clamped. When the engine times pool start-up together with the work
    (``startup_inside`` True, graph multiprocessing) the start-up is a part of the execution time and is subtracted
    from ``work``; otherwise it is a separate phase in front of it.
    """
    out = []
    for r in model.experiments:
        if r.is_sequential or r.overhead is None or r.exec_median is None:
            continue
        inside = bool(r.timing_includes_startup and r.startup_median is not None)
        work = r.exec_median - r.overhead - (r.startup_median if inside else 0.0)
        if work < 0 or r.overhead < 0:
            continue
        out.append((r, r.startup_median, work, r.overhead, inside))
    return out


def worker_scaling(model, min_points=3):
    """Speedup against the number of workers, per workload, ONLY where it can honestly be called scalability.

    Returns ``(charts, notes)``. A chart needs at least ``min_points`` distinct worker counts in one workload (the
    sequential baseline counts as 1 worker): two experiments (sequential + one parallel run) give two points, which
    is a comparison, not a scaling curve. ``charts`` = [{label, series: {mode: [(workers, speedup)]}, max_workers}];
    ``notes`` = one sentence per workload that does not qualify, saying how many worker counts it has.
    """
    charts, notes = [], []
    for g in model.groups:
        compared = [r for r in g.rows if r.role == "compared"]
        if not compared:
            continue
        has_base = any(r.role == "baseline" for r in g.rows)
        series, per_mode = {}, {}
        for mode in ("multiprocessing", "distributed"):
            best = {}
            for r in compared:
                if r.data["mode"] == mode:
                    w = int(r.data["n_workers"])
                    best[w] = max(best.get(w, 0.0), r.data["speedup"])
            # distinct worker counts of THIS mode; the sequential baseline (1 worker, speedup 1 by definition)
            # counts as one point because it is drawn as the curve's start
            counts = sorted(set(best) | ({1} if has_base and best else set()))
            per_mode[mode] = counts
            if best and has_base and len(counts) >= min_points:
                series[mode] = [(1, 1.0)] + sorted((w, v) for w, v in best.items() if w != 1)
        if series:
            charts.append({"label": g.label, "series": series,
                           "max_workers": max(w for pts in series.values() for w, _ in pts)})
        else:
            seen = "; ".join(f"{m}: {', '.join(map(str, c))}" for m, c in per_mode.items() if c) or "none"
            notes.append(f"{g.label}: no single execution mode has {min_points} distinct worker counts "
                         f"(worker counts per mode, incl. the 1-worker baseline: {seen}); "
                         "no scalability curve is drawn.")
    return charts, notes


# Which measurements each engine records in the CURRENT code (verified by running every engine in every mode, see
# the project's handover notes). "yes" = recorded, "in time" = start-up is part of the execution time,
# "est." = the engine's own estimate, "no" = the engine does not record it, "-" = not applicable.
SUPPORT_COLUMNS = ("Start-up", "Task times", "Worker data", "Overhead", "CPU / memory")
SUPPORT_MATRIX = (
    ("Graph Analytics \u00b7 sequential", ("-", "-", "-", "-", "yes")),
    ("Graph Analytics \u00b7 multiprocessing", ("in time", "yes", "yes", "est.", "yes")),
    ("Graph Analytics \u00b7 Dask", ("yes", "yes", "yes", "est.", "yes")),
    ("K-Means \u00b7 sequential", ("-", "-", "-", "-", "yes")),
    ("K-Means \u00b7 multiprocessing / Dask", ("yes", "yes", "yes", "est.", "yes")),
    ("Monte Carlo \u00b7 all modes", ("yes", "yes", "yes", "est.", "yes (CPU system-wide)")),
    ("Fault Tolerance demo \u00b7 Dask", ("yes", "yes", "yes", "no", "no")),
)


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


def f_slower(speedup, na=NA):
    """'x slower' factor for a speedup below 1: one decimal under 10 (0.395 -> '2.5'), integer from 10 up.
    Returned without the multiplication sign; callers append it."""
    if not is_number(speedup) or speedup <= 0:
        return na
    factor = 1.0 / speedup
    return f"{factor:.1f}" if round(factor, 1) < 10 else f"{factor:.0f}"


def f_seconds_range(low, high, na=NA):
    """'min \u2013 max' with ONE unit for both ends, so '5.41 ms \u2013 0.020 s' cannot occur.
    Milliseconds when the larger end is below 1 s, seconds otherwise. Falls back to the single-value
    formatter when either end is missing."""
    if not (is_number(low) and is_number(high)):
        return f"{f_seconds(low, na)} \u2013 {f_seconds(high, na)}"
    lo, hi = sorted((low, high))
    if hi < 1.0:
        def ms(v):
            v *= 1000
            return f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
        return f"{ms(lo)} \u2013 {ms(hi)} ms"
    digits = 1 if hi >= 100 else 3
    return f"{lo:.{digits}f} \u2013 {hi:.{digits}f} s"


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