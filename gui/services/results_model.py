"""Data shaping for the Results screen. No Tk in here, so everything is unit-testable without a display.

Honesty rules (see gui/GUI_INTEGRATION_GUIDE.md):

* Every number comes from a stored experiment (``results/experiments/<id>.json``) or from
  ``performance.analysis.build_comparison`` (reached through ``adapter.compare``). Speedup, efficiency and
  the serial fraction are NEVER computed here: if the analysis module returns NaN (no sequential baseline,
  partial / failed / fault-injected run) the value stays ``None`` and the screen shows "n/a".
* Across repetitions, times and ratios are summarised with the MEDIAN, exactly like the analysis module, so
  the Details numbers match the Comparison table. Memory is the highest peak seen, task counters are totals.
* A metric the engine did not record is ``None`` (never 0).
"""

import math
from dataclasses import dataclass, field

from .formatting import describe_fault_event, is_number  # noqa: F401  (describe_fault_event re-exported)

MODE_ORDER = {"sequential": 0, "multiprocessing": 1, "distributed": 2}
MODE_SHORT = {"sequential": "seq", "multiprocessing": "mp", "distributed": "dask"}
STATUS_FILTERS = (("All statuses", None), ("Completed", "completed"), ("Partial", "partial"),
                  ("Failed", "failed"), ("Stopped", "cancelled"))
SCOPE_SESSION, SCOPE_ALL, SCOPE_SELECTED = "session", "all", "selected"
SCOPE_LABELS = {SCOPE_SESSION: "This session", SCOPE_ALL: "All saved experiments",
                SCOPE_SELECTED: "Selected in History"}


# ====================================================================== tiny numeric helpers
def finite(values):
    return [float(v) for v in values if is_number(v)]


def median(values):
    vals = sorted(finite(values))
    if not vals:
        return None
    mid = len(vals) // 2
    return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2


def mean(values):
    vals = finite(values)
    return sum(vals) / len(vals) if vals else None


def stdev(values):
    vals = finite(values)
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def clean(value):
    """NaN / inf -> None so the formatters show 'n/a'."""
    return float(value) if is_number(value) else (None if isinstance(value, float) else value)


# ====================================================================== labels
def engine_label(engine_key, algorithm, engines):
    """'Graph Analytics - PageRank' from catalogue entries (``engines`` = {key: EngineInfo})."""
    info = engines.get(engine_key)
    if info is None:
        return f"{engine_key} / {algorithm}" if algorithm else str(engine_key)
    names = dict(info.algorithms)
    if algorithm and algorithm in names:
        return f"{info.label} \u00b7 {names[algorithm]}"
    return info.label


def record_engine_label(record_engine, engines):
    """Labels the ENGINE field of a run record (graph records are named ``graph_<algorithm>``)."""
    if record_engine in engines:
        return engines[record_engine].label
    if isinstance(record_engine, str) and record_engine.startswith("graph_") and "graph" in engines:
        return engine_label("graph", record_engine[len("graph_"):], engines)
    return str(record_engine)


def config_label(mode, n_workers, scheduling=None, chunk=None, show_sched=False, show_chunk=False,
                 with_workers=True):
    """'Multiprocessing x4 (static, chunk 10,000)' -- compact description of one configuration."""
    name = {"sequential": "Sequential", "multiprocessing": "Multiprocessing",
            "distributed": "Distributed"}.get(mode, str(mode))
    text = name if (mode == "sequential" or not with_workers or not is_number(n_workers)) \
        else f"{name} \u00d7{int(n_workers)}"
    extras = []
    if show_sched and scheduling not in (None, "-"):
        extras.append(str(scheduling))
    if show_chunk and chunk not in (None, "-"):
        extras.append(f"chunk {int(chunk):,}" if is_number(chunk) else f"chunk {chunk}")
    return text + (f" ({', '.join(extras)})" if extras else "")


def short_config_label(mode, n_workers, scheduling=None, chunk=None, show_sched=False, show_chunk=False):
    """Axis-friendly label: 'seq', 'mp x4', 'dask x4 static'."""
    base = MODE_SHORT.get(mode, str(mode))
    text = base if mode == "sequential" else (f"{base} \u00d7{int(n_workers)}" if is_number(n_workers) else base)
    if show_sched and scheduling not in (None, "-"):
        text += f" {scheduling}"
    if show_chunk and chunk not in (None, "-") and is_number(chunk):
        text += f" c{int(chunk):,}"
    return text


def short_date(iso):
    return str(iso or "").replace("T", " ")[:16]


# ====================================================================== history
def history_engine_key(row):
    return str(row.get("engine") or "").split("/")[0]


def filter_history(rows, engine_key=None, status=None, text=""):
    """Filter the rows of ``controller.get_history()`` (all filters optional)."""
    needle = (text or "").strip().lower()
    out = []
    for row in rows:
        if engine_key and history_engine_key(row) != engine_key:
            continue
        if status and row.get("status") != status:
            continue
        if needle and needle not in " ".join(str(row.get(k) or "") for k in ("id", "name", "engine", "mode")).lower():
            continue
        out.append(row)
    return out


def scope_ids(scope, history_rows, session_ids, selected_ids):
    """Experiment ids a comparison covers. Ids that no longer exist on disk are dropped."""
    existing = [r["id"] for r in history_rows]
    if scope == SCOPE_SESSION:
        wanted = list(session_ids)
    elif scope == SCOPE_SELECTED:
        wanted = list(selected_ids)
    else:
        wanted = existing
    have = set(existing)
    return [i for i in wanted if i in have]


# ====================================================================== one experiment
@dataclass
class ExperimentSummary:
    id: str
    name: str = ""
    created_at: str = ""
    status: str = ""
    error: str = None
    wall_time: float = None
    # ---- configuration
    engine_key: str = ""
    algorithm: str = None
    mode: str = ""
    data_size: int = None
    n_workers: int = None
    chunk_size: int = None           # as configured (None = engine default)
    resolved_chunk_size: int = None  # what the engine actually used (from the records)
    scheduling: str = None
    repetitions: int = 1
    seed: int = None
    params: dict = field(default_factory=dict)
    # ---- measured (None = not recorded)
    n_records: int = 0
    exec_median: float = None
    exec_min: float = None
    exec_max: float = None
    exec_std: float = None
    startup_median: float = None
    total_median: float = None
    peak_memory_mb: float = None
    avg_cpu_percent: float = None
    peak_cpu_percent: float = None
    completed_tasks: int = None
    failed_tasks: int = None
    n_tasks: int = None
    communication_overhead: float = None
    overhead_fraction: float = None
    load_imbalance: float = None
    fault_injected: bool = False
    fault_events: list = field(default_factory=list)

    @property
    def sequential(self):
        return self.mode == "sequential"

    @property
    def has_records(self):
        return self.n_records > 0


def _sum_or_none(values):
    vals = finite(values)
    return int(sum(vals)) if vals else None


def summarize_experiment(exp):
    """Aggregate a stored experiment dict (``controller.get_result``) into an :class:`ExperimentSummary`."""
    cfg = exp.get("config") or {}
    recs = exp.get("records") or []
    execs = [r.get("execution_time") for r in recs]

    def col(name):
        return [r.get(name) for r in recs]

    chunks = [c for c in col("chunk_size") if is_number(c)]
    peaks = finite(col("peak_memory_mb"))
    return ExperimentSummary(
        id=exp.get("id", ""), name=exp.get("name") or exp.get("id", ""), created_at=exp.get("created_at") or "",
        status=exp.get("status") or "", error=exp.get("error"), wall_time=clean(exp.get("wall_time")),
        engine_key=cfg.get("engine") or "", algorithm=cfg.get("algorithm"), mode=cfg.get("mode") or "",
        data_size=cfg.get("data_size"), n_workers=cfg.get("n_workers"), chunk_size=cfg.get("chunk_size"),
        resolved_chunk_size=int(chunks[0]) if chunks else None, scheduling=cfg.get("scheduling"),
        repetitions=cfg.get("repetitions") or 1, seed=cfg.get("seed"), params=dict(cfg.get("params") or {}),
        n_records=len(recs),
        exec_median=median(execs), exec_min=min(finite(execs), default=None),
        exec_max=max(finite(execs), default=None), exec_std=stdev(execs),
        startup_median=median(col("startup_time")), total_median=median(col("total_time")),
        peak_memory_mb=max(peaks) if peaks else None, avg_cpu_percent=median(col("avg_cpu_percent")),
        peak_cpu_percent=max(finite(col("peak_cpu_percent")), default=None),
        completed_tasks=_sum_or_none(col("completed_tasks")), failed_tasks=_sum_or_none(col("failed_tasks")),
        n_tasks=_sum_or_none(col("n_tasks")),
        communication_overhead=median(col("communication_overhead")),
        overhead_fraction=median(col("overhead_fraction")), load_imbalance=median(col("load_imbalance")),
        fault_injected=any(r.get("fault_injected") for r in recs),
        fault_events=list(exp.get("fault_events") or []))


def repetition_series(exp):
    """One entry per stored repetition: ``{rep, execution_time, startup_time}`` (startup may be None)."""
    return [{"rep": i, "execution_time": clean(r.get("execution_time")), "startup_time": clean(r.get("startup_time"))}
            for i, r in enumerate(exp.get("records") or [], 1)]


def task_time_values(exp):
    """Every recorded task duration of every repetition (seconds); empty if the engine recorded none."""
    out = []
    for r in exp.get("records") or []:
        out.extend(finite(r.get("task_times") or []))
    return out


def worker_utilization(exp):
    """``{worker: mean utilisation 0..1 over the repetitions}``; empty if the engine recorded none."""
    acc = {}
    for r in exp.get("records") or []:
        for worker, value in (r.get("worker_utilization") or {}).items():
            if is_number(value):
                acc.setdefault(str(worker), []).append(float(value))
    return {w: sum(v) / len(v) for w, v in sorted(acc.items())}


def record_rows(exp):
    """Per-repetition rows for the Details table (raw values, formatted by the screen)."""
    rows = []
    for i, r in enumerate(exp.get("records") or [], 1):
        rows.append({"rep": i, "mode": r.get("mode"), "n_workers": r.get("n_workers"),
                     "chunk_size": r.get("chunk_size"), "n_tasks": r.get("n_tasks"),
                     "execution_time": clean(r.get("execution_time")), "startup_time": clean(r.get("startup_time")),
                     "peak_memory_mb": clean(r.get("peak_memory_mb")),
                     "avg_cpu_percent": clean(r.get("avg_cpu_percent")), "status": r.get("status"),
                     "failed_tasks": r.get("failed_tasks")})
    return rows


# ====================================================================== comparison
@dataclass
class ComparisonGroup:
    engine: str                    # record engine, e.g. "monte_carlo" or "graph_pagerank"
    data_size: int
    label: str
    rows: list                     # dicts (see COMPARISON_FIELDS); NaN already turned into None
    has_sequential: bool = False
    has_parallel: bool = False

    @property
    def key(self):
        return (self.engine, self.data_size)

    @property
    def has_speedup(self):
        return any(r["speedup"] is not None for r in self.rows if r["mode"] != "sequential")

    def speedup_unavailable_reason(self):
        if not self.has_parallel:
            return "No parallel run in this group: speedup compares a parallel run with a sequential one."
        if not self.has_sequential:
            return ("No sequential run of the same engine and data size in the compared experiments, so there "
                    "is no baseline: speedup and efficiency are not available.")
        return "Speedup could not be computed for this group."


@dataclass
class ComparisonView:
    groups: list = field(default_factory=list)
    excluded: int = 0              # records the analysis rejected (partial / failed / fault-injected ...)
    n_experiments: int = 0
    scope: str = SCOPE_ALL
    ids: list = field(default_factory=list)       # experiment ids that were compared
    lookup: dict = field(default_factory=dict)
    error: str = None

    @property
    def n_rows(self):
        return sum(len(g.rows) for g in self.groups)

    def group(self, key):
        return next((g for g in self.groups if g.key == key), None)

    def row_for(self, summary_or_record_key):
        return self.lookup.get(summary_or_record_key)


COMPARISON_FIELDS = ("engine", "mode", "scheduling", "n_workers", "data_size", "chunk_size", "execution_time",
                     "execution_time_std", "execution_time_min", "execution_time_max", "repetitions", "speedup",
                     "efficiency", "serial_fraction", "startup_time", "peak_memory_mb", "avg_cpu_percent",
                     "overhead_fraction", "communication_overhead", "load_imbalance")


def lookup_key(engine, mode, scheduling, n_workers, data_size, chunk_size):
    """Key identifying one configuration row of the comparison (same fields as analysis.KEY)."""
    return (engine, mode, scheduling if scheduling not in (None, "") else "-", int(n_workers), int(data_size),
            chunk_size if is_number(chunk_size) else "-")


def record_lookup_key(record):
    """Comparison-row key of a stored run record (None if the record lacks the identifying fields)."""
    try:
        return lookup_key(record["engine"], record["mode"], record.get("scheduling"), record["n_workers"],
                          record["data_size"], record.get("chunk_size"))
    except (KeyError, TypeError, ValueError):
        return None


def build_comparison_view(df, engines, scope=SCOPE_ALL, ids=()):
    """Turn the DataFrame of ``adapter.compare`` into plain rows grouped by (engine, data size)."""
    view = ComparisonView(excluded=int(getattr(df, "attrs", {}).get("excluded", 0) or 0),
                          n_experiments=len(ids), scope=scope, ids=list(ids))
    if df is None or len(df) == 0:
        return view
    rows = []
    for rec in df.to_dict("records"):
        row = {k: clean(rec.get(k)) for k in COMPARISON_FIELDS}
        row["n_workers"] = int(rec["n_workers"])
        row["data_size"] = int(rec["data_size"])
        rows.append(row)
    rows.sort(key=lambda r: (str(r["engine"]), r["data_size"], MODE_ORDER.get(r["mode"], 9), r["n_workers"],
                             str(r["scheduling"])))
    by_group = {}
    for row in rows:
        by_group.setdefault((row["engine"], row["data_size"]), []).append(row)
        view.lookup[lookup_key(row["engine"], row["mode"], row["scheduling"], row["n_workers"],
                               row["data_size"], row["chunk_size"])] = row
    for (engine, size), grows in by_group.items():
        name = record_engine_label(engine, engines)
        info = engines.get(engine) or engines.get("graph" if str(engine).startswith("graph_") else "")
        unit = info.size_label.lower() if info else "size"
        view.groups.append(ComparisonGroup(
            engine, size, f"{name} \u00b7 {size:,} {unit}", grows,
            has_sequential=any(r["mode"] == "sequential" for r in grows),
            has_parallel=any(r["mode"] != "sequential" for r in grows)))
    view.groups.sort(key=lambda g: (-len(g.rows), g.label))
    return view


def group_axis_options(group):
    """Whether labels in a group need the scheduling / chunk size to be told apart."""
    scheds = {r["scheduling"] for r in group.rows if r["mode"] != "sequential"}
    chunks = {r["chunk_size"] for r in group.rows}
    return len(scheds) > 1, len(chunks) > 1


def speedup_series(group):
    """``{series label: [(workers, speedup)]}`` using only finite analysis values (sequential = 1 worker)."""
    show_sched, show_chunk = group_axis_options(group)
    series = {}
    for row in group.rows:
        if row["speedup"] is None:
            continue
        if row["mode"] == "sequential":
            continue
        name = config_label(row["mode"], None, row["scheduling"], row["chunk_size"], show_sched, show_chunk,
                            with_workers=False)
        series.setdefault((MODE_ORDER.get(row["mode"], 9), name), []).append((row["n_workers"], row["speedup"]))
    return {name: sorted(points) for (_, name), points in sorted(series.items())}


def efficiency_series(group):
    show_sched, show_chunk = group_axis_options(group)
    series = {}
    for row in group.rows:
        if row["efficiency"] is None or row["mode"] == "sequential":
            continue
        name = config_label(row["mode"], None, row["scheduling"], row["chunk_size"], show_sched, show_chunk,
                            with_workers=False)
        series.setdefault((MODE_ORDER.get(row["mode"], 9), name), []).append((row["n_workers"], row["efficiency"]))
    return {name: sorted(points) for (_, name), points in sorted(series.items())}


def comparison_input(records):
    """Copies of ``records`` whose missing ``scheduling`` / ``chunk_size`` already hold the ``"-"`` placeholder.

    ``analysis.build_comparison`` does ``df[col].fillna("-")`` on those two key columns. When some records have a
    chunk size and others do not, pandas makes the column float64 and that call (string into float64) raises a
    ``Pandas4Warning`` on pandas 3.1 (an error under ``-W error``; a TypeError in a future pandas). Filling the
    placeholder here gives the identical result (``"-"``) without ever filling a float column. The stored records
    are not modified; numeric metrics are not touched.
    """
    out = []
    for rec in records:
        fixed = None
        for col in ("scheduling", "chunk_size"):
            v = rec.get(col)
            if v is None or (isinstance(v, float) and v != v):
                fixed = fixed if fixed is not None else dict(rec)
                fixed[col] = "-"
        out.append(fixed if fixed is not None else rec)
    return out
