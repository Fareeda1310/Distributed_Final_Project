"""
Which experiments may be compared, and how (used by ``ExperimentManager.compare``,
the PDF report and the benchmark suite, so they all give the same answer).

Default population = experiments with status "completed" that were NOT fault-injected.
Failed, cancelled, partial and fault-injected experiments are left out because their
times are not comparable with clean runs. ``include`` puts a category back:

    include=("partial",)                # also partial experiments
    include=("fault_injected",)         # also fault-injected experiments
    include="all"                       # every category

Speedup / efficiency are only computed against a sequential run of the SAME workload
(same engine, algorithm, data size, seed and engine parameters). Records of different
workloads are analysed in separate groups, so a sequential run of another configuration
can never become the baseline of a parallel run. Missing baseline -> speedup is NaN.

NOTE: imports pandas (through ``performance.analysis``) only when a comparison is built.
"""

import json
import logging
import math

logger = logging.getLogger("experiment_manager")

CATEGORIES = ("partial", "failed", "cancelled", "fault_injected")
MODES = ("sequential", "multiprocessing", "distributed")

# These options inject failures; they do not change the amount of work, so they are not
# part of the "same workload" test (a fault run is only compared when explicitly included).
FAULT_PARAMS = ("kill_worker_after", "fail_chunks", "fail_tasks")


def normalize_include(include):
    """None / name / iterable of names / "all"  ->  frozenset of category names."""
    if include is None:
        return frozenset()
    if isinstance(include, str):
        include = CATEGORIES if include == "all" else (include,)
    include = frozenset(include)
    unknown = include - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown comparison categories {sorted(unknown)}; "
                         f"choose from {CATEGORIES} or 'all'")
    return include


def is_fault_injected(exp):
    """True if failures were injected on purpose (or fault events were recorded)."""
    params = (exp.get("config") or {}).get("params")
    params = params if isinstance(params, dict) else {}
    if params.get("kill_worker_after") is not None:
        return True
    if params.get("fail_chunks") or params.get("fail_tasks"):
        return True
    return bool(exp.get("fault_events"))


def categories(exp):
    """Excluded-by-default categories an experiment belongs to (empty = plain completed)."""
    cats = set()
    if exp.get("status") != "completed":
        cats.add(exp.get("status"))
    if is_fault_injected(exp):
        cats.add("fault_injected")
    return cats


def select_experiments(experiments, include=()):
    """The experiments whose categories are all allowed by ``include``."""
    allowed = normalize_include(include)
    return [e for e in experiments if categories(e) <= allowed]


def valid_record(rec):
    """A run record that can safely go into speedup / efficiency arithmetic."""
    if not isinstance(rec, dict) or not rec.get("engine") or rec.get("mode") not in MODES:
        return False

    def number(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))

    n_workers = rec.get("n_workers")
    return (number(rec.get("execution_time")) and rec["execution_time"] > 0
            and isinstance(n_workers, int) and not isinstance(n_workers, bool) and n_workers > 0
            and number(rec.get("data_size")) and rec["data_size"] > 0)


def _valid_records(experiments):
    good, skipped = [], 0
    for exp in experiments:
        for rec in exp.get("records") or []:
            if valid_record(rec):
                good.append((exp, rec))
            else:
                skipped += 1
    if skipped:
        logger.warning("comparison: ignored %d record(s) with missing or invalid performance data", skipped)
    return good


def comparable_records(experiments, include=()):
    """Validated run records of the selected experiments (for charts and tables)."""
    return [rec for _, rec in _valid_records(select_experiments(experiments, include))]


def _workload(exp, rec):
    cfg = exp.get("config") or {}
    params = cfg.get("params") if isinstance(cfg.get("params"), dict) else {}
    params = {k: v for k, v in params.items() if k not in FAULT_PARAMS}
    key = {"engine": rec["engine"], "data_size": rec["data_size"], "seed": cfg.get("seed"),
           "params": params}
    label = f"{rec['engine']} size={rec['data_size']} seed={cfg.get('seed')}"
    if params:
        label += " " + json.dumps(params, sort_keys=True, default=str)
    return json.dumps(key, sort_keys=True, default=str), label, (rec["engine"], rec["data_size"])


def build_comparison(experiments, include=()):
    """Speedup / efficiency table (a DataFrame) of the selected experiments.

    Same columns as ``performance.analysis.build_comparison`` plus ``comparison_group``
    (the workload the row was compared within).
    """
    import pandas as pd
    from performance import analysis

    required = list(analysis.NUMERIC) + ["scheduling", "chunk_size"]
    groups = {}
    for exp, rec in _valid_records(select_experiments(experiments, include)):
        key, label, order = _workload(exp, rec)
        group = groups.setdefault(key, {"label": label, "order": order, "records": []})
        group["records"].append({**{k: None for k in required}, **rec})   # tolerate older records

    frames = []
    for key, group in sorted(groups.items(), key=lambda kv: (kv[1]["order"], kv[0])):
        frame = analysis.build_comparison(group["records"])
        if not frame.empty:
            frame.insert(0, "comparison_group", group["label"])
            frames.append(frame)
    if not frames:
        return analysis.build_comparison([])
    return pd.concat(frames, ignore_index=True)
