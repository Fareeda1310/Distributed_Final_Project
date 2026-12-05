"""
Comparison of run records: speedup, efficiency, scalability, CSV export.

* Only clean runs are compared: records with status != "completed", failed
  tasks, fault injection or an invalid time are EXCLUDED (counted in
  ``df.attrs["excluded"]``) so a fault-tolerance demo cannot distort a speedup.
* Repetitions are summarised with the MEDIAN (robust to one slow outlier);
  ``execution_time_std/min/max`` and ``repetitions`` show the spread.
* The sequential baseline of a row is the median of the sequential runs with
  the same engine, data size and chunk size (fallback: the fastest sequential
  configuration of that engine and data size).

NOTE: this module imports pandas (and therefore numpy). In a script that also
uses ``monte_carlo``, import ``monte_carlo`` FIRST (it limits BLAS threads).
"""

import math

import pandas as pd

from .metrics import is_valid_time, karp_flatt, safe_efficiency, safe_speedup

KEY = ["engine", "mode", "scheduling", "n_workers", "data_size", "chunk_size"]
NUMERIC = ["execution_time", "startup_time", "total_time", "data_load_time",
           "avg_cpu_percent", "peak_cpu_percent", "cpu_seconds", "cores_used",
           "peak_memory_mb", "memory_increase_mb", "memory_limit_mb", "memory_peak_ratio",
           "completed_tasks", "failed_tasks", "communication_overhead", "overhead_fraction",
           "load_imbalance", "avg_task_time", "n_tasks"]
LIST_COLUMNS = ["task_times", "worker_busy", "worker_utilization", "task_records", "extra"]
NAN = float("nan")


def is_clean(record):
    """True if the record may enter a speedup comparison."""
    if (record.get("status") or "completed") != "completed":
        return False
    if (record.get("failed_tasks") or 0) > 0 or record.get("fault_injected"):
        return False
    return is_valid_time(record.get("execution_time"))


def build_comparison(records, include_partial=False):
    """DataFrame with one row per configuration and the columns ``speedup``,
    ``efficiency``, ``serial_fraction`` (Karp-Flatt) and ``speedup_limit``
    (1 / serial fraction: Amdahl's ceiling) against the matching sequential run.

    ``include_partial=True`` keeps non-clean runs (use only to inspect them).
    """
    kept = [r for r in records if include_partial or is_clean(r)]
    kept = [r for r in kept if is_valid_time(r.get("execution_time"))]
    excluded = len(records) - len(kept)

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in LIST_COLUMNS} for r in kept])
    if df.empty:
        df = pd.DataFrame(columns=KEY + NUMERIC + ["speedup", "efficiency", "serial_fraction",
                                                   "speedup_limit", "repetitions"])
        df.attrs["excluded"] = excluded
        return df

    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else NAN
    for col in ("scheduling", "chunk_size"):
        df[col] = df[col].fillna("-") if col in df else "-"

    grouped = df.groupby(KEY, dropna=False)
    out = grouped[NUMERIC].median().reset_index()
    stats = grouped["execution_time"].agg(["std", "min", "max", "size"]).reset_index(drop=True)
    out["execution_time_std"] = stats["std"].fillna(0.0).values
    out["execution_time_min"] = stats["min"].values
    out["execution_time_max"] = stats["max"].values
    out["repetitions"] = stats["size"].values

    seq = out[out["mode"] == "sequential"]
    exact = {(r.engine, r.data_size, r.chunk_size): r.execution_time for r in seq.itertuples()}
    fastest = seq.groupby(["engine", "data_size"])["execution_time"].min().to_dict()

    speedups, effs, serial, limit = [], [], [], []
    for row in out.itertuples():
        t_seq = exact.get((row.engine, row.data_size, row.chunk_size),
                          fastest.get((row.engine, row.data_size)))
        p = int(row.n_workers)
        s = safe_speedup(t_seq, row.execution_time) if t_seq is not None else NAN
        speedups.append(s)
        effs.append(safe_efficiency(t_seq, row.execution_time, p) if t_seq is not None else NAN)
        e = karp_flatt(s, p) if (row.mode != "sequential" and p > 1 and math.isfinite(s) and s > 0) else NAN
        serial.append(e)
        limit.append(1.0 / e if (math.isfinite(e) and e > 0) else NAN)
    out["speedup"], out["efficiency"] = speedups, effs
    out["serial_fraction"], out["speedup_limit"] = serial, limit

    order = {"sequential": 0, "multiprocessing": 1, "distributed": 2}
    out["_o"] = out["mode"].map(order)
    out = (out.sort_values(["engine", "data_size", "_o", "n_workers"])
              .drop(columns="_o").reset_index(drop=True))
    out.attrs["excluded"] = excluded
    return out


def export_csv(data, path):
    """Write a comparison DataFrame (or a list of run records) to CSV."""
    df = data if isinstance(data, pd.DataFrame) else build_comparison(data)
    df.to_csv(path, index=False)
    return path


def summary_markdown(df):
    """Short human-readable summary: best configuration per engine and data size."""
    lines = ["| Engine | Data size | Sequential (s) | Best mode | Workers | Time (s) | Speedup | Efficiency |",
             "|---|---|---|---|---|---|---|---|"]
    for (engine, size), g in df.groupby(["engine", "data_size"]):
        seq = g[g["mode"] == "sequential"]["execution_time"]
        par = g[g["mode"] != "sequential"]
        if par.empty:
            continue
        best = par.loc[par["execution_time"].idxmin()]
        seq_text = f"{seq.min():.3f}" if not seq.empty else "n/a"
        lines.append(f"| {engine} | {int(size):,} | {seq_text} | {best['mode']} | {int(best['n_workers'])} | "
                     f"{best['execution_time']:.3f} | {best['speedup']:.2f} | {best['efficiency']:.2f} |")
    return "\n".join(lines)
