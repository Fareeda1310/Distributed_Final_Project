"""
Comparison of run records: speedup, efficiency, scalability, CSV export.

NOTE: this module imports pandas (and therefore numpy). In a script that also
uses ``monte_carlo``, import ``monte_carlo`` FIRST (it limits BLAS threads).
"""

import pandas as pd

from .metrics import karp_flatt

KEY = ["engine", "mode", "scheduling", "n_workers", "data_size", "chunk_size"]
NUMERIC = ["execution_time", "startup_time", "avg_cpu_percent", "peak_cpu_percent",
           "peak_memory_mb", "memory_increase_mb", "completed_tasks", "failed_tasks",
           "communication_overhead", "overhead_fraction", "load_imbalance",
           "avg_task_time", "n_tasks"]
LIST_COLUMNS = ["task_times", "worker_busy", "worker_utilization", "task_records", "extra"]


def build_comparison(records):
    """DataFrame with one row per configuration (repetitions are averaged) and
    the columns ``speedup``, ``efficiency``, ``serial_fraction`` (Karp-Flatt)
    computed against the sequential run of the same engine and data size."""
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in LIST_COLUMNS} for r in records])
    if df.empty:
        return df
    for col in NUMERIC:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    for col in ("scheduling", "chunk_size"):
        df[col] = df[col].fillna("-")           # keep rows in groupby

    grouped = df.groupby(KEY, dropna=False)
    out = grouped[NUMERIC].mean().reset_index()
    out["repetitions"] = grouped.size().values

    base = (out[out["mode"] == "sequential"]
            .groupby(["engine", "data_size"])["execution_time"].min())

    speedups, effs, serial = [], [], []
    for _, row in out.iterrows():
        t_seq = base.get((row["engine"], row["data_size"]))
        if t_seq is None or row["execution_time"] <= 0:
            speedups.append(float("nan")); effs.append(float("nan")); serial.append(float("nan"))
            continue
        s = t_seq / row["execution_time"]
        p = int(row["n_workers"])
        speedups.append(s); effs.append(s / p)
        serial.append(karp_flatt(s, p) if row["mode"] != "sequential" else float("nan"))
    out["speedup"], out["efficiency"], out["serial_fraction"] = speedups, effs, serial

    order = {"sequential": 0, "multiprocessing": 1, "distributed": 2}
    out["_o"] = out["mode"].map(order)
    return (out.sort_values(["engine", "data_size", "_o", "n_workers"])
               .drop(columns="_o").reset_index(drop=True))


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
        lines.append(f"| {engine} | {size:,} | {seq_text} | {best['mode']} | {int(best['n_workers'])} | "
                     f"{best['execution_time']:.3f} | {best['speedup']:.2f} | {best['efficiency']:.2f} |")
    return "\n".join(lines)
