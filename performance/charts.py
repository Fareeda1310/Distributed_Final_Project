"""
The seven required charts (matplotlib, saved as PNG). Every function returns
the path of the file it wrote, so the GUI can display it directly.

    plot_execution_time(df, path)      1. execution-time comparison
    plot_speedup(df, path)             2. speedup (with ideal line)
    plot_efficiency(df, path)          3. parallel efficiency
    plot_scalability(df, path)         4. time vs data size
    plot_worker_utilization(rec, path) 5. utilization of each worker
    plot_memory(df, path)              6. memory comparison
    plot_task_distribution(rec, path)  7. tasks over workers (Gantt) / task times

``df`` comes from ``analysis.build_comparison``; ``rec`` is one run record
(or a scheduling result from ``performance.scheduling``).
"""

import os

import matplotlib
matplotlib.use("Agg")                      # no window: safe inside a GUI thread
import matplotlib.pyplot as plt            # noqa: E402

COLORS = {"sequential": "#6b7280", "multiprocessing": "#2563eb", "distributed": "#ea580c"}


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _select(df, engine=None, data_size=None):
    if engine is not None:
        df = df[df["engine"] == engine]
    if data_size is not None:
        df = df[df["data_size"] == data_size]
    return df


def _title(base, engine, data_size):
    parts = [p for p in (engine, f"{data_size:,}" if data_size else None) if p]
    return base + (f"  ({', '.join(parts)})" if parts else "")


def plot_execution_time(df, path, engine=None, data_size=None):
    d = _select(df, engine, data_size).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{m}\n{int(w)} worker(s)" for m, w in zip(d["mode"], d["n_workers"])]
    bars = ax.bar(range(len(d)), d["execution_time"], color=[COLORS[m] for m in d["mode"]])
    ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, fontsize=8)
    ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_ylabel("Execution time (s)")
    ax.set_title(_title("Execution time comparison", engine, data_size))
    return _save(fig, path)


def _line_chart(df, path, column, ylabel, title, ideal, engine, data_size):
    d = _select(df, engine, data_size)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in ("multiprocessing", "distributed"):
        m = d[d["mode"] == mode].sort_values("n_workers")
        if not m.empty:
            ax.plot(m["n_workers"], m[column], marker="o", label=mode, color=COLORS[mode])
    workers = sorted(d["n_workers"].unique())
    if ideal and workers:
        ax.plot(workers, workers, "--", color="#9ca3af", label="ideal")
    if not ideal:
        ax.axhline(1.0, linestyle="--", color="#9ca3af", label="ideal (1.0)")
    ax.set_xlabel("Number of workers"); ax.set_ylabel(ylabel)
    ax.set_xticks(workers); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(_title(title, engine, data_size))
    return _save(fig, path)


def plot_speedup(df, path, engine=None, data_size=None):
    return _line_chart(df, path, "speedup", "Speedup (T_seq / T_par)", "Speedup", True, engine, data_size)


def plot_efficiency(df, path, engine=None, data_size=None):
    return _line_chart(df, path, "efficiency", "Efficiency (speedup / workers)", "Parallel efficiency",
                       False, engine, data_size)


def plot_scalability(df, path, engine=None):
    d = _select(df, engine)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for mode in COLORS:
        m = d[d["mode"] == mode]
        if m.empty:
            continue
        best = m.groupby("data_size")["execution_time"].min().sort_index()
        ax.plot(best.index, best.values, marker="o", label=mode, color=COLORS[mode])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Data size"); ax.set_ylabel("Execution time (s, best configuration)")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    ax.set_title(_title("Scalability with data size", engine, None))
    return _save(fig, path)


def _get(rec, key, default=None):
    return rec.get(key, default) if isinstance(rec, dict) else default


def plot_worker_utilization(rec, path):
    util = _get(rec, "worker_utilization") or _get(rec, "utilization") or {}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [f"W{w}" if isinstance(w, int) else str(w)[-6:] for w in util]
    bars = ax.bar(names, [100 * v for v in util.values()], color="#2563eb")
    ax.bar_label(bars, fmt="%.0f%%", fontsize=8)
    imb = _get(rec, "load_imbalance")
    ax.set_ylim(0, 110); ax.set_ylabel("Utilization (% of run time busy)")
    ax.set_title("Worker utilization" + (f"  (load imbalance {imb:.2f})" if imb else ""))
    return _save(fig, path)


def plot_memory(df, path, engine=None, data_size=None):
    d = _select(df, engine, data_size).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{m}\n{int(w)} worker(s)" for m, w in zip(d["mode"], d["n_workers"])]
    bars = ax.bar(range(len(d)), d["peak_memory_mb"], color=[COLORS[m] for m in d["mode"]])
    ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, fontsize=8)
    ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_ylabel("Peak memory, driver + workers (MB)")
    ax.set_title(_title("Memory consumption", engine, data_size))
    return _save(fig, path)


def plot_task_distribution(rec, path):
    records = _get(rec, "task_records")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if records:                                       # Gantt: which worker ran which task, when
        cmap = plt.get_cmap("tab20")
        for t in records:
            ax.barh(t["worker"], t["end"] - t["start"], left=t["start"],
                    color=cmap(t["task_id"] % 20), edgecolor="white", linewidth=0.3)
        ax.set_yticks(sorted({t["worker"] for t in records}))
        ax.set_yticklabels([f"W{w}" for w in sorted({t["worker"] for t in records})])
        ax.set_xlabel("Time since first task (s)"); ax.set_ylabel("Worker")
        ax.set_title("Task distribution over workers")
    else:                                             # no timestamps: histogram of task durations
        ax.hist(_get(rec, "task_times") or [], bins=20, color="#2563eb")
        ax.set_xlabel("Task time (s)"); ax.set_ylabel("Number of tasks")
        ax.set_title("Task time distribution")
    return _save(fig, path)


def generate_all_charts(df, records, outdir):
    """All charts for every (engine, data size) that has more than one row.
    Returns {chart name: path}."""
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    for (engine, size), g in df.groupby(["engine", "data_size"]):
        if len(g) < 2:
            continue
        tag = f"{engine}_{int(size)}"
        paths[f"time_{tag}"] = plot_execution_time(df, f"{outdir}/time_{tag}.png", engine, size)
        paths[f"speedup_{tag}"] = plot_speedup(df, f"{outdir}/speedup_{tag}.png", engine, size)
        paths[f"efficiency_{tag}"] = plot_efficiency(df, f"{outdir}/efficiency_{tag}.png", engine, size)
        if g["peak_memory_mb"].notna().any():
            paths[f"memory_{tag}"] = plot_memory(df, f"{outdir}/memory_{tag}.png", engine, size)
    for engine in df["engine"].unique():
        if df[df["engine"] == engine]["data_size"].nunique() > 1:
            paths[f"scalability_{engine}"] = plot_scalability(df, f"{outdir}/scalability_{engine}.png", engine)
    # worker utilization + task distribution: the slowest-to-balance record of each engine
    for engine in {r["engine"] for r in records}:
        cands = [r for r in records if r["engine"] == engine and r.get("worker_utilization")]
        if cands:
            worst = max(cands, key=lambda r: r.get("load_imbalance") or 0)
            paths[f"utilization_{engine}"] = plot_worker_utilization(worst, f"{outdir}/utilization_{engine}.png")
            paths[f"tasks_{engine}"] = plot_task_distribution(worst, f"{outdir}/tasks_{engine}.png")
    return paths


def plot_chunk_size(df, path, engine=None, data_size=None):
    """Execution time and communication-overhead fraction against chunk size (req. 5.4)."""
    d = _select(df, engine, data_size)
    d = d[d["mode"] != "sequential"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax2 = ax.twinx()
    for mode in ("multiprocessing", "distributed"):
        m = d[d["mode"] == mode].copy()
        m["chunk_size"] = m["chunk_size"].astype(float)
        m = m.sort_values("chunk_size")
        if m.empty:
            continue
        ax.plot(m["chunk_size"], m["execution_time"], marker="o", color=COLORS[mode], label=f"{mode} time")
        ax2.plot(m["chunk_size"], 100 * m["overhead_fraction"], marker="s", linestyle=":",
                 color=COLORS[mode], label=f"{mode} overhead %")
    ax.set_xscale("log"); ax.set_xlabel("Chunk size")
    ax.set_ylabel("Execution time (s)"); ax2.set_ylabel("Overhead (% of compute phase)")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(_title("Effect of chunk size", engine, data_size))
    return _save(fig, path)
