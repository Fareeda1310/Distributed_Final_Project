"""
make_report.py
==============

Builds the charts, ``summary.csv`` and ``BENCHMARK_REPORT.md`` from the scaling-benchmark CSV files
that were ACTUALLY produced by ``scaling_benchmark.py`` (``results/scaling_*.csv``). It only reads and
plots what is in those files: it never runs a benchmark and never invents a number.

    python -m graph_analytics.benchmarks.make_report

* Files with no data rows (a run that was interrupted / skipped) are ignored and listed in the report.
* ``PRE_OPTIMISATION`` lists the runs made BEFORE the shared-memory change in ``pagerank.py`` /
  ``dask_analytics.py``. They are kept (they are real measurements) but are always labelled as the
  older code and are never mixed with the newer runs in a worker-scaling comparison.
"""

from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHARTS = RESULTS / "charts"

# Runs executed before the shared-memory optimisation (pickled graph / scattered vectors).
PRE_OPTIMISATION = {"scaling_100k_run2.csv", "scaling_500k.csv", "scaling_1m_w3.csv"}
COLORS = {"sequential": "#444444", "multiprocessing": "#1f77b4", "dask": "#d62728"}


def load(results_dir: Path = RESULTS) -> Tuple[pd.DataFrame, List[str]]:
    frames, empty = [], []
    for f in sorted(glob.glob(str(results_dir / "scaling_*.csv"))):
        name = Path(f).name
        df = pd.read_csv(f)
        if df.empty:
            empty.append(name)
            continue
        df["source"] = name
        df["code"] = "before shared memory" if name in PRE_OPTIMISATION else "after shared memory"
        frames.append(df)
    if not frames:
        raise SystemExit(f"No non-empty scaling_*.csv in {results_dir}")
    return pd.concat(frames, ignore_index=True), empty


def _save(fig, name: str) -> str:
    CHARTS.mkdir(parents=True, exist_ok=True)
    path = CHARTS / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return name


def chart_before_after(df: pd.DataFrame) -> str:
    """Same configuration (PageRank, 1M nodes, 3 workers) before vs after the shared-memory change."""
    sub = df[(df.algorithm == "pagerank") & df.source.isin(["scaling_1m_w3.csv", "scaling_1m_w3_shm.csv"])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["sequential", "multiprocessing", "dask"]
    width = 0.38
    for k, (metric, title) in enumerate([("exec_median_s", "algorithm time (exec)"),
                                         ("total_median_s", "end-to-end time (init + exec)")]):
        for j, code in enumerate(["before shared memory", "after shared memory"]):
            vals = []
            for m in labels:
                r = sub[(sub.code == code) & (sub["mode"] == m)]
                vals.append(float(r[metric].iloc[0]) if len(r) else float("nan"))
            bars = ax[k].bar([i + (j - 0.5) * width for i in range(3)], vals, width,
                             label=code, color=["#bbbbbb", "#2a9d8f"][j])
            for b, v in zip(bars, vals):
                ax[k].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax[k].set_xticks(range(3)); ax[k].set_xticklabels(labels)
        ax[k].set(title=f"PageRank, 1M nodes, 3 workers: {title}", ylabel="seconds")
        ax[k].grid(axis="y", alpha=0.3)
    ax[0].legend()
    return _save(fig, "pagerank_before_after_1m_w3.png")


def chart_workers(df: pd.DataFrame) -> str:
    """PageRank on 1M nodes after the optimisation: speedup and efficiency vs number of workers."""
    sub = df[(df.algorithm == "pagerank") & (df.nodes == 1_000_000) & (df.code == "after shared memory")
             & (df["mode"] != "sequential")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for m, g in sub.groupby("mode"):
        g = g.sort_values("workers")
        ax[0].plot(g.workers, g.speedup_exec, "-o", color=COLORS[m], label=m)
        ax[1].plot(g.workers, g.speedup_total, "-o", color=COLORS[m], label=m)
        ax[2].plot(g.workers, g.efficiency_total, "-o", color=COLORS[m], label=m)
    for a, t, y in zip(ax, ["speedup_exec = T_seq / T_exec", "speedup_total = T_seq / (init + exec)",
                            "efficiency_total = speedup_total / workers"], ["speedup", "speedup", "efficiency"]):
        a.set(title=t, xlabel="workers", ylabel=y)
        a.set_xticks(sorted(sub.workers.unique())); a.grid(alpha=0.3); a.legend()
    ax[0].axhline(1, color="grey", ls=":"); ax[1].axhline(1, color="grey", ls=":")
    fig.suptitle("PageRank, 1,000,000 nodes / 5,000,000 edges (shared-memory code)")
    return _save(fig, "pagerank_workers_1m.png")


def chart_breakdown(df: pd.DataFrame, workers: int = 4) -> str:
    sub = df[df.source == f"scaling_1m_w{workers}_shm.csv"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, algo in zip(ax, ["pagerank", "degree"]):
        s = sub[sub.algorithm == algo].set_index("mode").reindex(["sequential", "multiprocessing", "dask"])
        a.bar(s.index, s.exec_median_s, label="exec (algorithm)", color="#2a9d8f")
        a.bar(s.index, s.init_s, bottom=s.exec_median_s, label="init (pool / cluster start-up)", color="#e9c46a")
        for i, (e, t) in enumerate(zip(s.exec_median_s, s.total_median_s)):
            a.text(i, t, f"{t:.2f}s", ha="center", va="bottom", fontsize=8)
        a.set(title=f"{algo}: end-to-end time split, 1M nodes, {workers} workers", ylabel="seconds")
        a.grid(axis="y", alpha=0.3); a.legend()
    return _save(fig, f"time_breakdown_1m_w{workers}.png")


def chart_degree(df: pd.DataFrame) -> str:
    sub = df[(df.algorithm == "degree") & (df.nodes == 1_000_000) & (df.code == "after shared memory")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m, g in sub.groupby("mode"):
        g = g.sort_values("workers")
        if m == "sequential":
            ax.axhline(g.exec_median_s.median(), color=COLORS[m], ls="--", label="sequential (median of 3 runs)")
        else:
            ax.plot(g.workers, g.exec_median_s, "-o", color=COLORS[m], label=m)
    ax.set(title="Degree Centrality, 1M nodes: exec time (log scale)", xlabel="workers", ylabel="seconds", yscale="log")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    return _save(fig, "degree_exec_1m.png")


def chart_sizes(df: pd.DataFrame) -> str:
    """Size trend from the three runs made with the OLDER code (workers differ: 2, 2, 3)."""
    sub = df[(df.code == "before shared memory") & (df.algorithm == "pagerank")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, g in sub.groupby("mode"):
        g = g.sort_values("nodes")
        ax[0].plot(g.nodes, g.total_median_s, "-o", color=COLORS[m], label=m)
        if m != "sequential":
            ax[1].plot(g.nodes, g.speedup_total, "-o", color=COLORS[m], label=m)
    ax[0].set(title="PageRank end-to-end time (older code)", xlabel="nodes", ylabel="seconds", xscale="log", yscale="log")
    ax[1].set(title="PageRank speedup_total (older code)", xlabel="nodes", ylabel="speedup", xscale="log")
    ax[1].axhline(1, color="grey", ls=":")
    for a in ax:
        a.grid(alpha=0.3, which="both"); a.legend()
    fig.suptitle("100K and 500K used 2 workers, 1M used 3 workers; run BEFORE the shared-memory change", fontsize=9)
    return _save(fig, "pagerank_sizes_older_code.png")


def write_summary(df: pd.DataFrame) -> Path:
    cols = ["source", "code", "algorithm", "mode", "nodes", "edges", "avg_degree", "workers", "repeats", "init_s",
            "exec_median_s", "total_median_s", "speedup_exec", "speedup_total", "efficiency_exec",
            "efficiency_total", "iterations", "max_abs_diff", "correct", "parent_rss_mb"]
    out = RESULTS / "summary.csv"
    df[cols].round(4).to_csv(out, index=False)
    return out


def _md_table(df: pd.DataFrame, cols: List[str]) -> str:
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(rows)


def write_report(df: pd.DataFrame, empty: List[str], charts: Dict[str, str]) -> Path:
    after = df[df.code == "after shared memory"]
    before = df[df.code == "before shared memory"]
    pr1m = after[(after.algorithm == "pagerank") & (after.nodes == 1_000_000)]
    par = pr1m[pr1m["mode"] != "sequential"].sort_values(["mode", "workers"])
    best_mp = par[par["mode"] == "multiprocessing"].sort_values("speedup_total").iloc[-1]
    best_dk = par[par["mode"] == "dask"].sort_values("speedup_exec").iloc[-1]
    deg = after[(after.algorithm == "degree") & (after.nodes == 1_000_000) & (after["mode"] != "sequential")]
    all_ok = bool((df["correct"] == "PASS").all())
    rss = after[after.nodes == 1_000_000].groupby("mode").parent_rss_mb.max()
    cols = ["mode", "workers", "init_s", "exec_median_s", "total_median_s", "speedup_exec", "speedup_total",
            "efficiency_total"]

    sizes = sorted(df.nodes.unique())
    lines = [
        "# Graph Analytics (Member 3): benchmark analysis",
        "",
        "Generated by `graph_analytics/benchmarks/make_report.py` from the CSV files in "
        "`graph_analytics/benchmarks/results/`. Every number below comes from a run that was actually "
        "executed on the project machine (Windows 11, Python 3.13, 8 physical / 16 logical cores, 7.82 GB RAM, "
        "NumPy kernel, random graph, average degree 10, seed 42, damping 0.85, tolerance 1e-6). "
        "Each configuration was run **once** (`repeats = 1`, so the 'median' is a single run), because the "
        "available RAM did not allow repeated runs; differences of a few percent are within run-to-run noise "
        "(the sequential PageRank time alone varied between "
        f"{pr1m[pr1m['mode'] == 'sequential'].exec_median_s.min():.2f}s and "
        f"{pr1m[pr1m['mode'] == 'sequential'].exec_median_s.max():.2f}s across the three runs).",
        "",
        "## 1. What was actually measured",
        "",
        f"* Graph sizes with results: {', '.join(f'{s:,}' for s in sizes)} nodes (average degree 10 only).",
        "* **Not measured** (no result file): 20,000-node synthetic baseline, 250,000 nodes, any density other "
        "than average degree 10, 2 and 6 workers at 1M nodes, 8 workers, repeated runs (`repeats > 1`).",
        "* The real 20,000-node dataset was benchmarked separately (`comparison.csv`, "
        "`benchmark_seq_mp_sandbox.csv`); it is not part of this report.",
        f"* Result files that contain no rows (interrupted or skipped runs, ignored here): "
        f"{', '.join(f'`{e}`' for e in empty) if empty else 'none'}.",
        f"* Correctness: every measured row matches the sequential result "
        f"({'all rows PASS, max abs diff = ' + str(float(df.max_abs_diff.max())) if all_ok else 'SOME ROWS FAILED, see summary.csv'}).",
        "* Two code versions appear in the files: runs made **before** the shared-memory change "
        f"({', '.join(sorted(set(before.source)))}) and runs made **after** it (the `*_shm` files). "
        "The split was made from the order the runs were made in and from the multiprocessing start-up cost "
        "in the files; it is never mixed in a worker-scaling comparison.",
        "",
        "Timing rules (same for every mode): `exec` = the algorithm with the infrastructure already running; "
        "`init` = multiprocessing: Pool create + shutdown per call, Dask: cluster creation (once, "
        "untimed warm-up excluded); `total = init + exec` is the like-for-like end-to-end figure.",
        "",
        "## 2. PageRank, 1,000,000 nodes / 5,000,000 edges (shared-memory code)",
        "",
        f"Sequential: exec = total = {pr1m[pr1m['mode'] == 'sequential'].exec_median_s.round(2).tolist()} s "
        "(one value per run).",
        "",
        _md_table(par, cols),
        "",
        f"![workers]({charts['workers']})",
        "",
        "What the data supports:",
        "",
        f"* **Multiprocessing beats sequential end-to-end** at 3, 4 and 5 workers; the best measured point is "
        f"{int(best_mp.workers)} workers with speedup_total = {best_mp.speedup_total:.2f} "
        f"(efficiency {best_mp.efficiency_total:.2f}).",
        f"* **Dask beats sequential on the algorithm time** (speedup_exec {par[par['mode'] == 'dask'].speedup_exec.min():.2f} "
        f"to {par[par['mode'] == 'dask'].speedup_exec.max():.2f}) but **loses end-to-end** "
        f"(speedup_total {par[par['mode'] == 'dask'].speedup_total.min():.2f} to "
        f"{par[par['mode'] == 'dask'].speedup_total.max():.2f}) because creating the cluster costs about "
        f"{par[par['mode'] == 'dask'].init_s.mean():.1f}s. The cluster is created once and can be reused for "
        "many computations, so this cost is amortised in real use, but it is not hidden here.",
        "* Adding workers beyond 4 did **not** help multiprocessing (it went down slightly at 5), and efficiency "
        "falls steadily. Plausible reasons (not isolated by an experiment): a large part of each run is "
        "serial work in the parent (building the CSR arrays from the adjacency lists and converting the result "
        "to a dict), the per-iteration gather is memory-bandwidth bound, and the machine has 8 physical cores.",
        "* Speedups are about 1.3x to 1.5x, far from linear. They should be reported as such.",
        "",
        "## 3. Effect of the shared-memory optimisation (same configuration, before vs after)",
        "",
        f"![before after]({charts['before_after']})",
        "",
    ]
    ba = df[(df.algorithm == "pagerank") & df.source.isin(["scaling_1m_w3.csv", "scaling_1m_w3_shm.csv"])]
    ba = ba.sort_values(["mode", "code"])
    lines += [_md_table(ba, ["code", "mode", "workers", "init_s", "exec_median_s", "total_median_s", "speedup_total"]),
              "",
              "Before the change the graph was pickled into every worker and the contribution vector into every task of "
              "every iteration; afterwards both live in shared memory and tasks carry a few numbers. The two runs used "
              "the same graph (same fingerprint) but are separate single runs. The sequential baseline itself also "
              "changed (from "
              f"{ba[(ba['mode'] == 'sequential') & (ba.code == 'before shared memory')].exec_median_s.iloc[0]:.2f}s to "
              f"{ba[(ba['mode'] == 'sequential') & (ba.code == 'after shared memory')].exec_median_s.iloc[0]:.2f}s) "
              "because the same change also vectorised the CSR set-up step that every mode shares, and because the "
              "machine load differed. Compare each mode with the sequential time of ITS OWN run (the speedup columns), "
              "not raw seconds across the two runs.",
              "",
              "## 4. Time breakdown", "", f"![breakdown]({charts['breakdown']})", "",
              "## 5. Degree Centrality (1M nodes)", "",
              f"![degree]({charts['degree']})", "",
              _md_table(deg.sort_values(["mode", "workers"]), cols), "",
              "Degree Centrality is O(N) and the sequential version finishes in about 0.2 s. Multiprocessing is about 9x "
              "and Dask about 35x **slower** at every measured worker count, in `exec` and in `total`. The work is too "
              "small to pay for process start-up, task serialisation and scheduling, so no setting measured makes the "
              "parallel modes win for this algorithm.", "",
              "## 6. Size trend (older code only)", "", f"![sizes]({charts['sizes']})", "",
              "These three runs predate the shared-memory change and use different worker counts (2, 2 and 3), so they "
              "show the trend of the **old** design, not a clean scaling study. With the old code, multiprocessing "
              "only passed sequential on the algorithm time at 500K and 1M nodes and was slower end-to-end at every "
              "size; Dask was slower than sequential at every size.", "",
              "## 7. Memory (parent process RSS, 1M nodes)", "",
              "\n".join(f"* {m}: {v:.0f} MB" for m, v in rss.items()), "",
              "Only the parent process is sampled (`parent_rss_mb`); worker processes are not included, so this is not "
              "total memory use. The Dask parent RSS differed between runs (564 to 903 MB for 4 and 5 workers vs 748 MB "
              "for 3), so no trend with the worker count is claimed.", "",
              "## 8. Limitations", "",
              "* Single run per configuration; no confidence intervals.",
              "* Only one density (average degree 10) and the random (Erdos-Renyi) structure were measured.",
              "* No 250K or synthetic 20K results; 100K and 500K exist only for the older code with 2 workers.",
              "* 8 workers and 2/6 workers at 1M were not run (RAM headroom was about 1 to 2 GB while the machine was in use).",
              "* The shared-memory mode needs all workers on the same machine (automatically disabled for a remote Dask client).",
              "* Results depend on what else the laptop was running (available RAM varied from 0.7 to 2.4 GB between runs).",
              ""]
    out = RESULTS / "BENCHMARK_REPORT.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--quiet", action="store_true", help="do not print the written file names")
    args = ap.parse_args(argv)
    df, empty = load()
    charts = {
        "workers": f"charts/{chart_workers(df)}",
        "before_after": f"charts/{chart_before_after(df)}",
        "breakdown": f"charts/{chart_breakdown(df)}",
        "degree": f"charts/{chart_degree(df)}",
        "sizes": f"charts/{chart_sizes(df)}",
    }
    s = write_summary(df)
    r = write_report(df, empty, charts)
    if not args.quiet:
        print("wrote", s)
        print("wrote", r)
        for c in charts.values():
            print("wrote", RESULTS / c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
