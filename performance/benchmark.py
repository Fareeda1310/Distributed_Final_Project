"""
Ready-made experiments for Member 6.   Run from the PROJECT ROOT:

    python -m performance.benchmark --demo scheduling     # static vs dynamic + load balancing
    python -m performance.benchmark --demo montecarlo     # 3 modes x workers x data sizes
    python -m performance.benchmark --demo chunks         # chunk-size study
    python -m performance.benchmark --demo all

Outputs (CSV, PNG charts, summary.md) go to ``performance/results/``.
Add ``--no-distributed`` to skip Dask (useful for a quick check).
"""

try:                                   # must come BEFORE numpy so BLAS threads are limited
    import monte_carlo                 # noqa: F401
except ImportError:                    # running without the Monte Carlo engine
    monte_carlo = None

import argparse
import csv
import json
import os
import platform
import statistics
import sys
from datetime import datetime

from .adapters import record_from_monte_carlo
from .scheduling import compare_scheduling, cpu_task, skewed_costs

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ------------------------------------------------------------------ methodology helpers
def hardware_info():
    """Machine and library versions: written next to every result so that numbers can be interpreted."""
    import importlib.metadata as md
    import psutil

    def version(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    return {
        "date": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(), "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(), "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "python": sys.version.split()[0],
        "libraries": {n: version(n) for n in ("numpy", "pandas", "dask", "distributed", "psutil", "matplotlib")},
    }


def write_hardware(out):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "hardware.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(hardware_info(), f, indent=2)
    return path


def check_workers(workers):
    """More workers than logical cores = oversubscription: results are not a scaling measurement."""
    cores = os.cpu_count() or 1
    if max(workers) > cores:
        print(f"WARNING: --workers up to {max(workers)} but this machine has {cores} logical cores. "
              "Speedup beyond the core count is not meaningful.")


def _median_table(tables):
    """Median over repetitions of compare_scheduling tables (same strategies, same order)."""
    out = []
    for i, first in enumerate(tables[0]):
        rows = [t[i] for t in tables]
        med = {k: statistics.median(r[k] for r in rows)
               for k in ("wall_time", "load_imbalance", "avg_utilization", "overhead_fraction")}
        out.append({"scheduling": first["scheduling"], "strategy": first["strategy"], **med})
    base = out[0]["wall_time"]
    for row in out:
        row["improvement"] = base / row["wall_time"] if row["wall_time"] > 0 else 0.0
    return out


# ------------------------------------------------------------------ scheduling + load balancing
def demo_scheduling(out, n_tasks=160, n_workers=4, skew=6.0, repeat=1):
    from . import charts
    print(f"\n== Scheduling / load balancing: {n_tasks} uneven tasks, {n_workers} workers, {repeat} repetition(s) ==")
    costs = skewed_costs(n_tasks, skew=skew)
    compare_scheduling(cpu_task, [2_000] * (2 * n_workers), n_workers)      # warm-up, discarded

    results = [compare_scheduling(cpu_task, costs, n_workers, costs=costs) for _ in range(repeat)]
    rows = _median_table([r["table"] for r in results])
    result = results[-1]
    best = min(rows, key=lambda r: r["wall_time"])["strategy"]

    print(f"{'strategy':<13}{'time (s)':>9}{'imbalance':>11}{'utilization':>13}{'overhead':>10}{'vs baseline':>13}")
    for r in rows:
        print(f"{r['strategy']:<13}{r['wall_time']:>9.3f}{r['load_imbalance']:>11.2f}"
              f"{100 * r['avg_utilization']:>12.0f}%{100 * r['overhead_fraction']:>9.0f}%{r['improvement']:>12.2f}x")
    print(f"best strategy: {best}   (baseline = static block = 'before optimization'; median of {repeat})")

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "scheduling_comparison.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    by_name = {r["strategy"]: r for r in result["runs"]}
    charts.plot_task_distribution(by_name["block"], os.path.join(out, "tasks_static_block_before.png"))
    charts.plot_task_distribution(by_name[best], os.path.join(out, f"tasks_{best}_after.png"))
    charts.plot_worker_utilization(by_name["block"], os.path.join(out, "utilization_static_block_before.png"))
    charts.plot_worker_utilization(by_name[best], os.path.join(out, f"utilization_{best}_after.png"))
    print("saved:", path, "+", write_hardware(out))
    return {"table": rows, "best": best, "runs": result["runs"]}


# ------------------------------------------------------------------ Monte Carlo
def _run_mc(market, n_sim, mode, workers, chunk, scheduling="dynamic", seed=42):
    from monte_carlo import SimulationConfig, run_simulation
    cfg = SimulationConfig(n_simulations=n_sim, chunk_size=chunk, n_workers=workers,
                           mode=mode, scheduling=scheduling, seed=seed)
    return record_from_monte_carlo(run_simulation(market, cfg))


def demo_montecarlo(out, sims=(100_000, 1_000_000), workers=(2, 4), repeat=1, distributed=True):
    from . import analysis, charts
    if monte_carlo is None:
        raise SystemExit("monte_carlo package not found - run from the project root")
    market = monte_carlo.load_market_data()
    modes = ["multiprocessing"] + (["distributed"] if distributed else [])
    records = []
    print(f"\n== Monte Carlo: sims={list(sims)} workers={list(workers)} modes={['sequential'] + modes} ==")
    for mode in ["sequential"] + modes:                      # warm-up (imports, first Dask start), discarded
        _run_mc(market, 20_000, mode, 1 if mode == "sequential" else min(workers), 5_000)

    for n in sims:
        chunk = max(1_000, min(100_000, n // 10))
        for _ in range(repeat):
            records.append(_run_mc(market, n, "sequential", 1, chunk))
            for mode in modes:
                for w in workers:
                    records.append(_run_mc(market, n, mode, w, chunk))
        print(f"  finished {n:,} simulations")

    return _finish(records, out, "montecarlo")


def demo_chunks(out, n_sim=1_000_000, workers=4, chunk_sizes=(1_000, 10_000, 100_000, 500_000), distributed=True,
                repeat=1):
    from . import analysis, charts
    if monte_carlo is None:
        raise SystemExit("monte_carlo package not found - run from the project root")
    market = monte_carlo.load_market_data()
    modes = ["multiprocessing"] + (["distributed"] if distributed else [])
    records = []
    print(f"\n== Chunk size study: {n_sim:,} simulations, {workers} workers, {repeat} repetition(s) ==")
    for mode in ["sequential"] + modes:                      # warm-up, discarded
        _run_mc(market, 20_000, mode, 1 if mode == "sequential" else workers, 5_000)
    for _ in range(repeat):
        records.append(_run_mc(market, n_sim, "sequential", 1, 100_000))
        for chunk in chunk_sizes:
            for mode in modes:
                records.append(_run_mc(market, n_sim, mode, workers, chunk))
    df = analysis.build_comparison(records)
    os.makedirs(out, exist_ok=True)
    analysis.export_csv(df, os.path.join(out, "chunk_size_study.csv"))
    write_hardware(out)
    charts.plot_chunk_size(df, os.path.join(out, "chunk_size_study.png"), "monte_carlo", n_sim)
    print(df[["mode", "chunk_size", "n_tasks", "execution_time", "overhead_fraction", "peak_memory_mb"]].to_string(index=False))
    return df


def _finish(records, out, name):
    from . import analysis, charts
    df = analysis.build_comparison(records)
    os.makedirs(out, exist_ok=True)
    analysis.export_csv(df, os.path.join(out, f"{name}_comparison.csv"))
    paths = charts.generate_all_charts(df, records, out)
    summary = analysis.summary_markdown(df)
    write_hardware(out)
    if df.attrs.get("excluded"):
        print(f"note: {df.attrs['excluded']} partial / invalid run(s) were excluded from the comparison")
    with open(os.path.join(out, f"{name}_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(df[["mode", "n_workers", "data_size", "execution_time", "speedup", "efficiency",
              "peak_memory_mb", "load_imbalance"]].round(3).to_string(index=False))
    print(f"\n{summary}\n\nsaved {len(paths)} charts + CSV + summary in {out}")
    return df


# ------------------------------------------------------------------ CLI
def main():
    p = argparse.ArgumentParser(description="Performance experiments (Member 6)")
    p.add_argument("--demo", choices=["scheduling", "montecarlo", "chunks", "all"], default="scheduling")
    p.add_argument("--out", default=DEFAULT_OUT, help="output folder")
    p.add_argument("--workers", type=int, nargs="+", default=[2, 4])
    p.add_argument("--sims", type=int, nargs="+", default=[100_000, 1_000_000])
    p.add_argument("--tasks", type=int, default=160, help="tasks in the scheduling demo")
    p.add_argument("--skew", type=float, default=6.0, help="how uneven the tasks are")
    p.add_argument("--repeat", type=int, default=1, help="repetitions (the median is reported)")
    p.add_argument("--no-distributed", action="store_true", help="skip the Dask mode")
    a = p.parse_args()
    dist = not a.no_distributed
    check_workers(a.workers)

    if a.demo in ("scheduling", "all"):
        demo_scheduling(a.out, a.tasks, max(a.workers), a.skew, a.repeat)
    if a.demo in ("montecarlo", "all"):
        demo_montecarlo(a.out, a.sims, a.workers, a.repeat, dist)
    if a.demo in ("chunks", "all"):
        demo_chunks(a.out, workers=max(a.workers), distributed=dist, repeat=a.repeat)


if __name__ == "__main__":
    main()
