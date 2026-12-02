"""
Monte Carlo benchmark: produces the numbers and charts for the report.

    python run_monte_carlo_benchmark.py                       # 100K, 1M, 10M  x  3 modes
    python run_monte_carlo_benchmark.py --sizes 100000 1000000 --workers 2 4
    python run_monte_carlo_benchmark.py --experiment chunks   # chunk-size study
    python run_monte_carlo_benchmark.py --experiment accuracy # error vs number of simulations
    python run_monte_carlo_benchmark.py --experiment all

Outputs (folder ./results/monte_carlo):
    environment.json                  CPU, RAM, OS, Python / numpy / dask versions, BLAS threads
    monte_carlo_<experiment>.csv      one row per run
    charts/monte_carlo_*.png          charts

Every number comes from a real run on the machine that executes this script; nothing is
pre-filled. For the project-wide report (all three algorithms, speed-up / efficiency /
utilisation / task-distribution charts and the PDF) use the shared suite:
    python -m experiment_manager.benchmark_suite --engine monte_carlo --preset project --repeat 3
"""

import monte_carlo  # noqa: F401  (must come before numpy)

import argparse
import json
import os
import platform
import sys

import numpy as np
import pandas as pd

from monte_carlo import (
    SimulationConfig,
    run_simulation,
    load_market_data,
    analytic_moments,
    flatten_result,
    compare_results,
)

OUT_DIR = os.path.join("results", "monte_carlo")
CHART_DIR = os.path.join(OUT_DIR, "charts")


def parse_args():
    cores = os.cpu_count() or 1
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--experiment", choices=["modes", "chunks", "accuracy", "scheduling", "all"],
                        default="modes")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100_000, 1_000_000, 10_000_000])
    parser.add_argument("--workers", type=int, nargs="+", default=sorted({2, cores}))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[1_000, 10_000, 50_000, 100_000, 500_000])
    parser.add_argument("--repeats", type=int, default=3, help="timing repetitions (median is reported)")
    parser.add_argument("--horizon", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def config(args, **kwargs):
    base = dict(chunk_size=args.chunk_size, seed=args.seed, horizon_days=args.horizon)
    base.update(kwargs)
    return SimulationConfig(**base)


def median_run(market, cfg, repeats, client=None):
    """Repeat a run and keep the median-time result (all repeats give identical statistics)."""

    runs = [run_simulation(market, cfg, client=client) for _ in range(repeats)]
    runs.sort(key=lambda r: r["performance"]["execution_time"])
    return runs[len(runs) // 2]


def save_environment(args):
    """Record the machine and library versions next to the results."""

    import dask
    import distributed
    import psutil

    info = {
        "cpu": platform.processor() or platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "dask": dask.__version__,
        "distributed": distributed.__version__,
        "blas_threads_per_process": monte_carlo.max_blas_threads(),
        "blas_libraries": [list(x) for x in monte_carlo.blas_thread_info()],
        "arguments": vars(args),
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "environment.json")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"saved {path}  ({info['logical_cores']} logical cores, {info['ram_gb']} GB RAM)")
    return info


def save(df, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"monte_carlo_{name}.csv")
    df.to_csv(path, index=False)
    print(f"\nsaved {path}")
    return path


def plot(df, name, x, y_list, titles, group="mode", logx=False, logy=False):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - charts skipped")
        return

    fig, axes = plt.subplots(1, len(y_list), figsize=(5.2 * len(y_list), 4))
    axes = np.atleast_1d(axes)

    for ax, y, title in zip(axes, y_list, titles):
        for label, part in df.groupby(group):
            part = part.sort_values(x)
            ax.plot(part[x], part[y], marker="o", label=str(label))

        ax.set_title(title)
        ax.set_xlabel(x)
        ax.grid(alpha=0.3)
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")

    axes[0].legend()
    fig.tight_layout()
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, f"monte_carlo_{name}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


# ----------------------------------------------------------------------------

def experiment_modes(args, market):
    from distributed_infrastructure import create_cluster, close_cluster

    results = []

    for n in args.sizes:
        print(f"\n=== N = {n:,} simulations ===")
        results.append(median_run(market, config(args, n_simulations=n, mode="sequential"), args.repeats))

        for w in args.workers:
            results.append(median_run(
                market, config(args, n_simulations=n, mode="multiprocessing", n_workers=w), args.repeats))

        for w in args.workers:
            cluster, client = create_cluster(n_workers=w)        # one cluster per worker count
            try:
                results.append(median_run(
                    market, config(args, n_simulations=n, mode="distributed", n_workers=w),
                    args.repeats, client=client))
            finally:
                close_cluster(cluster, client)

        for r in results[-(1 + 2 * len(args.workers)):]:
            p = r["performance"]
            print(f"  {r['config']['mode']:<16} workers={p['n_workers']:<2d} time={p['execution_time']:8.2f}s "
                  f"overhead={p['communication_overhead']:6.2f}s peak_mem={p['peak_memory_mb']:7.0f}MB")

    df = pd.DataFrame(compare_results(results))
    df["label"] = df["mode"] + "-" + df["n_workers"].astype(str)
    save(df, "modes")

    show = ["n_simulations", "mode", "n_workers", "execution_time", "speedup", "efficiency",
            "communication_overhead", "peak_memory_mb", "var95_usd", "probability_of_loss", "diff_mean_return"]
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:,.4g}"))

    for n, part in df.groupby("n_simulations"):
        plot(part, f"modes_{n}", "n_workers", ["execution_time", "speedup", "efficiency", "peak_memory_mb"],
             [f"Execution time (s), N={n:,}", "Speed-up", "Parallel efficiency", "Peak memory (MB)"])


def experiment_chunks(args, market):
    from distributed_infrastructure import create_cluster, close_cluster

    n = args.sizes[len(args.sizes) // 2] if len(args.sizes) > 1 else args.sizes[0]
    w = args.workers[-1]
    rows = []

    cluster, client = create_cluster(n_workers=w)

    try:
        for chunk in args.chunk_sizes:
            for mode in ("multiprocessing", "distributed"):
                cfg = config(args, n_simulations=n, mode=mode, n_workers=w, chunk_size=chunk)
                r = median_run(market, cfg, max(1, args.repeats - 1), client=client if mode == "distributed" else None)
                row = flatten_result(r)
                rows.append(row)
                print(f"  chunk={chunk:>8,d} {mode:<16} tasks={row['n_chunks']:>6d} time={row['execution_time']:7.2f}s "
                      f"overhead={row['communication_overhead']:6.2f}s ({row['overhead_fraction']:.0%}) "
                      f"data={row['result_bytes'] / 1e6:7.1f}MB")
    finally:
        close_cluster(cluster, client)

    df = pd.DataFrame(rows)
    save(df, "chunks")
    plot(df, "chunks", "chunk_size", ["execution_time", "communication_overhead", "peak_memory_mb", "n_chunks"],
         ["Total time (s)", "Overhead (s)", "Peak memory (MB)", "Number of tasks"], logx=True)


def experiment_scheduling(args, market):
    from distributed_infrastructure import create_cluster, close_cluster

    n = args.sizes[len(args.sizes) // 2] if len(args.sizes) > 1 else args.sizes[0]
    w = args.workers[-1]
    rows = []

    cluster, client = create_cluster(n_workers=w)

    try:
        for skew in (0.0, 4.0):
            for scheduling in ("static", "dynamic"):
                cfg = config(args, n_simulations=n, mode="distributed", n_workers=w, chunk_size=n // (w * 8),
                             scheduling=scheduling, skew=skew)
                r = median_run(market, cfg, args.repeats, client=client)
                row = flatten_result(r)
                rows.append(row)
                print(f"  skew={skew:<4} {scheduling:<8} time={row['execution_time']:7.2f}s "
                      f"load_imbalance={row['load_imbalance']:.2f}")
    finally:
        close_cluster(cluster, client)

    save(pd.DataFrame(rows), "scheduling")


def experiment_accuracy(args, market):
    exact = analytic_moments(market, args.horizon)
    reference = run_simulation(market, config(args, n_simulations=max(args.sizes) * 2, seed=999))["statistics"]
    rows = []

    for n in args.sizes:
        errors, var_values = [], []

        for seed in range(10):                                   # 10 independent repetitions
            s = run_simulation(market, config(args, n_simulations=n, seed=seed))["statistics"]
            errors.append(s["mean_return"] - exact["mean_return"])
            var_values.append(s["var"]["0.95"]["usd"])

        row = {
            "n_simulations": n,
            "rmse_mean_return": float(np.sqrt(np.mean(np.square(errors)))),
            "se_mean_return_reported": s["se_mean_return"],
            "se_prob_loss_reported": s["se_probability_of_loss"],
            "var95_usd_mean": float(np.mean(var_values)),
            "var95_usd_std_across_seeds": float(np.std(var_values, ddof=1)),
            "var95_usd_reference": reference["var"]["0.95"]["usd"],
        }
        rows.append(row)
        print(f"  N={n:>10,d} RMSE(mean)={row['rmse_mean_return']:.2e} "
              f"VaR95 spread across seeds=${row['var95_usd_std_across_seeds']:,.0f}")

    df = pd.DataFrame(rows)
    save(df, "accuracy")
    df["mode"] = "error"
    plot(df, "accuracy", "n_simulations", ["rmse_mean_return", "var95_usd_std_across_seeds"],
         ["RMSE of mean return", "VaR95 spread across seeds ($)"], logx=True, logy=True)


def main():
    args = parse_args()
    market = load_market_data()
    save_environment(args)
    print("analytic mean/std:", analytic_moments(market, args.horizon))

    chosen = ["modes", "chunks", "accuracy", "scheduling"] if args.experiment == "all" else [args.experiment]
    runners = {"modes": experiment_modes, "chunks": experiment_chunks,
               "accuracy": experiment_accuracy, "scheduling": experiment_scheduling}

    for name in chosen:
        print(f"\n################ experiment: {name} ################")
        runners[name](args, market)


if __name__ == "__main__":
    main()
