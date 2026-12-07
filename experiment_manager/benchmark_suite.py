"""
Benchmarking suite: runs sequential + multiprocessing + distributed for several
worker counts (scalability test), then writes CSV, charts and a PDF report.

    python -m experiment_manager.benchmark_suite --engine monte_carlo --preset quick
    python -m experiment_manager.benchmark_suite --engine graph --algorithm pagerank --sizes 5000 20000 --workers 1 2 4
    python -m experiment_manager.benchmark_suite --engine monte_carlo --preset project --repeat 3
    python -m experiment_manager.benchmark_suite --engine kmeans --sizes 100000 --workers 3 5 --chunk-size 20000

Presets: quick = small and fast (check that everything works),
         project = the sizes required by the project description.
"""

import argparse
import os

from .manager import ExperimentConfig, ExperimentManager

PRESETS = {
    "quick": {"monte_carlo": [20_000, 100_000], "graph": [500, 2_000], "kmeans": [10_000]},
    "project": {"monte_carlo": [100_000, 1_000_000, 10_000_000],
                "graph": [5_000, 20_000, 50_000], "kmeans": [10_000, 100_000, 1_000_000]},
}


MIN_REPETITIONS = 3      # fewer repetitions give no variance estimate (the report shows min-max and the median)


def common_chunk_size(size, workers):
    """One chunk size for every configuration of a data size: the largest worker count gets one chunk per worker."""
    return max(1, -(-int(size) // max(1, max(workers))))


def build_suite(engine, sizes, workers, modes=("multiprocessing", "distributed"),
                algorithm=None, repetitions=MIN_REPETITIONS, chunk_size=None, seed=42):
    """List of configs: for every size one sequential baseline, then every
    parallel mode with every worker count.

    Comparable by construction (K-Means): every config of a data size, the sequential baseline included, gets the
    SAME chunk size (``chunk_size``, or ``common_chunk_size`` when none is given), so the report matches the
    baseline by chunk size instead of falling back to "fastest sequential run (different chunk size)". Other
    engines keep the engine default unless a chunk size is given. Every config repeats ``repetitions`` times."""
    configs = []
    for size in sizes:
        chunk = chunk_size if (chunk_size is not None or engine != "kmeans") else common_chunk_size(size, workers)
        base = dict(engine=engine, data_size=size, algorithm=algorithm, repetitions=repetitions,
                    chunk_size=chunk, seed=seed)
        configs.append(ExperimentConfig(mode="sequential", n_workers=1, **base))
        for mode in modes:
            for w in workers:
                configs.append(ExperimentConfig(mode=mode, n_workers=w, **base))
    return configs


def run_suite(manager, configs, progress=print):
    def show(i, total, cfg):
        if progress:
            progress(f"[{i}/{total}] {cfg.engine} {cfg.algorithm or ''} {cfg.mode} "
                     f"workers={cfg.n_workers} size={cfg.data_size:,}")
    return manager.run_many(configs, progress=show)


def write_report(manager, experiments, out_dir):
    """CSV (history + comparison), charts and PDF. Returns the paths."""
    from performance import analysis, charts

    from .comparison import comparable_records

    os.makedirs(out_dir, exist_ok=True)
    ids = [e["id"] for e in experiments]
    paths = {"history_csv": manager.export_csv(os.path.join(out_dir, "experiments.csv"), ids)}
    # same population as manager.compare(): completed, not fault-injected, valid records
    records = comparable_records(manager._experiments(ids))
    if records:
        df = manager.compare(ids)
        paths["comparison_csv"] = analysis.export_csv(df, os.path.join(out_dir, "comparison.csv"))
        paths["charts"] = charts.generate_all_charts(df, records, os.path.join(out_dir, "charts"))
        with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
            f.write(analysis.summary_markdown(df) + "\n")
    paths["pdf"] = manager.export_pdf(os.path.join(out_dir, "report.pdf"), ids)
    return paths


def main():
    p = argparse.ArgumentParser(description="Benchmark suite (Member 7)")
    p.add_argument("--engine", default="monte_carlo", choices=["monte_carlo", "graph", "kmeans"])
    p.add_argument("--algorithm", default=None, help="graph: pagerank | degree | bfs | shortest_path")
    p.add_argument("--preset", choices=list(PRESETS), default="quick")
    p.add_argument("--sizes", type=int, nargs="+", help="overrides the preset sizes")
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--modes", nargs="+", default=["multiprocessing", "distributed"])
    p.add_argument("--repeat", type=int, default=MIN_REPETITIONS,
                   help=f"repetitions of every experiment (default {MIN_REPETITIONS}; fewer than that have no "
                        "variance estimate)")
    p.add_argument("--chunk-size", type=int, default=None,
                   help="one chunk size for ALL modes incl. sequential (K-Means default: size / largest worker count)")
    p.add_argument("--results", default="results", help="folder of the experiment history")
    p.add_argument("--out", default=os.path.join("results", "benchmark"))
    a = p.parse_args()

    algorithm = a.algorithm or ("pagerank" if a.engine == "graph" else None)
    sizes = a.sizes or PRESETS[a.preset][a.engine]
    if a.repeat < MIN_REPETITIONS:
        print(f"warning: --repeat {a.repeat} < {MIN_REPETITIONS}: no variance estimate for these experiments")
    configs = build_suite(a.engine, sizes, a.workers, a.modes, algorithm, a.repeat, chunk_size=a.chunk_size)
    print(f"{len(configs)} experiments")

    manager = ExperimentManager(a.results)
    experiments = run_suite(manager, configs)
    failed = [e for e in experiments if e["status"] == "failed"]
    paths = write_report(manager, experiments, a.out)
    print(f"\ndone: {len(experiments) - len(failed)} ok, {len(failed)} failed")
    for e in failed:
        print("  FAILED:", e["name"], e["error"])
    print("saved:", {k: v for k, v in paths.items() if k != "charts"}, f"+ {len(paths.get('charts', {}))} charts")


if __name__ == "__main__":
    main()
