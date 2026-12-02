"""
compare_timing.py
=================

Runs Degree Centrality and PageRank in Sequential / Multiprocessing / Distributed mode, once as a
Cold Run and once as a Warm Run, and prints two SEPARATE tables built from the measured numbers.

    python -m graph_analytics.compare_timing                         # 10 000 nodes, 2 workers
    python -m graph_analytics.compare_timing --nodes 100000 --workers 4
    python -m graph_analytics.compare_timing --warmup-runs 1         # untimed run before each Warm run

Nothing is hard-coded: every cell is a ``time.perf_counter()`` reading from the run. A mode that
fails is shown as FAILED with its error (printed in full below the tables); the other modes still run.
Cold and Warm are ranked separately and never against each other.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .timed_runs import ALGORITHMS, MODES, RunTiming, TimedRun, WarmResources, run_cold, run_warm

ALGO_LABEL = {"degree": "Degree Centrality", "pagerank": "PageRank"}
MODE_LABEL = {"sequential": "Sequential", "multiprocessing": "Multiprocessing", "distributed": "Distributed"}
HEADERS = ["Algorithm", "Mode", "Startup Time", "Execution Time", "Shutdown Time", "Total Time", "Workers"]


@dataclass
class Cell:
    """Outcome of one (algorithm, mode, kind): a measurement, an error, or nothing."""
    timing: Optional[RunTiming] = None
    error: Optional[str] = None
    matches_sequential: Optional[bool] = None


def _secs(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def rank_key(timing: RunTiming) -> float:
    """Cold ranks by total (the whole lifecycle); Warm ranks by execution (the only thing measured)."""
    return timing.total_seconds if timing.run_kind == "cold" else timing.execution_seconds


def _rows(kind: str, cells: Dict[tuple, Cell]) -> List[List[str]]:
    rows: List[List[str]] = []
    for algo in ALGORITHMS:
        ok = sorted((m for m in MODES if cells.get((algo, m)) and cells[(algo, m)].timing),
                    key=lambda m: rank_key(cells[(algo, m)].timing))
        order = ok + [m for m in MODES if m not in ok]
        best = ok[0] if len(ok) > 1 else None   # "best" needs something to be better than
        for rank, mode in enumerate(order, start=1):
            cell = cells.get((algo, mode))
            label = MODE_LABEL[mode]
            if cell is not None and cell.timing is not None:
                t = cell.timing
                mark = " *" if mode == best else ""
                rows.append([ALGO_LABEL[algo], f"{rank}. {label}{mark}", _secs(t.startup_seconds),
                             _secs(t.execution_seconds), _secs(t.shutdown_seconds),
                             _secs(t.total_seconds), str(t.workers)])
            elif cell is not None and cell.error is not None:
                rows.append([ALGO_LABEL[algo], f"-  {label}", "FAILED", "FAILED", "FAILED", "FAILED", "-"])
            else:
                rows.append([ALGO_LABEL[algo], f"-  {label}", "no data", "no data", "no data", "no data", "-"])
    return rows


def format_table(title: str, headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Plain-ASCII table (renders the same in Windows Terminal, cmd.exe and PowerShell, any code page)."""
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(str(c).ljust(w) if i < 2 else str(c).rjust(w)
                                  for i, (c, w) in enumerate(zip(cells, widths))) + " |"

    out = [title, sep, line(headers), sep]
    previous = None
    for r in rows:
        if previous is not None and r[0] != previous:
            out.append(sep)
        out.append(line(r))
        previous = r[0]
    out.append(sep)
    return "\n".join(out)


def render_comparison(kind: str, cells: Dict[tuple, Cell]) -> str:
    """Table + notes for one run kind ('cold' | 'warm'), derived only from ``cells``."""
    title = "Cold Run Comparison" if kind == "cold" else "Warm Run Comparison"
    parts = [format_table(title, HEADERS, _rows(kind, cells))]
    bests = []
    for algo in ALGORITHMS:
        ok = [(rank_key(cells[(algo, m)].timing), m) for m in MODES
              if cells.get((algo, m)) and cells[(algo, m)].timing]
        if len(ok) > 1:
            bests.append(f"{ALGO_LABEL[algo]}: {MODE_LABEL[min(ok)[1]]} ({min(ok)[0]:.4f} s)")
        elif len(ok) == 1:
            bests.append(f"{ALGO_LABEL[algo]}: no comparison (only {MODE_LABEL[ok[0][1]]} has data)")
        else:
            bests.append(f"{ALGO_LABEL[algo]}: no data")
    metric = "Total Time" if kind == "cold" else "Execution Time"
    parts.append(f"Best mode by {metric} (* in the table) - " + "; ".join(bests))
    if kind == "cold":
        parts.append("Cold: resources are created, used once and closed inside the measurement. "
                     "Startup includes proving every worker answers a probe task.")
    else:
        parts.append("Warm: the Pool / Cluster and its workers were created and verified BEFORE the "
                     "measurement, so Startup/Shutdown are n/a here. Warm is not 'faster' by magic: the "
                     "resource cost was simply paid outside the measured window.")
    parts.append("n/a = not part of this measurement (e.g. Sequential owns no resources).  "
                 "Times in seconds.  Cold and Warm are ranked separately.")
    mism = [f"{ALGO_LABEL[a]}/{MODE_LABEL[m]}" for (a, m), c in cells.items()
            if c.timing and c.matches_sequential is False]
    if mism:
        parts.append("WARNING: results differ from Sequential for: " + ", ".join(mism))
    errs = [f"  - {ALGO_LABEL[a]} / {MODE_LABEL[m]}: {c.error.splitlines()[-1] if c.error else ''}"
            for (a, m), c in cells.items() if c.error]
    if errs:
        parts.append("Failures (full traceback printed below):\n" + "\n".join(errs))
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Correctness guard: timing must not change what the algorithms compute
# --------------------------------------------------------------------------- #

def results_match(algorithm: str, reference, other, tol: float = 1e-12) -> bool:
    if algorithm == "degree":
        return reference.degree == other.degree and reference.centrality == other.centrality
    if reference.iterations_run != other.iterations_run:
        return False
    return max(abs(reference.scores[k] - other.scores[k]) for k in reference.scores) <= tol


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def collect(graph, workers: int, warmup_runs: int = 0, modes: Sequence[str] = MODES,
            errors_out: Optional[List[str]] = None):
    """Run every (algorithm, mode) cold and warm. Returns ``(cold_cells, warm_cells)``."""
    cold: Dict[tuple, Cell] = {}
    warm: Dict[tuple, Cell] = {}
    reference: Dict[str, object] = {}

    def record(store, algo, mode, fn):
        try:
            timed: TimedRun = fn()
        except Exception as exc:  # noqa: BLE001 - shown, never swallowed
            store[(algo, mode)] = Cell(error=f"{type(exc).__name__}: {exc}")
            if errors_out is not None:
                errors_out.append(f"[{algo}/{mode}] " + "".join(traceback.format_exception(exc)))
            return
        if mode == "sequential":
            reference.setdefault(algo, timed.result)
        ref = reference.get(algo)
        match = None if ref is None or mode == "sequential" else results_match(algo, ref, timed.result)
        store[(algo, mode)] = Cell(timing=timed.timing, matches_sequential=match)

    for algo in ALGORITHMS:                                   # ---- Cold: own resources every run
        for mode in modes:
            record(cold, algo, mode, lambda a=algo, m=mode: run_cold(a, m, graph, workers))

    with WarmResources(workers, [m for m in modes if m != "sequential"]) as res:   # ---- Warm
        for mode, err in res.errors.items():                 # resource itself could not be built
            for algo in ALGORITHMS:
                warm[(algo, mode)] = Cell(error=f"{type(err).__name__}: {err}")
            if errors_out is not None:
                errors_out.append(f"[warm resources/{mode}] " + "".join(traceback.format_exception(err)))
        for algo in ALGORITHMS:
            for mode in modes:
                if (algo, mode) in warm:
                    continue
                kw = {}
                if mode == "multiprocessing":
                    kw["pool"] = res.pool
                elif mode == "distributed":
                    kw["client"] = res.client
                record(warm, algo, mode,
                       lambda a=algo, m=mode, k=kw: run_warm(a, m, graph, workers,
                                                             warmup_runs=warmup_runs, **k))
    return cold, warm


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cold vs Warm timing comparison for Member 3 algorithms.")
    ap.add_argument("--nodes", type=int, default=10_000, help="synthetic graph size (default 10000)")
    ap.add_argument("--avg-degree", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--warmup-runs", type=int, default=0, help="untimed runs before each Warm run")
    ap.add_argument("--no-distributed", action="store_true", help="skip the Dask mode")
    args = ap.parse_args(argv)

    from .graph_builder import generate_synthetic_graph

    graph = generate_synthetic_graph(args.nodes, avg_degree=args.avg_degree, seed=args.seed)
    modes = [m for m in MODES if not (args.no_distributed and m == "distributed")]
    print(f"Graph: {graph.num_nodes} nodes, {graph.num_edges} edges (synthetic, seed={args.seed}); "
          f"workers={args.workers}; warmup_runs={args.warmup_runs}\n")
    errors: List[str] = []
    cold, warm = collect(graph, args.workers, args.warmup_runs, modes, errors)
    print(render_comparison("cold", cold), "\n")
    print(render_comparison("warm", warm))
    if errors:
        print("\n==== Error details ====", file=sys.stderr)
        for e in errors:
            print(e, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
