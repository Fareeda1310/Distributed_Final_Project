"""
scaling_benchmark.py
====================

Scalability benchmark: Sequential vs Multiprocessing vs Dask for Degree Centrality and PageRank
on reproducible SYNTHETIC graphs of 20K ... 1M nodes. (``benchmark.py`` next to this file is the
older benchmark on the real 20K-node dataset; it is unchanged.)

Run from the project root (Windows: use a normal terminal, never inside Jupyter)::

    python -m graph_analytics.benchmarks.scaling_benchmark --sizes 20000 --workers 2 4 6
    python -m graph_analytics.benchmarks.scaling_benchmark --sizes 1000000 --workers 2 --repeats 1 --dry-run

Timing protocol (same as ``timed_runs.py`` - this runner CALLS it)
-------------------------------------------------------------------
Sequential and Multiprocessing are measured with ``timed_runs.run_cold`` / ``timed_runs.run_warm``
themselves (not re-implemented). Dask is measured with a protocol-identical implementation in this
file (``_cold_dask`` / ``_dask_warm_session`` / ``_warm_dask``) because ``timed_runs`` cannot pass
``--dask-memory-limit`` to ``create_cluster``. The definitions are therefore the ones of ``timed_runs``:

  COLD run   resources are created, used once and closed INSIDE the measurement.
               ``cold_startup_s``   create the Pool / LocalCluster AND prove every worker answers a probe
               ``cold_exec_s``      the algorithm only (``result.execution_time_seconds``)
               ``cold_shutdown_s``  close / terminate the resources
               ``cold_total_s``     wall clock from before startup until after shutdown
             Each Cold repeat uses a FRESH Pool / cluster, so the full lifecycle is in every sample.
  WARM run   resources exist and are verified ready BEFORE the measured window.
               ``warm_exec_*_s``    the algorithm only (``result.execution_time_seconds``)
               ``warm_total_s``     wall clock of the measured call (>= exec)
             All Warm repeats of one configuration share one resource, created/closed outside the window
             (its create/close seconds are in the metadata JSON, ``warm_sessions``, for transparency only).
  Sequential owns no resources: startup / shutdown are blank (never a made-up 0), and ONE set of repeats
             serves both Cold and Warm (identical operation; running it twice would only double the
             slowest part of a large experiment). This is the only deliberate difference in protocol.

Other differences from ``timed_runs`` (documented, not hidden):
  * ``--dask-memory-limit`` is passed to ``create_cluster``; ``timed_runs`` always uses Member 5's default.
  * ``--warmup-runs`` does not exist: like ``timed_runs`` (``warmup_runs=0``) there is no extra untimed run;
    the readiness probe imports the modules on every worker, and medians over ``--repeats`` damp first-call cost.
  * Speedups: ``speedup_warm = T_seq warm exec / T_mode warm exec``; ``speedup_cold = T_seq cold total /
    T_mode cold total``. Medians over ``--repeats`` are reported.

Resource safety (small RAM)
---------------------------
* Exactly ONE Pool / Dask cluster is alive at any time. A cluster is created per experiment configuration
  (algorithm x mode x workers x chunk), used, and closed (``finally``) before the next one starts. Nothing
  is cached or reused across configurations.
* Every configuration is isolated: an exception (including ``MemoryError``) in one configuration is
  recorded as a row with ``status=ERROR`` and the experiment continues with the next. A failed Sequential
  baseline marks the dependent parallel configurations ``SKIPPED`` (no correctness reference).
  Not isolated: a hard kill of the parent by the OS, and a hung worker (there is no per-configuration
  wall-clock timeout, only a readiness timeout). Rows already measured are flushed to the CSV immediately.
* Memory pre-flight is an ESTIMATE, never a guarantee: it (a) skips a whole size when the heuristic peak
  exceeds ~85% of currently available RAM, and (b) re-checks every configuration against the RAM that is
  free at that moment (resident graph already counted). ``--force`` disables both skips. Heuristic
  calibrated on one 100K-node measurement (~630 bytes/node at average degree 10).
* Worker counts >= the physical core count need ``--allow-saturation``.

Fairness rules
--------------
* ONE graph per size is generated (seeded ``generate_synthetic_graph``); its SHA-256 fingerprint is in
  every CSV row. Sequential is always run first: baseline and correctness reference.
* Every Cold and Warm result is compared with Sequential (max |difference|, PASS/FAIL; PageRank also needs
  the same iteration count, Degree Centrality identical integer degrees).

Output layout (new experiments only)
------------------------------------
``--output-dir`` (default ``graph_analytics/benchmarks/results/new/``, created automatically) is a BASE
directory. Every run creates its OWN fresh subfolder ``scaling_<YYYYmmdd_HHMMSS>`` (``_2``, ``_3`` ... on a
clash) holding ``scaling_results.csv``, ``scaling_comparison.md``, ``scaling_summary.md`` and
``scaling_metadata.json``. Files are opened in exclusive-create mode, so nothing can be overwritten.
``results/new/`` and any other folder below ``results/`` are allowed; the results root itself and
``old_results/`` / ``new_results/`` (and anything inside them) are refused. Exact paths are printed at the end.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import statistics
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from ..dask_analytics import degree_centrality_dask, load_infrastructure, pagerank_dask
from ..graph_builder import generate_synthetic_graph, graph_fingerprint
from ..pagerank import get_kernel
from ..timed_runs import RunTiming, TimedRun, close_pool, create_ready_pool, run_cold, run_warm, verify_dask_ready
from .scaling_report import build_comparison_md, build_summary_md

DC_TOLERANCE = 1e-12   # max |sequential - parallel| allowed for PASS (degree centrality)
PR_TOLERANCE = 1e-9    # same for PageRank scores
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "new"
ARCHIVED_DIR_NAMES = ("old_results", "new_results")   # existing archives: never an output location
CSV_NAME = "scaling_results.csv"
COMPARISON_NAME = "scaling_comparison.md"
SUMMARY_NAME = "scaling_summary.md"
METADATA_NAME = "scaling_metadata.json"
MEMORY_FRACTION = 0.85   # estimates must stay below this share of the RAM that is free right now

COLUMNS = [
    "algorithm", "mode", "nodes", "edges", "avg_degree", "workers", "chunk_size", "chunks", "repeats",
    "cold_startup_s", "cold_exec_s", "cold_shutdown_s", "cold_total_s",
    "warm_exec_median_s", "warm_exec_min_s", "warm_exec_max_s", "warm_total_s",
    "speedup_warm", "speedup_cold", "efficiency_warm", "efficiency_cold",
    "iterations", "converged", "max_abs_diff", "correct", "status", "error", "ready_workers",
    "graph_gen_s", "structure", "seed", "fingerprint", "parent_rss_mb", "ram_available_gb", "kernel",
]

# Runner mode names -> timed_runs mode names (the runner says "dask", timed_runs says "distributed").
_TIMED_MODE = {"sequential": "sequential", "multiprocessing": "multiprocessing", "dask": "distributed"}


# --------------------------------------------------------------------------- #
# System / safety helpers
# --------------------------------------------------------------------------- #

def _psutil():
    try:
        import psutil
        return psutil
    except ImportError:  # pragma: no cover
        return None


def system_info() -> Dict[str, Any]:
    ps = _psutil()
    info: Dict[str, Any] = {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "kernel": get_kernel(),
    }
    if ps is not None:
        info["physical_cpus"] = ps.cpu_count(logical=False)
        info["ram_total_gb"] = round(ps.virtual_memory().total / 2**30, 2)
        info["ram_available_gb"] = round(ps.virtual_memory().available / 2**30, 2)
    for mod in ("numpy", "dask", "distributed"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional
            info[mod] = None
    return info


def _graph_gb(nodes: int, avg_degree: float) -> float:
    return nodes * (150 + 48 * avg_degree) / 2**30


def estimate_peak_gb(nodes: int, avg_degree: float, max_workers: int) -> float:
    """
    Rough peak-memory ESTIMATE in GB (a heuristic, not a guarantee - see module docstring).

    parent: graph (~(150 + 48*avg_degree) bytes/node, = 630 at degree 10) x 2.5 for CSR copy,
            result dicts and the reference arrays;
    each worker process: ~300 MB interpreter/NumPy/Dask baseline + 2 x CSR arrays.
    Only one pool / cluster exists at a time, so ``max_workers`` is the largest single configuration.
    """
    graph = nodes * (150 + 48 * avg_degree)
    csr = nodes * 8 + nodes * avg_degree * 4
    per_worker = 300 * 2**20 + 2 * csr
    return (2.5 * graph + max_workers * per_worker) / 2**30


def estimate_config_gb(nodes: int, avg_degree: float, workers: int) -> float:
    """ESTIMATE of the memory one configuration adds on top of the graph that is already resident."""
    return max(estimate_peak_gb(nodes, avg_degree, workers) - _graph_gb(nodes, avg_degree), 0.0)


def _available_gb() -> Optional[float]:
    ps = _psutil()
    return ps.virtual_memory().available / 2**30 if ps else None


def _rss_mb() -> Optional[float]:
    ps = _psutil()
    return round(ps.Process().memory_info().rss / 2**20, 1) if ps else None


# --------------------------------------------------------------------------- #
# Correctness against the Sequential reference
# --------------------------------------------------------------------------- #

def _values(algorithm: str, graph, result):
    """Output vector in node order (NumPy float64) so comparisons are O(N) and cheap."""
    import numpy as np
    d = result.centrality if algorithm == "degree" else result.scores
    return np.fromiter((d[n] for n in graph.node_ids), dtype=np.float64, count=graph.num_nodes)


def _degrees(graph, result):
    import numpy as np
    return np.fromiter((result.degree[n] for n in graph.node_ids), dtype=np.int64, count=graph.num_nodes)


class Reference:
    """Sequential output kept as compact arrays; ``check`` compares any other result with it."""

    def __init__(self, algorithm: str, graph, seq_result):
        self.algorithm, self.graph = algorithm, graph
        self.vals = _values(algorithm, graph, seq_result)
        self.deg = _degrees(graph, seq_result) if algorithm == "degree" else None
        self.iters = getattr(seq_result, "iterations_run", None)
        self.tol = DC_TOLERANCE if algorithm == "degree" else PR_TOLERANCE

    def check(self, result) -> Tuple[float, bool]:
        import numpy as np
        vals = _values(self.algorithm, self.graph, result)
        diff = float(np.max(np.abs(vals - self.vals))) if len(vals) else 0.0
        ok = diff <= self.tol
        if self.algorithm == "degree":
            ok = ok and bool(np.array_equal(_degrees(self.graph, result), self.deg))
        else:
            ok = ok and result.iterations_run == self.iters
        return diff, ok


def _info_of(result) -> Dict[str, Any]:
    """The few small facts of a result that the CSV row needs (so the big result can be dropped)."""
    return {"chunk_size": getattr(result, "chunk_size", None), "chunks": getattr(result, "num_chunks", 1),
            "iterations": getattr(result, "iterations_run", ""), "converged": getattr(result, "converged", "")}


# --------------------------------------------------------------------------- #
# Resource lifecycle: ONE pool / cluster at a time, always closed in `finally`
# --------------------------------------------------------------------------- #

def _note(target: BaseException, other: BaseException) -> None:
    add = getattr(target, "add_note", None)
    if add is not None:
        add(f"additional error while closing resources: {type(other).__name__}: {other}")


def _open_dask(infra, workers: int, memory_limit: str, ready_timeout: float):
    """Create a cluster and prove every worker answers a probe (as ``timed_runs.create_ready_cluster``)."""
    cluster, client = infra.create_cluster(n_workers=workers, memory_limit=memory_limit)
    try:
        ready = verify_dask_ready(client, workers, ready_timeout)
    except BaseException as exc:      # readiness failed: do not leave the cluster running
        try:
            infra.close_cluster(cluster, client)
        except Exception as close_exc:  # noqa: BLE001
            _note(exc, close_exc)
        raise
    return cluster, client, ready


def _close_dask(infra, cluster, client, original: Optional[BaseException]) -> None:
    """Close; a close error is raised, unless another error is already in flight (then it is attached)."""
    try:
        infra.close_cluster(cluster, client)
    except Exception as exc:  # noqa: BLE001
        if original is None:
            raise
        _note(original, exc)


def _dask_call(algorithm: str, graph, client, workers: int, chunk: Optional[int], pr_kw: Dict[str, Any]):
    if algorithm == "degree":
        return degree_centrality_dask(graph, client=client, n_workers=workers, chunk_size=chunk)
    return pagerank_dask(graph, client=client, n_workers=workers, chunk_size=chunk, **pr_kw)


def _cold_dask(algorithm, graph, workers, chunk, pr_kw, infra, memory_limit, ready_timeout) -> TimedRun:
    """Cold Dask run, protocol of ``timed_runs.run_cold``: create+probe, run, close - all inside the window."""
    t_total = time.perf_counter()
    t = time.perf_counter()
    cluster, client, ready = _open_dask(infra, workers, memory_limit, ready_timeout)
    startup = time.perf_counter() - t
    original: Optional[BaseException] = None
    try:
        result = _dask_call(algorithm, graph, client, workers, chunk, pr_kw)
    except BaseException as exc:
        original = exc
        raise
    finally:
        t = time.perf_counter()
        try:
            _close_dask(infra, cluster, client, original)
        finally:
            shutdown = time.perf_counter() - t
    total = time.perf_counter() - t_total
    return TimedRun(result, RunTiming(
        run_kind="cold", algorithm=algorithm, mode="distributed", workers=result.num_processes,
        execution_seconds=result.execution_time_seconds, startup_seconds=startup, shutdown_seconds=shutdown,
        total_seconds=total, resources_created_here=True, ready_workers=ready))


def _warm_dask(algorithm, graph, client, workers, chunk, pr_kw, ready_timeout) -> TimedRun:
    """Warm Dask run, protocol of ``timed_runs.run_warm``: re-verify the caller's cluster, then time the call."""
    ready = verify_dask_ready(client, workers, ready_timeout)
    t = time.perf_counter()
    result = _dask_call(algorithm, graph, client, workers, chunk, pr_kw)
    window = time.perf_counter() - t
    return TimedRun(result, RunTiming(
        run_kind="warm", algorithm=algorithm, mode="distributed", workers=result.num_processes,
        execution_seconds=result.execution_time_seconds, startup_seconds=None, shutdown_seconds=None,
        total_seconds=window, resources_created_here=False, ready_workers=ready))


class _Env:
    """Settings every measurement needs (kept in one place so the call signatures stay short)."""

    def __init__(self, pr_kw, ready_timeout=60.0, dask_memory_limit="1GB", infra=None, session_log=None):
        self.pr_kw, self.ready_timeout = pr_kw, ready_timeout
        self.dask_memory_limit, self.infra = dask_memory_limit, infra
        self.session_log: List[Dict[str, Any]] = session_log if session_log is not None else []


def _algo_kw(algorithm: str, mode: str, chunk: Optional[int], env: _Env) -> Dict[str, Any]:
    kw: Dict[str, Any] = dict(env.pr_kw) if algorithm == "pagerank" else {}
    if mode != "sequential" and chunk is not None:
        kw["chunk_size"] = chunk
    return kw


def _cold_once(algorithm, mode, graph, workers, chunk, env: _Env) -> TimedRun:
    if mode == "dask":
        return _cold_dask(algorithm, graph, workers, chunk, env.pr_kw, env.infra, env.dask_memory_limit,
                          env.ready_timeout)
    return run_cold(algorithm, _TIMED_MODE[mode], graph, workers, ready_timeout=env.ready_timeout,
                    **_algo_kw(algorithm, mode, chunk, env))


@contextmanager
def _warm_session(algorithm, mode, workers, env: _Env) -> Iterator[Dict[str, Any]]:
    """
    Create ONE resource (Pool or cluster) for the Warm repeats of one configuration, verified ready, and
    close it afterwards (also on error). Creation/closing happen outside any measured window; their durations
    are only logged for transparency. A close failure after a clean body is raised.
    """
    session: Dict[str, Any] = {"pool": None, "client": None}
    t = time.perf_counter()
    if mode == "multiprocessing":
        session["pool"], _ = create_ready_pool(workers, env.ready_timeout)
    else:
        session["cluster"], session["client"], _ = _open_dask(env.infra, workers, env.dask_memory_limit,
                                                              env.ready_timeout)
    create_s = time.perf_counter() - t
    original: Optional[BaseException] = None
    try:
        yield session
    except BaseException as exc:
        original = exc
        raise
    finally:
        t = time.perf_counter()
        try:
            if mode == "multiprocessing":
                try:
                    close_pool(session["pool"], ok=original is None)
                except Exception as exc:  # noqa: BLE001
                    if original is None:
                        raise
                    _note(original, exc)
            else:
                _close_dask(env.infra, session["cluster"], session["client"], original)
        finally:
            env.session_log.append({"algorithm": algorithm, "mode": mode, "workers": workers,
                                    "create_s": create_s, "close_s": time.perf_counter() - t})


def _warm_once(algorithm, mode, graph, workers, chunk, session, env: _Env) -> TimedRun:
    if mode == "dask":
        return _warm_dask(algorithm, graph, session["client"], workers, chunk, env.pr_kw, env.ready_timeout)
    return run_warm(algorithm, "multiprocessing", graph, workers, pool=session["pool"],
                    ready_timeout=env.ready_timeout, **_algo_kw(algorithm, mode, chunk, env))


# --------------------------------------------------------------------------- #
# One experiment configuration
# --------------------------------------------------------------------------- #

def _med(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def _ratio(a: Optional[float], b: Optional[float]) -> float:
    return a / b if (a is not None and b) else float("nan")


def _base_row(algorithm, mode, graph, workers, chunk, repeats, meta) -> Dict[str, Any]:
    return {
        "algorithm": algorithm, "mode": mode, "nodes": graph.num_nodes, "edges": graph.num_edges,
        "avg_degree": round(2 * graph.num_edges / max(graph.num_nodes, 1), 3), "workers": workers,
        "chunk_size": chunk, "chunks": "", "repeats": repeats, "status": "OK", "error": "",
        "graph_gen_s": meta["graph_gen_s"], "structure": meta["structure"], "seed": meta["seed"],
        "fingerprint": meta["fingerprint"], "parent_rss_mb": _rss_mb(), "ram_available_gb": _round(_available_gb()),
        "kernel": get_kernel(),
    }


def _round(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(v, 2)


def _fill_timing(row, cold: List[RunTiming], warm: List[RunTiming], base: Optional[Tuple[float, float]]) -> None:
    row["cold_startup_s"] = _med([t.startup_seconds for t in cold])
    row["cold_exec_s"] = _med([t.execution_seconds for t in cold])
    row["cold_shutdown_s"] = _med([t.shutdown_seconds for t in cold])
    row["cold_total_s"] = _med([t.total_seconds for t in cold])
    execs = [t.execution_seconds for t in warm]
    row["warm_exec_median_s"], row["warm_exec_min_s"], row["warm_exec_max_s"] = statistics.median(execs), min(execs), max(execs)
    row["warm_total_s"] = _med([t.total_seconds for t in warm])
    p = max(int(row["workers"]), 1)
    seq_warm, seq_cold = base if base else (row["warm_exec_median_s"], row["cold_total_s"])
    row["speedup_warm"] = _ratio(seq_warm, row["warm_exec_median_s"])
    row["speedup_cold"] = _ratio(seq_cold, row["cold_total_s"])
    row["efficiency_warm"], row["efficiency_cold"] = row["speedup_warm"] / p, row["speedup_cold"] / p


def measure_sequential(algorithm: str, graph, repeats: int, meta, env: _Env):
    """
    Sequential baseline via ``timed_runs.run_cold`` (it owns no resources). ONE set of repeats serves both the
    Cold and the Warm columns (identical operation). Returns ``(row, Reference, (warm_base, cold_base))``.
    """
    timings: List[RunTiming] = []
    result = None
    for _ in range(repeats):
        result = None                       # drop the previous result BEFORE the next run (memory)
        gc.collect()
        run = _cold_once(algorithm, "sequential", graph, 1, None, env)
        result = run.result
        timings.append(run.timing)
        del run
    ref = Reference(algorithm, graph, result)
    row = _base_row(algorithm, "sequential", graph, 1, None, repeats, meta)
    row.update(_info_of(result))
    row["chunk_size"] = None
    _fill_timing(row, timings, timings, None)
    row["max_abs_diff"], row["correct"], row["ready_workers"] = 0.0, "PASS", 0
    return row, ref, (row["warm_exec_median_s"], row["cold_total_s"])


def measure_config(algorithm, mode, graph, workers, chunk, repeats, meta, ref: Reference,
                   base: Tuple[float, float], env: _Env) -> Dict[str, Any]:
    """
    Cold repeats (a fresh resource each), then Warm repeats (one resource shared by this configuration).
    Raises on any failure; the caller records it (failure isolation). Never two resources alive at once.
    """
    cold: List[RunTiming] = []
    warm: List[RunTiming] = []
    diffs: List[float] = []
    oks: List[bool] = []
    info: Dict[str, Any] = {}
    ready = 0
    for _ in range(repeats):
        gc.collect()
        run = _cold_once(algorithm, mode, graph, workers, chunk, env)
        d, ok = ref.check(run.result)
        diffs.append(d), oks.append(ok)
        info, ready = _info_of(run.result), run.timing.ready_workers
        cold.append(run.timing)
        del run
    with _warm_session(algorithm, mode, workers, env) as session:
        for _ in range(repeats):
            gc.collect()
            run = _warm_once(algorithm, mode, graph, workers, chunk, session, env)
            d, ok = ref.check(run.result)
            diffs.append(d), oks.append(ok)
            info = _info_of(run.result)
            warm.append(run.timing)
            del run
    row = _base_row(algorithm, mode, graph, workers, chunk, repeats, meta)
    row.update(info)
    _fill_timing(row, cold, warm, base)
    row["max_abs_diff"], row["correct"], row["ready_workers"] = max(diffs), "PASS" if all(oks) else "FAIL", ready
    return row


def _problem_row(algorithm, mode, graph_or_n, workers, chunk, repeats, meta, status: str, message: str) -> Dict[str, Any]:
    """A row for a configuration that produced no measurement (status ERROR or SKIPPED)."""
    n = getattr(graph_or_n, "num_nodes", graph_or_n)
    edges = getattr(graph_or_n, "num_edges", "")
    row = {c: "" for c in COLUMNS}
    row.update({"algorithm": algorithm, "mode": mode, "nodes": n, "edges": edges, "workers": workers,
                "chunk_size": chunk, "repeats": repeats, "correct": status, "status": status,
                "error": " ".join(str(message).split())[:300], "structure": meta.get("structure", ""),
                "seed": meta.get("seed", ""), "fingerprint": meta.get("fingerprint", ""),
                "ram_available_gb": _round(_available_gb()), "kernel": get_kernel()})
    return row


def config_memory_check(nodes: int, avg_degree: float, workers: int, force: bool) -> Tuple[bool, float, Optional[float]]:
    """Per-configuration pre-flight against the RAM free NOW. Returns (ok, estimate_gb, available_gb)."""
    est, avail = estimate_config_gb(nodes, avg_degree, workers), _available_gb()
    return (force or avail is None or est <= MEMORY_FRACTION * avail), est, avail


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def _casefolded(path: Path) -> Tuple[str, ...]:
    return tuple(part.casefold() for part in path.parts)     # Windows paths are case-insensitive


def _reject_archived(base: Path) -> None:
    """
    Refuse the results ROOT itself and the archived folders (``old_results`` / ``new_results``) together with
    everything inside them. Any other folder below ``results/`` - in particular ``results/new/`` - is allowed.
    """
    resolved = Path(base).resolve()
    root = RESULTS_DIR.resolve()
    got = _casefolded(resolved)
    if got == _casefolded(root):
        raise ValueError(f"{resolved} is the results root; new results must go to a sub-folder such as "
                         f"{DEFAULT_OUTPUT_DIR}")
    for name in ARCHIVED_DIR_NAMES:
        guarded = _casefolded(root / name)
        if got[:len(guarded)] == guarded:
            raise ValueError(f"{resolved} is inside the archived results ({root / name}); new results must go "
                             f"to a different directory (default: {DEFAULT_OUTPUT_DIR})")


def prepare_run_dir(base: Path, stamp: Optional[str] = None) -> Path:
    """
    Create the base output directory if needed and return a NEW, empty experiment subfolder in it
    (``exist_ok=False`` for the subfolder, so an existing folder with earlier results is never reused).
    """
    base = Path(base)
    _reject_archived(base)
    base.mkdir(parents=True, exist_ok=True)
    stamp = stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    for attempt in range(1, 1000):
        run_dir = base / (f"scaling_{stamp}" if attempt == 1 else f"scaling_{stamp}_{attempt}")
        try:
            run_dir.mkdir()
            return run_dir
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a unique experiment folder in {base}")


def _write_new(path: Path, text: str) -> None:
    """Write a file that must not exist yet (exclusive create): an existing file is never overwritten."""
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


class CsvSink:
    """Append rows immediately (flush), writing the header once. Opened exclusively: never overwrites."""

    def __init__(self, path: Path):
        self.path = path
        self.rows: List[Dict[str, Any]] = []   # kept in memory too, for the Markdown reports
        self._fh = open(path, "x", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=COLUMNS, extrasaction="ignore")
        self._w.writeheader()
        self._fh.flush()

    def write(self, row: Dict[str, Any]) -> None:
        self.rows.append(row)
        self._w.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _fmt(v: Any) -> str:
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.3e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"
    return str(v)


def _print_row(r: Dict[str, Any]) -> None:
    head = f"  {r['algorithm']:<7} {r['mode']:<15} n={r['nodes']:<8} P={r['workers']:<2} "
    if r.get("status", "OK") != "OK":
        print(f"{head}{r['status']}: {r['error']}", flush=True)
        return
    print(f"{head}cold total={_fmt(r['cold_total_s'])}s (start={_fmt(r['cold_startup_s'])} "
          f"exec={_fmt(r['cold_exec_s'])} stop={_fmt(r['cold_shutdown_s'])}) warm exec={_fmt(r['warm_exec_median_s'])}s "
          f"speedup(warm/cold)={_fmt(r['speedup_warm'])}/{_fmt(r['speedup_cold'])} "
          f"diff={_fmt(r['max_abs_diff'])} {r['correct']}", flush=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _pos_int(text: str) -> int:
    v = int(text)
    if v < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return v


def _chunk_arg(text: str) -> Optional[int]:
    return None if text.lower() in ("auto", "none") else _pos_int(text)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("Timing protocol")[0].strip(),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", nargs="+", type=_pos_int, default=[20000], help="node counts (default: 20000)")
    ap.add_argument("--avg-degree", type=float, default=10.0, help="average degree (default 10 = the real dataset's)")
    ap.add_argument("--structure", choices=["random", "power_law", "community"], default="random")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--algorithms", nargs="+", choices=["degree", "pagerank"], default=["degree", "pagerank"])
    ap.add_argument("--modes", nargs="+", choices=["multiprocessing", "dask"], default=["multiprocessing", "dask"],
                    help="parallel modes to run (sequential always runs: it is the baseline)")
    ap.add_argument("--workers", nargs="+", type=_pos_int, default=[2, 4], help="process / Dask worker counts")
    ap.add_argument("--chunk-sizes", nargs="+", type=_chunk_arg, default=[None],
                    help="nodes per task; 'auto' = one chunk per worker (default)")
    ap.add_argument("--repeats", type=_pos_int, default=3, help="Cold and Warm runs per configuration; medians reported")
    ap.add_argument("--damping", type=float, default=0.85)
    ap.add_argument("--max-iterations", type=_pos_int, default=100)
    ap.add_argument("--tolerance", type=float, default=1e-6)
    ap.add_argument("--dask-memory-limit", default="1GB",
                    help="per-Dask-worker memory limit passed to create_cluster (Member 5's default: 1GB)")
    ap.add_argument("--ready-timeout", type=float, default=60.0,
                    help="seconds allowed for the 'all workers answer a probe' check (default 60)")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                    help="BASE directory for new results (created if missing). Each run writes into its own "
                         "new subfolder scaling_<timestamp>/ so nothing is overwritten "
                         f"(default: {DEFAULT_OUTPUT_DIR})")
    ap.add_argument("--output", default=None, help=argparse.SUPPRESS)   # removed; kept only to explain why
    ap.add_argument("--dry-run", action="store_true", help="print the plan + memory estimate and exit")
    ap.add_argument("--force", action="store_true", help="run a size / configuration even if its memory estimate is too high")
    ap.add_argument("--allow-saturation", action="store_true",
                    help="allow worker counts >= the physical core count")
    return ap


def _run_configs(algorithm, graph, args, modes, meta, env: _Env, sink: CsvSink, problems: List[Dict[str, Any]]) -> None:
    """Sequential baseline, then every parallel configuration - each one isolated from the others."""
    n = graph.num_nodes
    try:
        row, ref, base = measure_sequential(algorithm, graph, args.repeats, meta, env)
    except Exception as exc:  # noqa: BLE001 - recorded, experiment continues
        row = _problem_row(algorithm, "sequential", graph, 1, None, args.repeats, meta, "ERROR",
                           f"{type(exc).__name__}: {exc}")
        sink.write(row), _print_row(row), problems.append(row)
        ref = base = None
    else:
        sink.write(row), _print_row(row)
    gc.collect()

    for mode in modes:
        for w in args.workers:
            for chunk in args.chunk_sizes:
                if ref is None:
                    row = _problem_row(algorithm, mode, graph, w, chunk, args.repeats, meta, "SKIPPED",
                                       "no Sequential reference (the baseline failed)")
                else:
                    ok, est, avail = config_memory_check(n, args.avg_degree, w, args.force)
                    if not ok:
                        row = _problem_row(algorithm, mode, graph, w, chunk, args.repeats, meta, "SKIPPED",
                                           f"memory estimate ~{est:.2f} GB > {MEMORY_FRACTION:.0%} of the "
                                           f"{avail:.2f} GB free now (an estimate; --force overrides)")
                    else:
                        try:
                            row = measure_config(algorithm, mode, graph, w, chunk, args.repeats, meta, ref, base, env)
                        except Exception as exc:  # noqa: BLE001 - includes MemoryError; resources already closed
                            row = _problem_row(algorithm, mode, graph, w, chunk, args.repeats, meta, "ERROR",
                                               f"{type(exc).__name__}: {exc}")
                if row["status"] != "OK":
                    problems.append(row)
                sink.write(row), _print_row(row)
                gc.collect()
    del ref


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output is not None:
        print("ERROR: --output (a file prefix) and --overwrite no longer exist: results are written to a fresh "
              "subfolder of --output-dir so existing results are never replaced.")
        return 2
    info = system_info()
    physical = info.get("physical_cpus") or (os.cpu_count() or 1)
    modes = list(args.modes)
    max_w = max(args.workers)

    print("=" * 78)
    print("Graph Analytics SCALING benchmark (synthetic graphs)")
    print("=" * 78)
    for k, v in info.items():
        print(f"  {k}: {v}")
    if max_w >= physical and not args.allow_saturation:
        print(f"\nERROR: --workers includes {max_w} but this machine has {physical} physical cores; the parent process "
              f"and the OS need CPU too. Use fewer workers or pass --allow-saturation.")
        return 2
    available = _available_gb()

    plan: List[Tuple[int, float, bool]] = []
    print("\nPlan (memory figures are ESTIMATES, not guarantees; one pool/cluster is alive at a time):")
    for n in args.sizes:
        est = estimate_peak_gb(n, args.avg_degree, max_w)
        ok = available is None or est <= MEMORY_FRACTION * available or args.force
        plan.append((n, est, ok))
        print(f"  n={n:>9,}  est. peak ~{est:.2f} GB (available {available and round(available, 2)} GB)  "
              f"-> {'RUN' if ok else 'SKIP (use --force to override)'}")
    print(f"  algorithms={args.algorithms} modes=['sequential']+{modes} workers={args.workers} "
          f"chunks={args.chunk_sizes} repeats={args.repeats} (Cold and Warm) structure={args.structure} seed={args.seed}")
    if args.dry_run:
        print("\n--dry-run: nothing generated or executed.")
        return 0

    try:
        run_dir = prepare_run_dir(Path(args.output_dir))
    except (ValueError, OSError) as exc:
        print(f"\nERROR: cannot prepare the output directory: {exc}")
        return 2
    csv_path, json_path = run_dir / CSV_NAME, run_dir / METADATA_NAME
    comparison_path, summary_path = run_dir / COMPARISON_NAME, run_dir / SUMMARY_NAME
    print(f"\nOutput directory: {run_dir.resolve()}")
    sink = CsvSink(csv_path)
    meta_log: Dict[str, Any] = {"system": info, "args": vars(args), "started": datetime.now().isoformat(),
                                "sizes": [], "warm_sessions": [], "skipped_sizes": [], "problems": []}
    env = _Env(dict(damping=args.damping, max_iterations=args.max_iterations, tolerance=args.tolerance),
               ready_timeout=args.ready_timeout, dask_memory_limit=args.dask_memory_limit,
               session_log=meta_log["warm_sessions"])
    problems: List[Dict[str, Any]] = []

    if "dask" in modes:
        try:
            env.infra = load_infrastructure()     # only the package handle: NO cluster is created here
        except ImportError as exc:
            print(f"\nNOTE: Dask skipped - {exc}")
            modes = [m for m in modes if m != "dask"]

    try:
        for n, est, ok in plan:
            if not ok:
                meta_log["skipped_sizes"].append({"nodes": n, "estimate_gb": est})
                continue
            print(f"\n>>> n={n:,}: generating graph ...", flush=True)
            t = time.perf_counter()
            try:
                graph = generate_synthetic_graph(n, avg_degree=args.avg_degree, seed=args.seed,
                                                 structure=args.structure)
                gen_s = time.perf_counter() - t
                fp = graph_fingerprint(graph)
            except Exception as exc:  # noqa: BLE001 - this size fails, the next one still runs
                row = _problem_row("all", "-", n, "", None, args.repeats, {}, "ERROR",
                                   f"graph generation failed: {type(exc).__name__}: {exc}")
                sink.write(row), _print_row(row), problems.append(row)
                gc.collect()
                continue
            meta = {"graph_gen_s": gen_s, "structure": args.structure, "seed": args.seed, "fingerprint": fp}
            meta_log["sizes"].append({"nodes": n, "edges": graph.num_edges, "graph_gen_s": gen_s, "fingerprint": fp})
            print(f"    {graph.num_nodes:,} nodes, {graph.num_edges:,} edges, generated in {gen_s:.2f}s, "
                  f"fingerprint {fp[:16]}...", flush=True)
            for algorithm in args.algorithms:
                _run_configs(algorithm, graph, args, modes, meta, env, sink, problems)
            del graph
            gc.collect()
    finally:
        sink.close()
        meta_log["problems"] = [{k: r[k] for k in ("algorithm", "mode", "nodes", "workers", "chunk_size", "status",
                                                   "error")} for r in problems]
        meta_log["finished"] = datetime.now().isoformat()
        written = [csv_path]
        for path, build in (
            (json_path, lambda: json.dumps(meta_log, indent=2, default=str)),
            (comparison_path, lambda: build_comparison_md(sink.rows)),
            (summary_path, lambda: build_summary_md(sink.rows, info, vars(args), meta_log["skipped_sizes"])),
        ):
            try:   # a reporting problem must never hide the measurements that were already saved
                _write_new(path, build())
                written.append(path)
            except Exception as exc:  # noqa: BLE001
                print(f"WARNING: could not write {path.name}: {exc}")
        print(f"\nExperiment output directory: {run_dir.resolve()}")
        for path in written:
            print(f"  {path.resolve()}")
    if problems:
        print(f"\nNOTE: {len(problems)} configuration(s) produced no measurement (ERROR/SKIPPED) - see the CSV, "
              f"scaling_summary.md and scaling_metadata.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
