"""
scaling_report.py
=================

Builds the two Markdown reports of a scaling experiment from the rows the runner measured
(``scaling_benchmark.py``). Pure functions: rows in, text out - nothing is measured or invented here,
every number is copied from a row or is plain arithmetic on rows (ratios of two measured values).

* :func:`build_comparison_md`  -> ``scaling_comparison.md``  (Cold and Warm tables, ranked separately)
* :func:`build_summary_md`     -> ``scaling_summary.md``     (speedup / efficiency / scaling analysis)

Cold and Warm (the protocol of ``graph_analytics/timed_runs.py``, which the runner calls)
-------------------------------------------------------------------------------------------
* Cold  = ``cold_total_s`` = wall clock of create + readiness probe + algorithm + close, with a FRESH Pool /
  cluster for every repeat. Its parts: ``cold_startup_s``, ``cold_exec_s``, ``cold_shutdown_s``.
* Warm  = ``warm_exec_median_s`` = the algorithm only, on a resource that already existed and was verified
  ready before the measured window (one resource shared by the repeats of a configuration).
* Sequential owns no resources: startup / shutdown are ``n/a`` and one set of repeats serves both tables.
* Rows with ``status`` ERROR / SKIPPED have no measurement: they are listed separately and never ranked.
The only deviation from ``timed_runs``: Dask clusters are created with the runner's ``--dask-memory-limit``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

MODE_LABEL = {"sequential": "Sequential", "multiprocessing": "Multiprocessing", "dask": "Distributed (Dask)"}
ALGO_LABEL = {"degree": "Degree Centrality", "pagerank": "PageRank"}


def _blank(v: Any) -> bool:
    return v is None or v == "" or (isinstance(v, float) and math.isnan(v))


def _f(v: Any, digits: int = 4) -> str:
    """Seconds / ratios with fixed decimals; missing values are 'n/a', never a made-up 0."""
    if _blank(v):
        return "n/a"
    v = float(v)
    if digits == 3 and v != 0 and abs(v) < 1e-3:      # tiny ratios (speedups) must not round to a fake 0.000
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _ok(row: Dict[str, Any]) -> bool:
    return row.get("correct") == "PASS"


def _measured(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rows that carry a measurement (status OK; rows without a status column count as OK)."""
    return [r for r in rows if r.get("status", "OK") in ("OK", "", None)]


def _problems(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if r.get("status", "OK") not in ("OK", "", None)]


def _problem_lines(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Markdown bullets for configurations that produced no measurement (ERROR / SKIPPED)."""
    out = []
    for r in _problems(rows):
        n = f"{int(r['nodes']):,}" if str(r.get("nodes", "")).strip() not in ("", "None") else "?"
        out.append(f"- **{r['status']}** - {ALGO_LABEL.get(r['algorithm'], r['algorithm'])}, {_label(r)}, "
                   f"P={r.get('workers', '')}, n={n}: {r.get('error', '')}")
    return out


def _label(row: Dict[str, Any]) -> str:
    return MODE_LABEL.get(row["mode"], row["mode"])


def _group(rows: Sequence[Dict[str, Any]]) -> Dict[Tuple[int, str], List[Dict[str, Any]]]:
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((int(r["nodes"]), r["algorithm"]), []).append(r)
    return dict(sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])))


def _table(headers: Sequence[str], body: Iterable[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return lines


# --------------------------------------------------------------------------- #
# scaling_comparison.md
# --------------------------------------------------------------------------- #

def _ranked_section(kind: str, rows: Sequence[Dict[str, Any]]) -> List[str]:
    metric_key = "cold_total_s" if kind == "cold" else "warm_exec_median_s"
    metric_name = "Cold total" if kind == "cold" else "Warm execution"
    out: List[str] = []
    for (nodes, algo), group in _group(_measured(rows)).items():
        ranked = sorted(group, key=lambda r: float(r[metric_key]))
        eligible = [r for r in ranked if _ok(r)]
        best = eligible[0] if len(eligible) > 1 else None
        out.append(f"### {ALGO_LABEL.get(algo, algo)} - {nodes:,} nodes")
        out.append("")
        body = []
        for rank, r in enumerate(ranked, start=1):
            mark = " *" if r is best else ""
            if kind == "cold":
                seq = r["mode"] == "sequential"
                body.append([rank, _label(r) + mark, r["workers"], _f(r["chunk_size"], 0),
                             "n/a" if seq else _f(r["cold_startup_s"]), _f(r["cold_exec_s"]),
                             "n/a" if seq else _f(r["cold_shutdown_s"]), _f(r["cold_total_s"]),
                             _f(r["speedup_cold"], 3), r["correct"]])
            else:
                body.append([rank, _label(r) + mark, r["workers"], _f(r["chunk_size"], 0),
                             _f(r["warm_exec_median_s"]), _f(r["warm_total_s"]), _f(r["speedup_warm"], 3),
                             r["correct"]])
        headers = (["Rank", "Mode", "Workers", "Chunk", "Startup (s)", "Execution (s)", "Shutdown (s)",
                    "Total (s)", "Speedup (cold)", "Correct"] if kind == "cold" else
                   ["Rank", "Mode", "Workers", "Chunk", "Execution (s)", "Window (s)", "Speedup (warm)",
                    "Correct"])
        out += _table(headers, body)
        out.append("")
        if best is not None:
            out.append(f"Best by {metric_name} time: **{_label(best)}**, {best['workers']} worker(s) "
                       f"({_f(best[metric_key])} s).")
        elif len(ranked) > 1:
            out.append("Best: no comparison (fewer than two configurations passed the correctness check).")
        else:
            out.append("Best: no comparison (only one configuration has data).")
        failed = [r for r in ranked if not _ok(r)]
        if failed:
            out.append("")
            out.append("**Correctness FAILED** for: " + ", ".join(
                f"{_label(r)} (P={r['workers']}, max diff {_f(r['max_abs_diff'], 3)})" for r in failed)
                + ". These rows are excluded from 'best'.")
        out.append("")
    return out


def build_comparison_md(rows: Sequence[Dict[str, Any]], title: str = "Scaling experiment") -> str:
    lines = [f"# {title}: Cold and Warm comparison", ""]
    if not rows:
        lines += ["No measurements were recorded (the run produced no rows).", ""]
        return "\n".join(lines)
    lines += [
        "All times are medians over the repeats, in seconds. Cold and Warm are ranked **separately** and "
        "never against each other. `*` marks the best correct configuration of a table.",
        "",
        "**Definitions (the protocol of `timed_runs.py`, which the runner calls)**",
        "",
        "- **Cold** = Total = Startup + Execution + Shutdown (+ small bookkeeping), as wall clock. Startup = create the "
        "Pool / Dask cluster **and** prove every worker answers a probe; Shutdown = close it. Every Cold repeat "
        "uses a fresh Pool / cluster, so the whole resource lifecycle is in every sample. Sequential owns no "
        "resources (`n/a`, not 0).",
        "- **Warm** = Execution only, on a resource that already existed and was verified ready before the "
        "measured window; the repeats of one configuration share that resource. Window = wall clock of the "
        "measured call (>= Execution).",
        "- Warm is not 'faster' by itself: the resource cost was simply paid outside the measured window.",
        "- Sequential: one set of repeats serves both tables (identical operation, no resources).",
        "- Only deviation from `timed_runs.py`: Dask clusters are created with the runner's "
        "`--dask-memory-limit`.",
        "",
        "## Cold Run Comparison",
        "",
    ]
    lines += _ranked_section("cold", rows)
    lines += ["## Warm Run Comparison", ""]
    lines += _ranked_section("warm", rows)
    problem = _problem_lines(rows)
    if problem:
        lines += ["## Configurations without a measurement", "",
                  "These configurations failed or were skipped; they are not ranked and not part of any 'best'.",
                  ""] + problem + [""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# scaling_summary.md
# --------------------------------------------------------------------------- #

def _config_key(r: Dict[str, Any]) -> Tuple[str, str, int, Any]:
    return (r["algorithm"], r["mode"], int(r["workers"]), r.get("chunk_size"))


def build_summary_md(rows: Sequence[Dict[str, Any]], info: Optional[Dict[str, Any]] = None,
                     args: Optional[Dict[str, Any]] = None, skipped: Optional[Sequence[Dict[str, Any]]] = None,
                     title: str = "Scaling experiment") -> str:
    lines = [f"# {title}: speedup and scaling summary", ""]
    if not rows:
        lines += ["No measurements were recorded (the run produced no rows).", ""]
        return "\n".join(lines)

    # ---- settings -------------------------------------------------------------------------------
    lines += ["## Experiment settings", ""]
    if args:
        for key in ("sizes", "algorithms", "modes", "workers", "chunk_sizes", "repeats", "structure",
                    "avg_degree", "seed", "damping", "max_iterations", "tolerance"):
            if key in args:
                lines.append(f"- {key}: {args[key]}")
    if info:
        lines.append("- machine: " + ", ".join(f"{k}={info[k]}" for k in
                                              ("platform", "python", "logical_cpus", "physical_cpus",
                                               "ram_total_gb", "kernel") if k in info))
    if skipped:
        lines.append("- skipped sizes (memory pre-flight): " + ", ".join(f"{s['nodes']:,}" for s in skipped))
    lines.append("")

    all_rows, rows = list(rows), _measured(rows)
    problem = _problem_lines(all_rows)

    # ---- correctness -----------------------------------------------------------------------------
    failed = [r for r in rows if not _ok(r)]
    lines += ["## Correctness against Sequential", "",
              f"{len(rows) - len(failed)} of {len(rows)} measured configurations PASS."]
    if failed:
        lines.append("FAILED: " + "; ".join(
            f"{ALGO_LABEL.get(r['algorithm'], r['algorithm'])} {_label(r)} P={r['workers']} "
            f"n={int(r['nodes']):,} (max diff {_f(r['max_abs_diff'], 3)})" for r in failed))
    lines.append("")
    if problem:
        lines += ["## Configurations without a measurement", "",
                  "Failed or skipped configurations (isolated: the experiment continued with the next one).", ""]
        lines += problem + [""]

    # ---- speedup table ---------------------------------------------------------------------------
    lines += ["## Speedup and efficiency vs Sequential", "",
              "Speedup = T_sequential / T_mode (warm = Warm execution basis, cold = Cold total basis); "
              "efficiency = speedup / workers. A value below 1 means slower than Sequential.", ""]
    body = []
    for r in sorted(rows, key=lambda r: (r["algorithm"], int(r["nodes"]), r["mode"], int(r["workers"]),
                                         str(r.get("chunk_size")))):
        if r["mode"] == "sequential":
            continue
        body.append([ALGO_LABEL.get(r["algorithm"], r["algorithm"]), f"{int(r['nodes']):,}", _label(r),
                     r["workers"], _f(r["chunk_size"], 0), _f(r["speedup_warm"], 3), _f(r["speedup_cold"], 3),
                     _f(r["efficiency_warm"], 3), _f(r["efficiency_cold"], 3), r["correct"]])
    if body:
        lines += _table(["Algorithm", "Nodes", "Mode", "Workers", "Chunk", "Speedup (warm)", "Speedup (cold)",
                         "Efficiency (warm)", "Efficiency (cold)", "Correct"], body)
    else:
        lines.append("No parallel configuration was measured (Sequential only).")
    lines.append("")

    # ---- best per group --------------------------------------------------------------------------
    lines += ["## Best parallel configuration per graph", ""]
    best_lines = []
    for (nodes, algo), group in _group(rows).items():
        par = [r for r in group if r["mode"] != "sequential" and _ok(r)]
        if not par:
            best_lines.append(f"- {ALGO_LABEL.get(algo, algo)}, {nodes:,} nodes: no correct parallel result.")
            continue
        be = max(par, key=lambda r: float(r["speedup_warm"]))
        bt = max(par, key=lambda r: float(r["speedup_cold"]))
        verdict = ("faster than Sequential" if float(bt["speedup_cold"]) > 1.0
                   else "no parallel configuration beat Sequential in a Cold run")
        best_lines.append(
            f"- {ALGO_LABEL.get(algo, algo)}, {nodes:,} nodes: best warm speedup {_f(be['speedup_warm'], 3)} "
            f"({_label(be)}, P={be['workers']}); best cold speedup {_f(bt['speedup_cold'], 3)} "
            f"({_label(bt)}, P={bt['workers']}) - {verdict}.")
    lines += best_lines + [""]

    # ---- scaling with graph size -----------------------------------------------------------------
    lines += ["## Scaling with graph size (median Warm execution time)", ""]
    by_cfg: Dict[Tuple[str, str, int, Any], List[Dict[str, Any]]] = {}
    for r in rows:
        by_cfg.setdefault(_config_key(r)[:3], []).append(r)
    size_body = []
    for (algo, mode, workers), grp in sorted(by_cfg.items()):
        grp = sorted(grp, key=lambda r: int(r["nodes"]))
        for prev, cur in zip(grp, grp[1:]):
            t0, t1 = float(prev["warm_exec_median_s"]), float(cur["warm_exec_median_s"])
            n_ratio = int(cur["nodes"]) / int(prev["nodes"])
            t_ratio = t1 / t0 if t0 > 0 else float("nan")
            size_body.append([ALGO_LABEL.get(algo, algo), MODE_LABEL.get(mode, mode), workers,
                              f"{int(prev['nodes']):,} -> {int(cur['nodes']):,}", f"x{n_ratio:.2f}",
                              _f(t0), _f(t1), "n/a" if math.isnan(t_ratio) else f"x{t_ratio:.2f}"])
    if size_body:
        lines += _table(["Algorithm", "Mode", "Workers", "Nodes", "Nodes growth", "Exec before (s)",
                         "Exec after (s)", "Time growth"], size_body)
        lines += ["", "Time growth is the ratio of two measured medians; compare it with the node growth "
                      "(equal = linear scaling)."]
    else:
        lines.append("Only one graph size was measured, so no size-scaling analysis is possible.")
    lines.append("")

    # ---- scaling with workers --------------------------------------------------------------------
    lines += ["## Scaling with worker count", ""]
    wl = []
    by_w: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}
    for r in rows:
        if r["mode"] != "sequential":
            by_w.setdefault((r["algorithm"], int(r["nodes"]), r["mode"]), []).append(r)
    for (algo, nodes, mode), grp in sorted(by_w.items()):
        grp = sorted(grp, key=lambda r: int(r["workers"]))
        counts = sorted({int(r["workers"]) for r in grp})
        if len(counts) < 2:
            continue
        lo = min((r for r in grp if int(r["workers"]) == counts[0]), key=lambda r: float(r["warm_exec_median_s"]))
        hi = min((r for r in grp if int(r["workers"]) == counts[-1]), key=lambda r: float(r["warm_exec_median_s"]))
        wl.append(f"- {ALGO_LABEL.get(algo, algo)}, {nodes:,} nodes, {MODE_LABEL.get(mode, mode)}: warm exec "
                  f"{_f(lo['warm_exec_median_s'])} s at P={counts[0]} -> {_f(hi['warm_exec_median_s'])} s at P={counts[-1]} "
                  f"(speedup {_f(hi['speedup_warm'], 3)} vs {_f(lo['speedup_warm'], 3)}).")
    lines += wl if wl else ["Only one worker count was measured, so no worker-scaling analysis is possible."]
    lines.append("")

    lines += ["## Notes", "",
              "- Cold / Warm definitions are in `scaling_comparison.md` (protocol of `timed_runs.py`; Dask clusters "
              "use the runner's `--dask-memory-limit`).",
              "- Memory pre-flight figures are estimates, not guarantees; a configuration can still fail "
              "(recorded as ERROR) or be skipped (SKIPPED).",
              "- Every row's fingerprint (CSV) proves all modes ran on the same graph.",
              "- Numbers are medians of the configured repeats; min/max of Warm execution are in the CSV.", ""]
    return "\n".join(lines)
