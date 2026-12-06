"""Tests for the performance package.   Run from the project root:

    python -m pytest performance -v
"""

import time

import pytest
from performance.adapters import MEASUREMENT_SCHEMA

from performance import (
    PerformanceMonitor, profile_call, speedup, efficiency, karp_flatt, amdahl_max_speedup,
    load_imbalance, coefficient_of_variation, worker_utilization, communication_overhead,
    task_statistics, assign_tasks, estimated_makespan, skewed_costs, cpu_task,
    run_static, run_dynamic, compare_scheduling, make_record,
)


# ----------------------------------------------------------------------------- metrics
def test_speedup_and_efficiency():
    assert speedup(10, 2) == 5
    assert efficiency(10, 2, 5) == 1.0
    assert efficiency(10, 5, 4) == 0.5


@pytest.mark.parametrize("bad", [(0, 1), (1, 0), (-1, 1)])
def test_speedup_rejects_bad_times(bad):
    with pytest.raises(ValueError):
        speedup(*bad)


def test_efficiency_rejects_bad_workers():
    for w in (0, -2, 1.5, True):
        with pytest.raises(ValueError):
            efficiency(10, 2, w)


def test_karp_flatt_and_amdahl():
    assert karp_flatt(4, 4) == pytest.approx(0.0)          # perfect speedup: no serial part
    assert karp_flatt(1, 4) == pytest.approx(1.0)          # no speedup: fully serial
    assert amdahl_max_speedup(0.0, 8) == pytest.approx(8)
    assert amdahl_max_speedup(1.0, 8) == pytest.approx(1)
    with pytest.raises(ValueError):
        amdahl_max_speedup(1.5, 4)


def test_load_imbalance_and_cv():
    assert load_imbalance([2, 2, 2, 2]) == 1.0
    assert load_imbalance({"a": 4, "b": 1, "c": 1}) == pytest.approx(2.0)
    assert load_imbalance([]) == 1.0
    assert coefficient_of_variation([3, 3, 3]) == 0.0
    assert coefficient_of_variation([1, 3]) == pytest.approx(0.5)


def test_utilization_and_overhead():
    assert worker_utilization([5, 10], 10) == [0.5, 1.0]
    assert worker_utilization({"w": 20}, 10) == {"w": 1.0}      # capped at 100 %
    with pytest.raises(ValueError):
        worker_utilization([1], 0)
    overhead, fraction = communication_overhead(10.0, [4, 4, 4, 4], 2)
    assert overhead == pytest.approx(2.0) and fraction == pytest.approx(0.2)
    assert communication_overhead(1.0, [10], 2) == (0.0, 0.0)   # never negative


def test_task_statistics():
    s = task_statistics([1, 2, 3])
    assert s["count"] == 3 and s["total"] == 6 and s["mean"] == 2 and s["min"] == 1 and s["max"] == 3
    assert task_statistics([])["count"] == 0


# ----------------------------------------------------------------------------- assignment
def test_assign_is_a_partition():
    costs = skewed_costs(23, skew=5)
    for strategy in ("block", "round_robin", "lpt"):
        groups = assign_tasks(23, 4, strategy, costs)
        assert sorted(i for g in groups for i in g) == list(range(23))
        assert len(groups) == 4


def test_lpt_balances_better_than_block():
    costs = skewed_costs(100, skew=8)
    block = estimated_makespan(assign_tasks(100, 4, "block"), costs)
    lpt = estimated_makespan(assign_tasks(100, 4, "lpt", costs), costs)
    assert lpt < block
    assert lpt <= 1.05 * sum(costs) / 4            # LPT is close to the ideal


def test_assign_errors():
    with pytest.raises(ValueError):
        assign_tasks(10, 0)
    with pytest.raises(ValueError):
        assign_tasks(10, 2, "magic")
    with pytest.raises(ValueError):
        assign_tasks(10, 2, "lpt")                 # lpt needs costs


# ----------------------------------------------------------------------------- real execution
def test_static_and_dynamic_give_same_results():
    payloads = [2_000 + 500 * i for i in range(12)]
    expected = [cpu_task(p) for p in payloads]
    for run in (lambda: run_static(cpu_task, payloads, 2, "block"),
                lambda: run_static(cpu_task, payloads, 2, "round_robin"),
                lambda: run_dynamic(cpu_task, payloads, 2)):
        r = run()
        assert r["results"] == expected
        assert r["completed_tasks"] == 12 and r["failed_tasks"] == 0
        assert len(r["task_records"]) == 12
        assert set(r["worker_busy"]) == {0, 1}
        assert r["load_imbalance"] >= 1.0


def _bad_task(x):
    if x == 3:
        raise RuntimeError("boom")
    return x


def test_failed_task_is_counted_not_fatal():
    for r in (run_static(_bad_task, list(range(6)), 2, "block"),
              run_dynamic(_bad_task, list(range(6)), 2)):
        assert r["failed_tasks"] == 1 and r["completed_tasks"] == 5
        assert r["results"][3] is None and r["results"][4] == 4


def test_static_block_is_really_static():
    r = run_static(cpu_task, [1_000] * 8, 2, "block")
    assert {t["worker"] for t in r["task_records"] if t["task_id"] < 4} == {0}
    assert {t["worker"] for t in r["task_records"] if t["task_id"] >= 4} == {1}


def test_compare_scheduling_structure():
    costs = skewed_costs(16, skew=4, base=3_000)
    out = compare_scheduling(cpu_task, costs, 2, costs=costs)
    assert [row["strategy"] for row in out["table"]] == ["block", "round_robin", "lpt", "dynamic"]
    assert out["table"][0]["improvement"] == pytest.approx(1.0)       # baseline
    assert out["best"] in {"block", "round_robin", "lpt", "dynamic"}


# ----------------------------------------------------------------------------- monitor
def test_monitor_collects_samples_and_counters():
    monitor = PerformanceMonitor(interval=0.02, total_tasks=4)
    with monitor:
        for i in range(4):
            time.sleep(0.05)
            monitor.task_done(failed=(i == 3))
        snap = monitor.snapshot()
    assert snap["completed_tasks"] == 3 and snap["failed_tasks"] == 1
    assert snap["progress_percent"] == 100.0
    s = monitor.summary()
    assert s["elapsed"] >= 0.2 and s["peak_memory_mb"] > 0
    assert len(monitor.samples) >= 3
    assert {"cpu_percent", "ram_mb", "active_workers", "progress_percent"} <= set(monitor.samples[0])


def test_monitor_snapshot_requires_start():
    with pytest.raises(RuntimeError):
        PerformanceMonitor().snapshot()


def test_monitor_custom_worker_counter():
    with PerformanceMonitor(interval=0.02, workers_fn=lambda: 7) as m:
        time.sleep(0.05)
    assert m.summary()["max_active_workers"] == 7


def test_profile_call_returns_result_and_perf():
    result, perf = profile_call(cpu_task, 200_000, interval=0.02)
    assert result == cpu_task(200_000)
    assert perf["execution_time"] > 0 and perf["peak_memory_mb"] > 0


# ----------------------------------------------------------------------------- records / analysis
def _records():
    return [
        make_record("demo", "sequential", 1, 1000, 8.0, peak_memory_mb=100),
        make_record("demo", "multiprocessing", 2, 1000, 4.5, peak_memory_mb=180),
        make_record("demo", "multiprocessing", 4, 1000, 2.5, peak_memory_mb=260),
        make_record("demo", "distributed", 4, 1000, 3.2, peak_memory_mb=420),
        make_record("demo", "sequential", 1, 10000, 80.0),
    ]


def test_make_record_validation_and_extra():
    r = make_record("e", "distributed", 2, 10, 1.5, foo=1)
    assert r["extra"] == {"foo": 1, "measurement_schema": MEASUREMENT_SCHEMA} and r["chunk_size"] is None
    with pytest.raises(ValueError):
        make_record("e", "gpu", 1, 10, 1.0)


def test_build_comparison_speedup_and_efficiency():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison, summary_markdown
    df = build_comparison(_records())
    row = df[(df["mode"] == "multiprocessing") & (df["n_workers"] == 4)].iloc[0]
    assert row["speedup"] == pytest.approx(8.0 / 2.5)
    assert row["efficiency"] == pytest.approx(8.0 / 2.5 / 4)
    seq = df[(df["mode"] == "sequential") & (df["data_size"] == 1000)].iloc[0]
    assert seq["speedup"] == pytest.approx(1.0)
    assert "multiprocessing" in summary_markdown(df)


def test_repetitions_are_averaged():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    recs = [make_record("e", "sequential", 1, 10, 2.0), make_record("e", "sequential", 1, 10, 4.0)]
    df = build_comparison(recs)
    assert len(df) == 1 and df.iloc[0]["execution_time"] == pytest.approx(3.0)
    assert df.iloc[0]["repetitions"] == 2


def test_export_csv_and_charts(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from performance import analysis, charts
    df = analysis.build_comparison(_records())
    assert (tmp_path / "out.csv").exists() is False
    analysis.export_csv(df, str(tmp_path / "out.csv"))
    assert (tmp_path / "out.csv").stat().st_size > 0

    made = [
        charts.plot_execution_time(df, str(tmp_path / "t.png"), "demo", 1000),
        charts.plot_speedup(df, str(tmp_path / "s.png"), "demo", 1000),
        charts.plot_efficiency(df, str(tmp_path / "e.png"), "demo", 1000),
        charts.plot_scalability(df, str(tmp_path / "sc.png"), "demo"),
        charts.plot_memory(df, str(tmp_path / "m.png"), "demo", 1000),
        charts.plot_worker_utilization({"worker_utilization": {0: 0.9, 1: 0.5}, "load_imbalance": 1.3},
                                       str(tmp_path / "u.png")),
        charts.plot_task_distribution({"task_times": [0.1, 0.2, 0.2, 0.4]}, str(tmp_path / "d.png")),
    ]
    assert all(tmp_path.joinpath(p).stat().st_size > 1000 for p in made)


# ----------------------------------------------------------------------------- adapters (other engines)
def test_graph_adapter_and_profile():
    pytest.importorskip("pandas")
    from graph_analytics import build_graph_from_edges, pagerank_sequential
    from performance import record_from_graph_result

    nodes = list(range(1, 51))
    edges = [(i, i % 50 + 1, 1.0) for i in nodes] + [(i, (i * 7) % 50 + 1, 1.0) for i in nodes]
    graph = build_graph_from_edges(nodes, edges)
    result, perf = profile_call(pagerank_sequential, graph, interval=0.02)
    rec = record_from_graph_result(result, data_size=50, perf=perf)
    assert rec["engine"] == "graph_analytics" and rec["mode"] == "sequential"
    assert rec["n_workers"] == 1 and rec["execution_time"] > 0 and rec["peak_memory_mb"] > 0


def test_monte_carlo_adapter():
    pytest.importorskip("pandas")
    import monte_carlo                                    # noqa: F401  (before numpy users)
    from monte_carlo import SimulationConfig, run_simulation, generate_synthetic_market
    from performance import record_from_monte_carlo

    market = generate_synthetic_market(n_assets=5, seed=1)[0]
    cfg = SimulationConfig(n_simulations=20_000, chunk_size=5_000, n_workers=2,
                           mode="multiprocessing", seed=1)
    rec = record_from_monte_carlo(run_simulation(market, cfg))
    assert rec["engine"] == "monte_carlo" and rec["mode"] == "multiprocessing"
    assert rec["data_size"] == 20_000 and rec["n_tasks"] == 4
    assert rec["completed_tasks"] == 4 and len(rec["task_times"]) == 4


# ============================================================================= audit fixes (F-02 ... F-16)
import math
import multiprocessing as mp
import os
from types import SimpleNamespace


def _rec(mode, workers, t, **kw):
    return make_record("e", mode, workers, 1000, t, **kw)


def _raw(mode, workers, t, **kw):
    """A record as an OLD result file could contain it (bypasses make_record validation)."""
    r = _rec(mode, workers, 1.0, **kw)
    r["execution_time"] = t
    return r


# ---- F-02: invalid values ------------------------------------------------------
@pytest.mark.parametrize("bad_time", [0, -1, float("nan"), float("inf")])
def test_make_record_rejects_bad_time(bad_time):
    with pytest.raises(ValueError):
        make_record("e", "multiprocessing", 2, 10, bad_time)


@pytest.mark.parametrize("mode,workers", [("multiprocessing", 0), ("distributed", -3), ("sequential", 8),
                                          ("multiprocessing", 1.5), ("multiprocessing", True)])
def test_make_record_rejects_bad_workers(mode, workers):
    with pytest.raises(ValueError):
        make_record("e", mode, workers, 10, 1.0)


def test_make_record_rejects_bad_status():
    with pytest.raises(ValueError):
        _rec("distributed", 2, 1.0, status="weird")


def test_build_comparison_never_crashes_on_bad_records():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    records = [_raw("sequential", 1, 0.0), _raw("multiprocessing", 2, 1.0),
               _raw("multiprocessing", 4, float("inf")), _raw("distributed", 2, float("nan")),
               _rec("sequential", 1, 2.0), _rec("multiprocessing", 2, 1.0)]
    df = build_comparison(records)
    good = df[(df["mode"] == "multiprocessing") & (df["n_workers"] == 2)].iloc[0]
    assert good["speedup"] == pytest.approx(2.0)
    assert df.attrs["excluded"] == 3


# ---- F-05: partial runs, outliers, baselines ------------------------------------
def test_partial_failed_and_fault_injected_runs_are_excluded():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    records = [_rec("sequential", 1, 4.0), _rec("multiprocessing", 2, 2.0),
               _rec("multiprocessing", 2, 9.0, status="partial", failed_tasks=3),
               _rec("multiprocessing", 2, 8.0, fault_injected=True),
               _rec("multiprocessing", 2, 7.0, failed_tasks=1)]
    df = build_comparison(records)
    row = df[df["mode"] == "multiprocessing"].iloc[0]
    assert row["execution_time"] == 2.0 and row["speedup"] == pytest.approx(2.0) and row["repetitions"] == 1
    assert df.attrs["excluded"] == 3
    full = build_comparison(records, include_partial=True)                   # inspection mode keeps them
    assert full[full["mode"] == "multiprocessing"].iloc[0]["repetitions"] == 4


def test_median_resists_an_outlier():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    records = [_rec("sequential", 1, t) for t in (10, 10, 40)] + [_rec("multiprocessing", 2, 5.0)]
    df = build_comparison(records)
    seq = df[df["mode"] == "sequential"].iloc[0]
    assert seq["execution_time"] == 10 and seq["execution_time_max"] == 40 and seq["repetitions"] == 3
    assert df[df["mode"] == "multiprocessing"].iloc[0]["speedup"] == pytest.approx(2.0)


def test_baseline_matches_chunk_size():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    records = [_rec("sequential", 1, 10.0, chunk_size=1000), _rec("sequential", 1, 3.0, chunk_size=50000),
               _rec("multiprocessing", 2, 5.0, chunk_size=1000)]
    df = build_comparison(records)
    assert df[df["mode"] == "multiprocessing"].iloc[0]["speedup"] == pytest.approx(2.0)   # not 3.0 / 5.0


def test_amdahl_ceiling_column():
    pytest.importorskip("pandas")
    from performance.analysis import build_comparison
    df = build_comparison([_rec("sequential", 1, 8.0), _rec("multiprocessing", 4, 4.0)])
    row = df[df["mode"] == "multiprocessing"].iloc[0]
    assert row["serial_fraction"] == pytest.approx(karp_flatt(2.0, 4))
    assert row["speedup_limit"] == pytest.approx(1.0 / row["serial_fraction"])


# ---- F-03: real memory peak -------------------------------------------------------
def _spike_100mb():
    block = bytearray(100 * 1024 * 1024)
    time.sleep(0.12)
    del block


def test_short_memory_spike_is_not_missed():
    with PerformanceMonitor(interval=0.05) as m:
        _spike_100mb()
    assert m.summary()["memory_increase_mb"] > 80


# ---- F-07: process CPU ------------------------------------------------------------
def test_cpu_seconds_are_those_of_the_experiment():
    ncpu = os.cpu_count() or 1
    with PerformanceMonitor(interval=0.05) as m:
        cpu_task(3_000_000)
    s = m.summary()
    assert s["cpu_seconds"] > 0.1
    assert 0 < s["cores_used"] <= ncpu and 0 <= s["avg_cpu_percent"] <= 100
    assert "system_cpu_avg_percent" in s


def _sleepy(_):
    time.sleep(0.4)


# ---- F-08: worker counting --------------------------------------------------------
def test_worker_count_ignores_the_resource_tracker():
    ctx = mp.get_context("spawn")                 # spawn starts a resource_tracker child too
    with PerformanceMonitor(interval=0.05) as m:
        with ctx.Pool(2) as pool:
            pool.map(_sleepy, range(2))
    assert m.summary()["max_active_workers"] == 2


def test_profile_call_accepts_worker_counter():
    _, perf = profile_call(cpu_task, 100_000, workers_fn=lambda: 5, total_tasks=3)
    assert perf["max_active_workers"] == 5 and perf["total_tasks"] == 3


def test_broken_worker_counter_is_logged_not_silent(caplog):
    def broken():
        raise RuntimeError("no scheduler")
    with caplog.at_level("WARNING"):
        with PerformanceMonitor(interval=0.02, workers_fn=broken) as m:
            time.sleep(0.1)
    assert m.summary()["max_active_workers"] == 0
    assert sum("workers_fn failed" in r.message for r in caplog.records) == 1      # once, not per sample


# ---- F-16: bounded history --------------------------------------------------------
def test_sample_history_is_bounded():
    with PerformanceMonitor(interval=0.002, max_samples=10) as m:
        time.sleep(0.2)
    assert len(m.samples) <= 10 and m.summary()["elapsed"] >= 0.2


# ---- F-09: memory limit -----------------------------------------------------------
def test_memory_peak_ratio_and_client_helper():
    from performance import memory_limit_from_client
    r = _rec("distributed", 2, 1.0, peak_memory_mb=900.0, memory_limit_mb=1000.0)
    assert r["memory_peak_ratio"] == pytest.approx(0.9)
    fake = SimpleNamespace(scheduler_info=lambda: {"workers": {"a": {"memory_limit": 1024 ** 3},
                                                               "b": {"memory_limit": 1024 ** 3}}})
    assert memory_limit_from_client(fake) == pytest.approx(2048.0)
    assert memory_limit_from_client(object()) is None


# ---- F-04 / F-13 / F-01: adapters ------------------------------------------------
def test_timing_contract_total_is_startup_plus_execution():
    r = _rec("distributed", 2, 2.0, startup_time=1.5)
    assert r["total_time"] == pytest.approx(3.5)


def test_graph_adapter_reads_startup_status_and_tasks():
    from performance import record_from_graph_result
    res = SimpleNamespace(mode="Dask", num_processes=2, execution_time_seconds=0.5, num_chunks=4,
                          overhead={"measured": {"cluster_create_seconds": 1.2}}, iterations_run=7)
    r = record_from_graph_result(res, 100)
    assert r["mode"] == "distributed" and r["startup_time"] == 1.2 and r["total_time"] == pytest.approx(1.7)
    assert r["completed_tasks"] == 4 and r["failed_tasks"] == 0 and r["status"] == "completed"
    seq = SimpleNamespace(mode="sequential", num_processes=4, execution_time_seconds=0.1, num_chunks=1, overhead={})
    assert record_from_graph_result(seq, 100)["n_workers"] == 1


def test_kmeans_adapter_maps_dask_and_sequential():
    from performance import record_from_kmeans
    run = SimpleNamespace(mode="Dask", n_workers=4, n_rows=10_000, execution_time=2.0, startup_time=1.0,
                          chunk_size=2_500, n_chunks=4, iterations=12, converged=True, inertia=5.0,
                          n_clusters=3, transfer_time=0.1)
    r = record_from_kmeans(run, perf={"peak_memory_mb": 300.0, "cores_used": 3.2}, data_load_time=0.4)
    assert r["engine"] == "kmeans" and r["mode"] == "distributed" and r["n_workers"] == 4
    assert r["data_size"] == 10_000 and r["total_time"] == pytest.approx(3.0) and r["data_load_time"] == 0.4
    assert r["extra"]["iterations"] == 12 and r["peak_memory_mb"] == 300.0
    run.mode, run.n_workers = "Sequential", 4
    assert record_from_kmeans(run)["n_workers"] == 1


# ---- F-15: scheduling timing ------------------------------------------------------
def test_static_start_is_synchronised():
    r = run_static(cpu_task, [20_000] * 8, 2, "round_robin")
    assert min(t["start"] for t in r["task_records"]) >= -1e-3       # nothing before the common start
    assert r["startup_time"] >= 0 and r["total_time"] >= r["wall_time"]


def test_dynamic_wall_excludes_pool_startup():
    r = run_dynamic(cpu_task, [20_000] * 8, 2)
    assert r["startup_time"] > 0 and min(t["start"] for t in r["task_records"]) >= -1e-3
