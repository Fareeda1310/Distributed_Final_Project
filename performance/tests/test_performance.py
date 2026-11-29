"""Tests for the performance package.   Run from the project root:

    python -m pytest performance -v
"""

import time

import pytest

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
    assert r["extra"] == {"foo": 1} and r["chunk_size"] is None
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
