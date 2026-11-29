"""
Tests for the Monte Carlo engine (Member 4).

Run (from the project root, same style as test_cluster.py):

    python test_monte_carlo.py            # fast suite (~1 minute)
    python test_monte_carlo.py --full     # also runs the 10,000,000-simulation comparison

It also works with pytest:  pytest test_monte_carlo.py
"""

import monte_carlo  # noqa: F401  (must be imported before numpy: sets BLAS threads = 1)

import atexit
import sys
import threading

import numpy as np

from monte_carlo import (
    SimulationConfig,
    ExperimentError,
    run_simulation,
    run_sequential,
    run_multiprocessing,
    run_distributed,
    load_market_data,
    generate_synthetic_market,
    save_market_data,
    analytic_moments,
    flatten_result,
    compare_results,
)
from monte_carlo.engine import build_chunks
from monte_carlo.simulation_core import (
    build_model,
    generate_returns,
    partial_statistics,
    merge_partials,
    finalize_statistics,
    histogram_quantile,
)

HORIZON = 21
_SHARED = {}


def market():
    if "market" not in _SHARED:
        _SHARED["market"] = load_market_data()
    return _SHARED["market"]


def dask_client():
    """One shared 2-worker Dask cluster (created with Member 5's infrastructure)."""

    if "client" not in _SHARED:
        from distributed_infrastructure import create_cluster, close_cluster

        cluster, client = create_cluster(n_workers=2)
        _SHARED["client"] = client
        atexit.register(close_cluster, cluster, client)

    return _SHARED["client"]


def cfg(**kwargs):
    base = dict(n_simulations=400_000, chunk_size=50_000, n_workers=2,
                seed=7, horizon_days=HORIZON)
    base.update(kwargs)
    return SimulationConfig(**base)


def expect_error(function, expected_error, name):
    try:
        function()
    except expected_error as error:
        print(f"Passed - {name}: {error}")
    else:
        raise AssertionError(f"{name}: expected {expected_error.__name__}")


def same_statistics(a, b, tol=1e-12):
    """Two results must agree on every statistic (up to floating point noise)."""

    sa, sb = a["statistics"], b["statistics"]

    for key in ("n_simulations", "probability_of_loss", "worst_return", "best_return"):
        assert abs(sa[key] - sb[key]) <= tol, (key, sa[key], sb[key])

    for key in ("mean_return", "std_return"):
        assert abs(sa[key] - sb[key]) <= tol, (key, sa[key], sb[key])

    for level in sa["var"]:
        assert abs(sa["var"][level]["usd"] - sb["var"][level]["usd"]) <= 1e-6
        assert abs(sa["expected_shortfall"][level]["usd"]
                   - sb["expected_shortfall"][level]["usd"]) <= 1e-6

    np.testing.assert_allclose(sa["worst_10_returns"], sb["worst_10_returns"], atol=tol)


# ============================================================
# Data and market model
# ============================================================

def test_market_data():
    print("\n========== MARKET DATA ==========")

    m = market()

    assert m.n_assets == 30
    assert abs(m.weights.sum() - 1.0) < 1e-12          # file sums to 1.000001 -> normalised
    assert (m.weights >= 0).all() and (m.sigma > 0).all()
    assert m.corr.shape == (30, 30)
    assert np.allclose(m.corr, m.corr.T) and np.allclose(np.diag(m.corr), 1.0)
    np.linalg.cholesky(m.corr)                          # positive definite

    off_diagonal = m.corr[~np.eye(30, dtype=bool)]
    print(f"assets={m.n_assets}  avg correlation={off_diagonal.mean():.3f}")

    moments = analytic_moments(m, HORIZON)
    print("analytic moments (21 days):", moments)
    assert 0 < moments["std_return"] < 0.2

    expect_error(lambda: analytic_moments(m, 0), ValueError, "Zero horizon")
    expect_error(lambda: load_market_data("no_such_file.csv"), FileNotFoundError, "Missing file")


def test_synthetic_market(tmp_dir=None):
    import tempfile

    if tmp_dir is None:
        tmp_dir = tempfile.gettempdir()

    model, params_df, returns_df = generate_synthetic_market(n_assets=12, n_days=300, seed=5)

    assert model.n_assets == 12 and abs(model.weights.sum() - 1.0) < 1e-12
    assert list(params_df.columns)[:1] == ["asset_id"] and returns_df.shape == (300, 13)

    import os
    p, r = os.path.join(tmp_dir, "syn_params.csv"), os.path.join(tmp_dir, "syn_returns.csv")
    save_market_data(params_df, returns_df, p, r)
    loaded = load_market_data(p, r)

    assert loaded.n_assets == 12
    result = run_sequential(loaded, cfg(n_simulations=50_000))
    assert result["status"] == "completed"
    print("synthetic market simulated, P(loss) =", result["statistics"]["probability_of_loss"])

    # invalid inputs
    expect_error(lambda: generate_synthetic_market(0), ValueError, "Zero assets")
    expect_error(lambda: load_market_data(p, "missing.csv"),
                 FileNotFoundError, "Missing returns file")

    # uncorrelated fallback (no returns file)
    assert np.allclose(load_market_data(p, None).corr, np.eye(12))


# ============================================================
# Math of merging partial results
# ============================================================

def test_merge_math():
    print("\n========== PARTIAL RESULT MERGING ==========")

    model = build_model(market(), HORIZON, 1_000_000)
    rng = np.random.default_rng(1)

    parts = []
    pieces = []

    for chunk_id, size in enumerate([10_000, 33_333, 1, 56_666]):    # uneven sizes on purpose
        r = generate_returns(model, size, rng)
        pieces.append(r)
        parts.append({"chunk_id": chunk_id, "partial": partial_statistics(r, model)})

    allr = np.concatenate(pieces)
    merged = merge_partials(parts[::-1])                             # order must not matter

    assert merged["n"] == allr.size
    assert abs(merged["mean"] - allr.mean()) < 1e-13
    assert abs(np.sqrt(merged["m2"] / (allr.size - 1)) - allr.std(ddof=1)) < 1e-12
    assert merged["n_loss"] == np.count_nonzero(allr < 0)
    assert merged["min"] == allr.min() and merged["max"] == allr.max()
    np.testing.assert_array_equal(merged["worst"], np.sort(allr)[:10])

    for q in (0.001, 0.01, 0.05, 0.5):
        quantile, tail = histogram_quantile(merged, model, q)
        exact_q = np.quantile(allr, q)
        exact_tail = allr[allr <= exact_q].mean()
        assert abs(quantile - exact_q) <= 2 * model.bin_width, (q, quantile, exact_q)
        assert abs(tail - exact_tail) <= 3 * model.bin_width, (q, tail, exact_tail)

    print("Chan merge, worst-10, histogram VaR/ES match numpy on the concatenated data")

    expect_error(lambda: merge_partials([]), ValueError, "No partials")
    expect_error(lambda: finalize_statistics(merged, model, (1.5,)), ValueError, "Bad confidence")


# ============================================================
# Correctness against closed-form values and an independent implementation
# ============================================================

def test_matches_analytic_values():
    print("\n========== ANALYTIC VALIDATION ==========")

    m = market()
    exact = analytic_moments(m, HORIZON)
    r = run_sequential(m, cfg(n_simulations=1_000_000, chunk_size=100_000))
    s = r["statistics"]

    z = (s["mean_return"] - exact["mean_return"]) / s["se_mean_return"]
    rel_std = abs(s["std_return"] / exact["std_return"] - 1)
    print(f"mean: sim={s['mean_return']:.6f} exact={exact['mean_return']:.6f} (z={z:+.2f})")
    print(f"std : sim={s['std_return']:.6f} exact={exact['std_return']:.6f} (rel err {rel_std:.2%})")

    assert abs(z) < 4.0
    assert rel_std < 0.01


def test_independent_reference():
    """Re-implement the simulation in the most naive way and compare the statistics."""

    print("\n========== INDEPENDENT REFERENCE IMPLEMENTATION ==========")

    m = market()
    n, T = 400_000, HORIZON / 252
    rng = np.random.default_rng(12345)                          # different RNG stream

    cov = np.outer(m.sigma, m.sigma) * m.corr * T               # covariance, not Cholesky of corr
    shocks = rng.multivariate_normal(np.zeros(30), cov, size=n)
    log_ret = (m.mu - 0.5 * m.sigma ** 2) * T + shocks
    values = 1_000_000 * (np.exp(log_ret) @ m.weights)          # portfolio value per scenario
    ret = values / 1_000_000 - 1

    ref_mean, ref_loss = ret.mean(), np.mean(ret < 0)
    ref_var95 = -np.quantile(ret, 0.05) * 1_000_000
    ref_var99 = -np.quantile(ret, 0.01) * 1_000_000
    ref_es95 = -ret[ret <= np.quantile(ret, 0.05)].mean() * 1_000_000

    s = run_sequential(m, cfg(n_simulations=n))["statistics"]
    se_diff = np.sqrt(2) * s["se_mean_return"]

    print(f"mean    engine={s['mean_return']:.6f} reference={ref_mean:.6f}")
    print(f"P(loss) engine={s['probability_of_loss']:.5f} reference={ref_loss:.5f}")
    print(f"VaR95   engine={s['var']['0.95']['usd']:,.0f} reference={ref_var95:,.0f}")
    print(f"VaR99   engine={s['var']['0.99']['usd']:,.0f} reference={ref_var99:,.0f}")

    assert abs(s["mean_return"] - ref_mean) < 5 * se_diff
    assert abs(s["probability_of_loss"] - ref_loss) < 5 * np.sqrt(2) * s["se_probability_of_loss"]
    assert abs(s["var"]["0.95"]["usd"] - ref_var95) < 1_000          # $1,000 on a $1M portfolio
    assert abs(s["var"]["0.99"]["usd"] - ref_var99) < 1_500
    assert abs(s["expected_shortfall"]["0.95"]["usd"] - ref_es95) < 1_500


def test_metric_sanity():
    print("\n========== METRIC SANITY ==========")

    r = run_sequential(market(), cfg(confidence_levels=(0.90, 0.95, 0.99, 0.999)))
    s = r["statistics"]

    assert 0 < s["probability_of_loss"] < 1
    var = [s["var"][k]["usd"] for k in ("0.9", "0.95", "0.99", "0.999")]
    es = [s["expected_shortfall"][k]["usd"] for k in ("0.9", "0.95", "0.99", "0.999")]

    assert var == sorted(var), "VaR must grow with the confidence level"
    assert all(e >= v - 1e-6 for e, v in zip(es, var)), "Expected shortfall >= VaR"
    assert s["worst_return"] <= -(var[-1] / 1_000_000) + 1e-3
    assert s["worst_return"] == s["worst_10_returns"][0] == min(s["worst_10_returns"])
    assert s["worst_return"] > -1.0, "A long-only portfolio cannot lose more than 100 %"
    assert abs(s["expected_final_value"] - 1_000_000 * (1 + s["mean_return"])) < 1e-6
    print("VaR (90/95/99/99.9%):", [f"{v:,.0f}" for v in var])

    # horizon and portfolio value behave as expected
    longer = run_sequential(market(), cfg(horizon_days=252))["statistics"]
    assert longer["std_return"] > s["std_return"] * 3
    big = run_sequential(market(), cfg(initial_value=5_000_000))["statistics"]
    assert abs(big["var"]["0.95"]["usd"] / s["var"]["0.95"]["usd"] - 5.0) < 1e-6
    assert abs(big["var"]["0.95"]["return"] - s["var"]["0.95"]["return"]) < 1e-12


# ============================================================
# Chunking, configuration, errors
# ============================================================

def test_chunking():
    print("\n========== CHUNKING ==========")

    assert build_chunks(10, 4) == [4, 4, 2]
    assert build_chunks(3, 10) == [3]
    assert build_chunks(1, 1) == [1]

    for skew in (0.5, 3.0):
        sizes = build_chunks(1_000_003, 10_000, n_workers=4, skew=skew)
        assert sum(sizes) == 1_000_003 and min(sizes) >= 1
        assert sizes[0] > sizes[1], "every 4th chunk is heavier"

    # N not divisible by chunk size: total must still be exact
    r = run_sequential(market(), cfg(n_simulations=123_457, chunk_size=10_000))
    assert r["statistics"]["n_simulations"] == 123_457
    assert sum(t["n"] for t in r["tasks"]) == 123_457 and r["n_chunks"] == 13

    # single simulation, chunk larger than N
    one = run_sequential(market(), cfg(n_simulations=1, chunk_size=100))
    assert one["statistics"]["n_simulations"] == 1 and one["statistics"]["std_return"] == 0.0
    tiny = run_sequential(market(), cfg(n_simulations=5, chunk_size=2))
    assert tiny["statistics"]["n_simulations"] == 5 and len(tiny["statistics"]["worst_10_returns"]) == 5

    print("chunk sizes OK; N=1 and N=5 handled")


def test_chunk_size_invariance():
    """Different chunk sizes use different random streams but must agree statistically."""

    print("\n========== CHUNK-SIZE INVARIANCE ==========")

    exact = analytic_moments(market(), HORIZON)["mean_return"]

    for chunk in (1_000, 10_000, 50_000, 400_000):
        r = run_sequential(market(), cfg(n_simulations=400_000, chunk_size=chunk))
        s = r["statistics"]
        z = (s["mean_return"] - exact) / s["se_mean_return"]
        print(f"chunk={chunk:>7,d} tasks={r['n_chunks']:>4d} mean={s['mean_return']:.6f} "
              f"z={z:+.2f} VaR95=${s['var']['0.95']['usd']:,.0f}")
        assert abs(z) < 4.0 and s["n_simulations"] == 400_000


def test_invalid_configuration():
    print("\n========== INVALID CONFIGURATIONS ==========")

    m = market()
    bad = [
        (dict(n_simulations=0), "Zero simulations"),
        (dict(n_simulations=-5), "Negative simulations"),
        (dict(n_simulations=10.5), "Float simulations"),
        (dict(n_simulations=True), "Boolean simulations"),
        (dict(chunk_size=0), "Zero chunk size"),
        (dict(n_workers=0), "Zero workers"),
        (dict(horizon_days=0), "Zero horizon"),
        (dict(seed=-1), "Negative seed"),
        (dict(mode="gpu"), "Unknown mode"),
        (dict(scheduling="random"), "Unknown scheduling"),
        (dict(initial_value=0), "Zero portfolio value"),
        (dict(confidence_levels=(1.2,)), "Confidence > 1"),
        (dict(confidence_levels=()), "No confidence levels"),
        (dict(skew=-1), "Negative skew"),
        (dict(retries=-1), "Negative retries"),
        (dict(kill_worker_after=1.0), "Kill worker outside distributed mode"),
        (dict(mode="distributed", scheduling="static", kill_worker_after=1.0), "Kill with static"),
    ]

    for kwargs, name in bad:
        expect_error(lambda kwargs=kwargs: run_simulation(m, cfg(**kwargs)), ExperimentError, name)


# ============================================================
# Execution modes: equivalence, scheduling, progress, failures
# ============================================================

def test_modes_give_identical_results():
    """Same seed + same chunking -> the three modes simulate the same scenarios."""

    print("\n========== SEQUENTIAL vs MULTIPROCESSING vs DISTRIBUTED ==========")

    m = market()
    base = run_sequential(m, cfg())
    again = run_sequential(m, cfg())
    same_statistics(base, again, tol=0.0)
    print("sequential is reproducible (bit-for-bit)")

    for workers in (1, 2, 3):
        for scheduling in ("dynamic", "static"):
            r = run_multiprocessing(m, cfg(n_workers=workers, scheduling=scheduling))
            assert r["status"] == "completed" and r["performance"]["completed_tasks"] == 8
            same_statistics(base, r)

    print("multiprocessing (1/2/3 workers, static + dynamic) == sequential")

    client = dask_client()

    for scheduling in ("dynamic", "static"):
        r = run_distributed(m, cfg(scheduling=scheduling), client=client)
        assert r["status"] == "completed" and r["performance"]["completed_tasks"] == 8
        assert len(r["workers"]["per_worker"]) == 2
        same_statistics(base, r)

    r = run_distributed(m, cfg(retries=0), client=client)       # plain submit_tasks path
    same_statistics(base, r)
    print("distributed (dynamic, static, no-retry) == sequential")

    other_seed = run_sequential(m, cfg(seed=8))
    assert other_seed["statistics"]["mean_return"] != base["statistics"]["mean_return"]


def test_distributed_creates_own_cluster():
    print("\n========== DISTRIBUTED: OWN CLUSTER ==========")

    r = run_distributed(market(), cfg(n_simulations=100_000, n_workers=2))   # no client passed
    assert r["status"] == "completed"
    assert r["performance"]["n_workers"] == 2
    assert r["performance"]["startup_time"] > 0
    same_statistics(run_sequential(market(), cfg(n_simulations=100_000)), r)
    print(f"cluster start-up {r['performance']['startup_time']:.2f}s excluded from execution_time")


def test_performance_metrics():
    print("\n========== PERFORMANCE METRICS ==========")

    client = dask_client()

    for mode, runner in (("sequential", run_sequential),
                         ("multiprocessing", run_multiprocessing),
                         ("distributed", None)):
        r = (runner(market(), cfg()) if runner
             else run_distributed(market(), cfg(), client=client))
        p = r["performance"]

        assert p["execution_time"] > 0 and p["compute_phase_time"] > 0
        assert p["completed_tasks"] == 8 and p["failed_tasks"] == 0 and p["total_tasks"] == 8
        assert p["min_task_time"] <= p["avg_task_time"] <= p["max_task_time"]
        assert abs(p["sum_task_time"] - p["avg_task_time"] * 8) < 1e-9
        assert p["peak_memory_mb"] >= p["baseline_memory_mb"] > 0
        assert p["result_bytes"] > 0 and p["total_time_with_startup"] >= p["execution_time"]
        assert 0 <= p["overhead_fraction"] <= 1
        assert [t["chunk_id"] for t in r["tasks"]] == list(range(8))
        assert len(r["resource_timeline"]) >= 2

        per_worker = r["workers"]["per_worker"]
        assert sum(w["tasks"] for w in per_worker) == 8
        assert sum(w["simulations"] for w in per_worker) == 400_000
        assert r["workers"]["load_imbalance"] >= 1.0 - 1e-9

        if mode == "sequential":
            assert p["communication_overhead"] == 0.0 and len(per_worker) == 1
        print(f"{mode:16s} time={p['execution_time']:.2f}s tasks={p['completed_tasks']} "
              f"workers={len(per_worker)} imbalance={r['workers']['load_imbalance']:.2f} "
              f"overhead={p['communication_overhead']:.2f}s peak_mem={p['peak_memory_mb']:.0f}MB")


def test_scheduling_and_load_balance():
    """Skewed workload: static round-robin overloads one worker, dynamic rebalances."""

    print("\n========== STATIC vs DYNAMIC SCHEDULING (skewed workload) ==========")

    client = dask_client()
    skewed = dict(n_simulations=600_000, chunk_size=50_000, skew=6.0)   # 12 chunks, every 2nd heavy

    static = run_distributed(market(), cfg(scheduling="static", **skewed), client=client)
    dynamic = run_distributed(market(), cfg(scheduling="dynamic", **skewed), client=client)

    for name, r in (("static ", static), ("dynamic", dynamic)):
        busy = [round(w["busy_time"], 2) for w in r["workers"]["per_worker"]]
        print(f"{name} time={r['performance']['execution_time']:.2f}s "
              f"busy per worker={busy} imbalance={r['workers']['load_imbalance']:.2f}")

    # static pins heavy chunks (even ids) to worker 0, so its simulations dominate
    sims = sorted(w["simulations"] for w in static["workers"]["per_worker"])
    assert sims[1] > 2 * sims[0], "static scheduling should be strongly imbalanced"
    assert static["workers"]["load_imbalance"] > 1.3
    same_statistics(static, dynamic)           # scheduling never changes the answer


def test_progress_and_stop():
    print("\n========== PROGRESS CALLBACK + STOP BUTTON ==========")

    updates = []
    r = run_multiprocessing(market(), cfg(), progress_cb=updates.append)
    assert [u["completed_tasks"] for u in updates][-1] == 8
    assert updates[-1]["progress"] == 1.0 and updates[-1]["total_tasks"] == 8
    assert all(0 <= u["progress"] <= 1 for u in updates)
    assert updates[-1]["memory_mb"] > 0 and updates[-1]["active_workers"] >= 1
    assert updates[-1]["completed_tasks"] >= updates[0]["completed_tasks"]

    # stop after the 2nd task, in every mode
    client = dask_client()

    for mode in ("sequential", "multiprocessing", "distributed"):
        stop = threading.Event()

        def callback(info, stop=stop):
            if info["completed_tasks"] >= 2:
                stop.set()

        big = cfg(mode=mode, n_simulations=2_000_000, chunk_size=50_000)      # 40 tasks
        r = run_simulation(market(), big, client=client, progress_cb=callback, stop_event=stop)
        done = r["performance"]["completed_tasks"]

        assert r["status"] == "cancelled", (mode, r["status"])
        assert 2 <= done < 40, (mode, done)
        assert r["statistics"]["n_simulations"] == sum(t["n"] for t in r["tasks"] if not t["error"])
        print(f"{mode:16s} stopped after {done}/40 tasks -> status={r['status']}")


def test_failed_tasks():
    print("\n========== FAILED TASKS ==========")

    for runner in (run_sequential, run_multiprocessing):
        r = runner(market(), cfg(fail_chunks=(1, 5)))
        p = r["performance"]

        assert r["status"] == "partial"
        assert p["failed_tasks"] == 2 and p["completed_tasks"] == 6
        assert r["statistics"]["n_simulations"] == 6 * 50_000      # statistics use finished chunks only
        failed = [t for t in r["tasks"] if t["error"]]
        assert [t["chunk_id"] for t in failed] == [1, 5] and "Injected failure" in failed[0]["error"]

    client = dask_client()
    r = run_distributed(market(), cfg(fail_chunks=(0,)), client=client)
    assert r["status"] == "partial" and r["performance"]["failed_tasks"] == 1

    everything = run_sequential(market(), cfg(fail_chunks=tuple(range(8))))
    assert everything["status"] == "failed" and everything["statistics"] is None
    print("failed tasks are counted, reported per chunk, and excluded from the statistics")


# ============================================================
# Fault tolerance (Dask)
# ============================================================

def test_fault_tolerance():
    """
    Scenario required by the project:
      1. start a distributed computation   2. terminate a worker during execution
      3. detect the failure                4. reschedule unfinished tasks
      5. complete the computation          6. report the events (for the GUI)
    Every chunk has its own fixed random stream, so the recovered result must be
    IDENTICAL to a run without failure.
    """

    print("\n========== FAULT TOLERANCE: WORKER KILLED DURING EXECUTION ==========")

    config = dict(n_simulations=4_000_000, chunk_size=100_000, n_workers=2)      # 40 tasks
    reference = run_sequential(market(), cfg(**config))

    result = run_distributed(market(), cfg(kill_worker_after=1.0, **config))

    events = {e["event"]: e for e in result["fault_events"]}
    print("events:", [(e["event"], round(e["time"], 2)) for e in result["fault_events"]])

    assert "worker_killed" in events, "the worker should have been terminated mid-run"
    assert "failure_detected" in events, "the scheduler must notice the lost worker"
    assert events["failure_detected"]["detection_delay"] >= 0

    assert result["status"] == "completed", result["status"]
    assert result["performance"]["completed_tasks"] == 40
    assert result["performance"]["failed_tasks"] == 0
    same_statistics(reference, result)

    print(f"tasks completed after the failure: {events['tasks_completed_after_failure']['count']}/40")
    print("computation completed and matches the failure-free result exactly")

    # worker killed AFTER the run is already over -> reported, not an error
    quick = run_distributed(market(), cfg(n_simulations=100_000, kill_worker_after=30, n_workers=2))
    assert quick["status"] == "completed"
    assert quick["fault_events"][0]["event"] == "kill_skipped"


# ============================================================
# Accuracy vs number of simulations + 100K / 1M / 10M comparison
# ============================================================

def test_accuracy_improves_with_simulations():
    print("\n========== ACCURACY vs NUMBER OF SIMULATIONS ==========")

    exact = analytic_moments(market(), HORIZON)
    rows = []

    for n in (100_000, 1_000_000):
        s = run_sequential(market(), cfg(n_simulations=n, chunk_size=100_000))["statistics"]
        error = abs(s["mean_return"] - exact["mean_return"])
        rows.append((n, s["se_mean_return"], error))
        print(f"N={n:>9,d}  SE(mean)={s['se_mean_return']:.2e}  |error|={error:.2e}  "
              f"SE(P(loss))={s['se_probability_of_loss']:.2e}  VaR95=${s['var']['0.95']['usd']:,.0f}")
        assert error < 4 * s["se_mean_return"]

    ratio = rows[0][1] / rows[1][1]
    assert 2.9 < ratio < 3.4, f"standard error should shrink by sqrt(10)=3.16, got {ratio:.2f}"
    print(f"standard error shrank {ratio:.2f}x for 10x more simulations (theory: 3.16x)")


def test_scale_comparison(sizes=(100_000, 1_000_000), quiet=False):
    """Run the three modes for each N and check they agree. --full adds 10,000,000."""

    print(f"\n========== MODE COMPARISON {tuple(f'{n:,}' for n in sizes)} ==========")

    client = dask_client()
    exact = analytic_moments(market(), HORIZON)
    results = []

    for n in sizes:
        runs = [
            run_sequential(market(), cfg(n_simulations=n, chunk_size=100_000)),
            run_multiprocessing(market(), cfg(n_simulations=n, chunk_size=100_000)),
            run_distributed(market(), cfg(n_simulations=n, chunk_size=100_000), client=client),
        ]
        results.extend(runs)

        for r in runs[1:]:
            same_statistics(runs[0], r)

        s = runs[0]["statistics"]
        z = (s["mean_return"] - exact["mean_return"]) / s["se_mean_return"]
        assert abs(z) < 4

    table = compare_results(results)

    print(f"{'N':>11} {'mode':<16} {'time(s)':>8} {'speedup':>8} {'eff':>6} "
          f"{'VaR95($)':>10} {'P(loss)':>8} {'dMean':>9}")

    for row in table:
        print(f"{row['n_simulations']:>11,d} {row['mode']:<16} {row['execution_time']:>8.2f} "
              f"{row.get('speedup', float('nan')):>8.2f} {row.get('efficiency', float('nan')):>6.2f} "
              f"{row['var95_usd']:>10,.0f} {row['probability_of_loss']:>8.5f} "
              f"{row.get('diff_mean_return', 0):>9.1e}")

        assert row["diff_mean_return"] < 1e-12 and row["diff_prob_loss"] < 1e-12

    flat = flatten_result(results[0])
    assert {"mode", "execution_time", "mean_return", "var95_usd", "es99_usd"} <= set(flat)
    assert all(not isinstance(v, (list, dict)) for v in flat.values())


# ============================================================
# Main
# ============================================================

FAST_TESTS = [
    test_market_data,
    test_synthetic_market,
    test_merge_math,
    test_matches_analytic_values,
    test_independent_reference,
    test_metric_sanity,
    test_chunking,
    test_chunk_size_invariance,
    test_invalid_configuration,
    test_modes_give_identical_results,
    test_distributed_creates_own_cluster,
    test_performance_metrics,
    test_scheduling_and_load_balance,
    test_progress_and_stop,
    test_failed_tasks,
    test_fault_tolerance,
    test_accuracy_improves_with_simulations,
    test_scale_comparison,
]


def main():
    for test in FAST_TESTS:
        test()

    if "--full" in sys.argv:
        test_scale_comparison(sizes=(10_000_000,))

    print("\nAll Monte Carlo Engine Tests Passed!")


if __name__ == "__main__":
    main()
