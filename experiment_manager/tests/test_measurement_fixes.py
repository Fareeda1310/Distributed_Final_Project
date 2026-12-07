"""P7 / P8 / P9: a truly single-threaded sequential baseline, comparable benchmark configs, and CPU / memory
measured over the timed phase only."""
import time

import numpy as np
import pytest

import experiment_manager                       # noqa: F401
from experiment_manager import ExperimentConfig
from experiment_manager.benchmark_suite import MIN_REPETITIONS, build_suite, common_chunk_size
from experiment_manager.runners import run_kmeans
from kmeans_engine import kmeans_core, threads
from kmeans_engine.sequential import run_sequential_kmeans
from performance import PerformanceMonitor, profile_call


def _burn(seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


# ============================================================ P9: monitor window = timed phase
def test_monitor_window_covers_only_the_timed_phase():
    m = PerformanceMonitor(interval=0.02)
    with m:
        time.sleep(0.4)                       # "start-up": must not be in the window
        m.phase_start()
        _burn(0.25)
        m.phase_end()
        time.sleep(0.4)                       # "shutdown": must not be in the window
    s = m.summary()
    assert s["monitor_scope"] == "timed phase"
    assert 0.2 <= s["elapsed"] < 0.4
    assert s["cores_used"] > 0.5 or m._ncpu == 1 or s["cores_used"] > 0.3     # one busy thread


def test_whole_call_scope_without_phase_hooks():
    m = PerformanceMonitor(interval=0.02)
    with m:
        time.sleep(0.2)
    s = m.summary()
    assert s["monitor_scope"] == "whole call" and s["elapsed"] >= 0.2


def test_phase_end_without_start_is_a_noop_and_summary_is_frozen():
    m = PerformanceMonitor(interval=0.02)
    with m:
        m.phase_end()                         # nothing started: ignored
        m.phase_start()
        _burn(0.1)
        m.phase_end()
        frozen = m.summary()
        time.sleep(0.2)
        assert m.summary()["elapsed"] == frozen["elapsed"]
        assert m.summary()["cpu_seconds"] == frozen["cpu_seconds"]
    assert m.summary()["elapsed"] == frozen["elapsed"]


def test_phase_hooks_are_noops_when_monitor_not_running():
    m = PerformanceMonitor()
    m.phase_start()
    m.phase_end()                             # no exception


def test_profile_call_passes_hooks_only_when_asked():
    seen = {}

    def func(**hooks):
        seen.update(hooks)
        hooks["on_timed_start"]()
        _burn(0.05)
        hooks["on_timed_end"]()

    _, perf = profile_call(func, timed_phase=True)
    assert set(seen) == {"on_timed_start", "on_timed_end"} and perf["monitor_scope"] == "timed phase"
    _, perf = profile_call(lambda: None)
    assert perf["monitor_scope"] == "whole call"


def _cfg(mode, workers=2, size=20000, chunk=5000, **kw):
    return ExperimentConfig(engine="kmeans", mode=mode, n_workers=workers, data_size=size, chunk_size=chunk,
                            params={"n_clusters": 4, "max_iterations": 20, "tolerance": 0.0}, **kw)


def test_multiprocessing_window_matches_execution_time_not_startup():
    out = run_kmeans(_cfg("multiprocessing"))["record"]
    window, execution = out["extra"]["monitor_window_seconds"], out["execution_time"]
    assert out["extra"]["monitor_scope"] == "timed phase"
    assert out["startup_time"] > 0.05                       # real start-up happened (spawn)
    assert window < execution * 1.5 + 0.05                  # ... and is not inside the monitored window
    assert window < execution + out["startup_time"]


def test_sequential_record_is_timed_phase_too():
    out = run_kmeans(_cfg("sequential", workers=1))["record"]
    assert out["extra"]["monitor_scope"] == "timed phase"
    assert out["extra"]["monitor_window_seconds"] < out["execution_time"] * 1.5 + 0.05


# ============================================================ P7: sequential is single-threaded
def _data(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, 6))
    return data, kmeans_core.initialize_centroids(data, 4, seed)


def test_sequential_fit_runs_with_every_thread_pool_limited_to_one():
    data, centroids = _data()
    seen = []
    run_sequential_kmeans(data, centroids, 5, 0.0, on_timed_start=lambda: seen.extend(threads.pool_info()))
    if not threads.single_thread_applied():
        pytest.skip("threadpoolctl not installed")
    assert all(p["num_threads"] == 1 for p in seen)


def test_single_thread_limit_is_lifted_after_the_sequential_run():
    if not threads.single_thread_applied():
        pytest.skip("threadpoolctl not installed")
    before = [p["num_threads"] for p in threads.pool_info()]
    data, centroids = _data()
    run_sequential_kmeans(data, centroids, 3, 0.0)
    assert [p["num_threads"] for p in threads.pool_info()] == before


# ============================================================ P8: sequential supports the same chunks
def test_sequential_chunking_gives_the_same_result_and_records_the_chunk():
    data, centroids = _data()
    whole = run_sequential_kmeans(data, centroids, 30, 0.0)
    chunked = run_sequential_kmeans(data, centroids, 30, 0.0, chunk_size=1000)
    assert whole.chunk_size == 4000 and whole.n_chunks == 1
    assert chunked.chunk_size == 1000 and chunked.n_chunks == 4
    assert np.allclose(whole.centroids, chunked.centroids)
    assert np.array_equal(whole.labels, chunked.labels)
    assert run_sequential_kmeans(data, centroids, 3, 0.0, chunk_size=10 ** 9).chunk_size == 4000


def test_sequential_experiment_records_the_configured_chunk():
    out = run_kmeans(_cfg("sequential", workers=1, size=20000, chunk=5000))["record"]
    assert out["chunk_size"] == 5000 and out["n_tasks"] == 4


def test_suite_uses_one_chunk_for_every_kmeans_config_and_three_repetitions():
    configs = build_suite("kmeans", sizes=[100_000], workers=[3, 5])
    assert {c.chunk_size for c in configs} == {common_chunk_size(100_000, [3, 5])} == {20_000}
    assert any(c.mode == "sequential" for c in configs)
    assert {c.repetitions for c in configs} == {MIN_REPETITIONS} and MIN_REPETITIONS >= 3


def test_suite_explicit_chunk_wins_and_other_engines_keep_their_default():
    assert {c.chunk_size for c in build_suite("kmeans", [1000], [2], chunk_size=77)} == {77}
    assert {c.chunk_size for c in build_suite("monte_carlo", [1000], [2])} == {None}
    assert {c.repetitions for c in build_suite("monte_carlo", [1000], [2], repetitions=5)} == {5}
