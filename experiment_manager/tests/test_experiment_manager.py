"""Tests of the experiment manager. Run:  python -m pytest experiment_manager -v"""

import threading
import time

import pytest

import experiment_manager            # noqa: F401  (imports monte_carlo before numpy)
from experiment_manager import ExperimentConfig, ExperimentManager, register_engine
from experiment_manager.benchmark_suite import build_suite, run_suite, write_report


@pytest.fixture
def manager(tmp_path):
    return ExperimentManager(str(tmp_path / "results"))


def mc(mode="sequential", workers=1, size=20_000, **kw):
    return ExperimentConfig(engine="monte_carlo", mode=mode, n_workers=workers, data_size=size, **kw)


def km(mode="sequential", workers=1, size=2_000, **kw):
    params = kw.pop("params", {"n_clusters": 3, "max_iterations": 50})
    return ExperimentConfig(engine="kmeans", mode=mode, n_workers=workers, data_size=size,
                            params=params, **kw)


def failing_kmeans():
    """A K-Means configuration the engine rejects (K > number of points) -> a failed experiment."""
    return ExperimentConfig(engine="kmeans", data_size=1000, params={"n_clusters": 5000})


# ---------------------------------------------------------------- configuration
@pytest.mark.parametrize("bad", [
    dict(engine="nope"), dict(mode="gpu"), dict(n_workers=0), dict(data_size=-1),
    dict(chunk_size=0), dict(repetitions=0), dict(scheduling="random"), dict(seed=-1),
    dict(engine="graph", algorithm="dijkstra"),
])
def test_invalid_config_is_rejected(bad):
    args = dict(engine="monte_carlo")
    args.update(bad)
    with pytest.raises(ValueError):
        ExperimentConfig(**args).validate()


# ---------------------------------------------------------------- running + history
def test_run_saves_config_and_results(manager):
    exp = manager.run(mc(repetitions=2, name="baseline"))
    assert exp["status"] == "completed" and exp["name"] == "baseline"
    assert len(exp["records"]) == 2

    reloaded = ExperimentManager(manager.results_dir).load(exp["id"])    # survives a restart
    assert reloaded["config"]["data_size"] == 20_000
    assert reloaded["records"][0]["execution_time"] > 0


def test_history_list_and_delete(manager):
    a = manager.run(mc())
    b = manager.run(mc(mode="multiprocessing", workers=2))
    rows = manager.list_experiments()
    assert {r["id"] for r in rows} == {a["id"], b["id"]}
    manager.delete(a["id"])
    assert [r["id"] for r in manager.list_experiments()] == [b["id"]]


def test_engine_error_becomes_failed_experiment(manager):
    exp = manager.run(failing_kmeans())          # the engine rejects K > number of points
    assert exp["status"] == "failed"
    assert "n_clusters" in exp["error"] and exp["records"] == []


def test_register_engine(manager):
    from performance import make_record
    register_engine("dummy", lambda cfg, cb, ev: {
        "record": make_record("dummy", cfg.mode, 1 if cfg.mode == "sequential" else cfg.n_workers,
                              cfg.data_size, 1.5),
        "status": "completed", "fault_events": []})
    exp = manager.run(ExperimentConfig(engine="dummy", data_size=10))
    assert exp["status"] == "completed" and exp["records"][0]["execution_time"] == 1.5


def test_stop_event_cancels(manager):
    stop = threading.Event()
    stop.set()
    assert manager.run(mc(repetitions=3), stop_event=stop)["status"] == "cancelled"


def test_run_async_returns_immediately_and_finishes(manager):
    done = []
    thread, stop = manager.run_async(mc(), on_finish=done.append)
    thread.join(timeout=60)
    assert done and done[0]["status"] == "completed"


def test_progress_callback_is_called(manager):
    seen = []
    manager.run(mc(mode="multiprocessing", workers=2), progress_cb=seen.append)
    assert seen and seen[-1]["completed_tasks"] > 0


# ---------------------------------------------------------------- other engines
def test_graph_engine(manager):
    exp = manager.run(ExperimentConfig(engine="graph", algorithm="pagerank", data_size=300))
    assert exp["status"] == "completed"
    assert exp["records"][0]["engine"] == "graph_pagerank"


def test_fault_tolerance_engine_through_manager(manager):
    exp = manager.run(ExperimentConfig(
        engine="fault_tolerance", mode="distributed", data_size=14, n_workers=2,
        params={"kill_worker_after": 1.0}))
    assert exp["status"] == "completed"
    names = [e["event"] for e in exp["fault_events"]]
    assert "worker_killed" in names and "worker_lost" in names
    assert exp["records"][0]["extra"]["worker_failures"] >= 1


def test_kmeans_sequential_record(manager):
    exp = manager.run(km(seed=7))
    assert exp["status"] == "completed" and exp["error"] is None
    r = exp["records"][0]
    assert r["engine"] == "kmeans" and r["mode"] == "sequential" and r["n_workers"] == 1
    # P8: a blank chunk size is resolved to the same mode-independent default (1,000 for 2,000 points)
    assert r["data_size"] == 2_000 and r["chunk_size"] == 1_000 and r["n_tasks"] == 2
    assert r["execution_time"] > 0
    extra = r["extra"]
    assert extra["n_clusters"] == 3 and extra["converged"] is True and extra["iterations"] >= 1
    assert extra["inertia"] > 0 and extra["seed"] == 7 and extra["empty_cluster_events"] == 0


def test_kmeans_uses_seed_and_defaults(manager):
    a = manager.run(km(seed=1))["records"][0]["extra"]["inertia"]
    b = manager.run(km(seed=1))["records"][0]["extra"]["inertia"]
    c = manager.run(km(seed=2))["records"][0]["extra"]["inertia"]
    assert a == b and a != c                                          # reproducible, seed-dependent
    d = manager.run(km(params={}))["records"][0]["extra"]             # defaults when params are empty
    assert d["n_clusters"] == 5 and d["max_iterations"] == 100


def test_kmeans_multiprocessing_matches_sequential(manager):
    seq = manager.run(km(seed=7))["records"][0]
    par = manager.run(km(mode="multiprocessing", workers=2, chunk_size=500, seed=7))["records"][0]
    assert par["mode"] == "multiprocessing" and par["n_workers"] == 2
    assert par["chunk_size"] == 500 and par["n_tasks"] == 4
    assert par["extra"]["dataset_checksum"] == seq["extra"]["dataset_checksum"]
    assert par["extra"]["inertia"] == pytest.approx(seq["extra"]["inertia"], rel=1e-8)
    assert par["extra"]["iterations"] == seq["extra"]["iterations"]


def test_kmeans_distributed_matches_sequential(manager):
    pytest.importorskip("dask")
    seq = manager.run(km(seed=7))["records"][0]
    dist = manager.run(km(mode="distributed", workers=2, chunk_size=500, seed=7))
    assert dist["status"] == "completed"
    rec = dist["records"][0]
    assert rec["mode"] == "distributed" and rec["n_workers"] == 2 and rec["n_tasks"] == 4
    assert rec["extra"]["inertia"] == pytest.approx(seq["extra"]["inertia"], rel=1e-8)


def test_kmeans_stop_event_cancels(manager):
    stop = threading.Event()
    stop.set()
    assert manager.run(km(repetitions=2), stop_event=stop)["status"] == "cancelled"


# ---------------------------------------------------------------- comparison + export
def test_comparison_has_speedup(manager):
    manager.run(mc())
    manager.run(mc(mode="multiprocessing", workers=2))
    df = manager.compare()
    assert {"speedup", "efficiency"} <= set(df.columns)
    assert df[df["mode"] == "multiprocessing"]["speedup"].notna().all()


def test_csv_export(manager, tmp_path):
    manager.run(mc())
    manager.run(failing_kmeans())                           # failed experiments are exported too
    path = manager.export_csv(str(tmp_path / "h.csv"))
    lines = open(path, encoding="utf-8").read().strip().splitlines()
    assert len(lines) == 3 and "execution_time" in lines[0]


def test_pdf_export(manager, tmp_path):
    manager.run(mc())
    manager.run(mc(mode="multiprocessing", workers=2))
    manager.run(failing_kmeans())
    path = manager.export_pdf(str(tmp_path / "r.pdf"))
    with open(path, "rb") as f:
        assert f.read(4) == b"%PDF"


def test_pdf_export_with_no_experiments(manager, tmp_path):
    path = manager.export_pdf(str(tmp_path / "empty.pdf"))
    assert open(path, "rb").read(4) == b"%PDF"


# ---------------------------------------------------------------- benchmark suite
def test_build_suite_layout():
    configs = build_suite("monte_carlo", sizes=[100, 200], workers=[1, 2, 4])
    # per size: 1 sequential + 2 modes x 3 worker counts
    assert len(configs) == 2 * (1 + 2 * 3)
    assert configs[0].mode == "sequential" and configs[0].n_workers == 1


def test_run_suite_and_report(manager, tmp_path):
    configs = build_suite("monte_carlo", sizes=[20_000], workers=[1, 2], modes=["multiprocessing"])
    experiments = run_suite(manager, configs, progress=None)
    assert all(e["status"] == "completed" for e in experiments)
    paths = write_report(manager, experiments, str(tmp_path / "out"))
    assert open(paths["pdf"], "rb").read(4) == b"%PDF"
    assert "speedup" in open(paths["comparison_csv"]).readline()
