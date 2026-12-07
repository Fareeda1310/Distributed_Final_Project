"""Phase 3 / P3 + P5: a worker killed during a K-Means experiment, end to end through the ExperimentManager."""

import pytest

import experiment_manager                       # noqa: F401
from experiment_manager import ExperimentConfig, ExperimentManager
from performance.analysis import is_clean

PARAMS = {"n_clusters": 4, "max_iterations": 150, "tolerance": 0.0}


@pytest.fixture(scope="module")
def manager(tmp_path_factory):
    from kmeans_engine.dask_engine import DASK_REGISTRY
    yield ExperimentManager(str(tmp_path_factory.mktemp("results")))
    DASK_REGISTRY.close_all()


def test_kmeans_worker_kill_is_recovered_and_recorded(manager):
    clean = manager.run(ExperimentConfig(engine="kmeans", mode="distributed", n_workers=2, data_size=300000,
                                         seed=7, name="p3-clean", params=dict(PARAMS)))
    hurt = manager.run(ExperimentConfig(engine="kmeans", mode="distributed", n_workers=2, data_size=300000, seed=7,
                                        repetitions=3, name="p3-kill",
                                        params={**PARAMS, "kill_worker_after": 0.6}))
    assert clean["status"] == "completed" and clean["fault_events"] == []
    assert hurt["status"] == "completed"

    events = hurt["fault_events"]
    # P2: every repetition keeps its own events. Dask may hold a replica of a chunk, so not every kill costs data;
    # the kill itself is always recorded, and at least one of the repetitions had to recover.
    assert {e["repetition"] for e in events if e["event"] == "worker_killed"} == {1, 2, 3}
    assert all("category" in e for e in events)                      # P1 schema
    kills = [e for e in events if e["event"] == "worker_killed"]
    assert kills, "the kill did not land inside the fit"
    summary = hurt["fault_summary"]
    assert summary["failures"] >= 1 and summary["retries"] >= 1 and summary["recoveries"] >= 1

    # same answer as the clean experiment in EVERY repetition: the recovery does not change the clustering
    for run in hurt["result_summary"]["runs"]:
        assert run["summary"]["inertia"] == clean["result_summary"]["runs"][0]["summary"]["inertia"]
        assert run["summary"]["centroids"] == clean["result_summary"]["runs"][0]["summary"]["centroids"]
        assert run["summary"]["cluster_sizes"] == clean["result_summary"]["runs"][0]["summary"]["cluster_sizes"]
    assert any(run["summary"]["recovered"] for run in hurt["result_summary"]["runs"])

    # a recovered run never enters a speedup comparison
    assert all(r["fault_injected"] for r in hurt["records"])
    assert not any(is_clean(r) for r in hurt["records"])
    assert any(r["extra"]["recovered"] for r in hurt["records"])
    assert all(is_clean(r) for r in clean["records"])


def test_kill_worker_after_needs_distributed_mode(manager):
    cfg = ExperimentConfig(engine="kmeans", mode="multiprocessing", n_workers=2, data_size=2000, seed=1,
                           name="p3-bad-mode", params={"kill_worker_after": 0.6})
    exp = manager.run(cfg)
    assert exp["status"] == "failed"
    assert "distributed" in (exp.get("error") or "")
