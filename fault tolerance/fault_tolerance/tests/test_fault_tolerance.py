"""Tests of the fault tolerance engine. Run:  python -m pytest fault_tolerance -v"""

import threading

import pytest

from distributed_infrastructure import close_cluster, create_cluster
from fault_tolerance import FaultTolerantRunner
from fault_tolerance.sample_tasks import busy_work, slow_square


@pytest.fixture
def own_cluster():
    """A fresh cluster per test: tests that kill workers must not disturb others."""
    cluster, client = create_cluster(n_workers=2)
    try:
        yield client
    finally:
        close_cluster(cluster, client)


def test_no_failures(client):
    report = FaultTolerantRunner(client).run(busy_work, [1000] * 6)
    assert report["status"] == "completed"
    assert report["results"] == [busy_work(1000)] * 6
    assert report["failed_tasks"] == 0 and report["worker_failures"] == 0
    assert report["completed_tasks"] == 6


def test_empty_task_list(client):
    report = FaultTolerantRunner(client).run(busy_work, [])
    assert report["status"] == "completed" and report["n_tasks"] == 0


def test_failed_task_is_retried(client):
    report = FaultTolerantRunner(client, max_retries=3).run(
        slow_square, list(range(5)), fail_tasks={2: 2})        # task 2 fails twice
    assert report["status"] == "completed"
    assert report["results"] == [0, 1, 4, 9, 16]
    assert report["retried_tasks"] == 1
    assert report["failed_attempts"] == 2
    names = [e["event"] for e in report["events"]]
    assert names.count("task_failed") == 2 and names.count("task_rescheduled") == 2


def test_task_that_always_fails_is_reported(client):
    report = FaultTolerantRunner(client, max_retries=1).run(
        slow_square, list(range(4)), fail_tasks={1: 99})
    assert report["status"] == "partial"
    assert report["failed_task_ids"] == [1]
    assert report["results"][1] is None
    assert report["results"][0] == 0 and report["results"][3] == 9
    assert report["completed_tasks"] == 3


def test_progress_callback(client):
    seen = []
    FaultTolerantRunner(client).run(busy_work, [500] * 4, progress_cb=seen.append)
    assert seen and seen[-1]["completed_tasks"] == 4 and seen[-1]["progress"] == 1.0


def test_stop_event_cancels(client):
    stop = threading.Event()
    stop.set()
    report = FaultTolerantRunner(client).run(slow_square, list(range(6)), stop_event=stop)
    assert report["status"] == "cancelled"


def test_worker_killed_dynamic_scheduling_recovers(own_cluster):
    """The required scenario: start, kill a worker, detect it, recover, finish."""
    data = list(range(16))
    report = FaultTolerantRunner(own_cluster).run(slow_square, data, kill_worker_after=1.0)

    names = [e["event"] for e in report["events"]]
    assert "worker_killed" in names
    assert "worker_lost" in names                       # failure detected
    assert report["worker_failures"] >= 1
    assert report["status"] == "completed"              # computation finished
    assert report["results"] == [x * x for x in data]   # and is correct

    summary = next(e for e in report["events"] if e["event"] == "recovery_summary")
    assert summary["tasks_assigned_to_failed_worker"] > 0
    assert summary["not_recovered"] == 0


def test_worker_killed_static_scheduling_loses_tasks(own_cluster):
    """Static pinning: tasks of the dead worker cannot move, so they are lost."""
    report = FaultTolerantRunner(own_cluster, timeout=6).run(
        slow_square, list(range(12)), scheduling="static", kill_worker_after=0.8)
    assert report["status"] == "partial"
    assert report["lost_tasks"] > 0
    assert report["completed_tasks"] + report["lost_tasks"] == 12
    assert any(e["event"] == "timeout" for e in report["events"])


def test_kill_is_skipped_when_run_is_shorter_than_delay(client):
    report = FaultTolerantRunner(client).run(busy_work, [100] * 2, kill_worker_after=30)
    assert report["status"] == "completed"
    assert any(e["event"] == "kill_skipped" for e in report["events"])


def test_invalid_arguments(client):
    with pytest.raises(ValueError):
        FaultTolerantRunner(None)
    with pytest.raises(ValueError):
        FaultTolerantRunner(client, max_retries=-1)
    with pytest.raises(ValueError):
        FaultTolerantRunner(client).run(busy_work, [1], scheduling="random")
