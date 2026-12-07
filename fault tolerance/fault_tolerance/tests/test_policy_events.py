"""Unit tests (no cluster) for RetryPolicy, classify_error and the event schema,
plus engine tests for classification and back-off."""

import pytest

from fault_tolerance import FaultTolerantRunner, InjectedFailure, RetryPolicy, classify_error
from fault_tolerance.events import CATEGORIES, EVENT_CATEGORY, count_by_category, make_event
from fault_tolerance.sample_tasks import raises_value_error, slow_square


def test_backoff_sequence_with_cap():
    p = RetryPolicy(max_retries=5, base_delay=0.1, factor=2, max_delay=0.4)
    assert [p.delay(a) for a in (1, 2, 3, 4)] == [0.1, 0.2, 0.4, 0.4]


def test_default_policy_is_immediate_and_deterministic():
    p = RetryPolicy()
    assert [p.delay(a) for a in (1, 2, 3)] == [0.0, 0.0, 0.0]


def test_jitter_is_bounded():
    p = RetryPolicy(base_delay=0.1, jitter=0.05)
    assert all(0.1 <= p.delay(1) <= 0.15 for _ in range(50))


def test_invalid_policy():
    with pytest.raises(ValueError):
        RetryPolicy(max_retries=-1)
    with pytest.raises(ValueError):
        RetryPolicy(factor=0.5)
    with pytest.raises(ValueError):
        RetryPolicy(base_delay=-1)


@pytest.mark.parametrize("exc,expected", [
    (ValueError("x"), "permanent"), (TypeError("x"), "permanent"),
    (ZeroDivisionError(), "permanent"), (KeyError("k"), "permanent"),
    (OSError("net"), "transient"), (TimeoutError(), "transient"),
    (ConnectionResetError(), "transient"),
    (InjectedFailure("x"), "injected"),
    (RuntimeError("?"), "unknown"),
])
def test_classify_error(exc, expected):
    assert classify_error(exc) == expected


def test_classify_known_dask_errors():
    from distributed.comm.core import CommClosedError
    from distributed.scheduler import KilledWorker
    assert classify_error(CommClosedError("x")) == "transient"
    assert classify_error(KilledWorker) == "transient"


def test_subclass_of_value_error_is_permanent():
    class MyBug(ValueError):
        pass
    assert classify_error(MyBug()) == "permanent"


def test_should_retry_respects_limit_and_class():
    p = RetryPolicy(max_retries=2)
    assert p.should_retry(0, "transient") and p.should_retry(1, "unknown")
    assert not p.should_retry(2, "transient")
    assert not p.should_retry(0, "permanent")


def test_make_event_is_additive():
    e = make_event("task_rescheduled", 1.5, task_id=3)
    assert e["event"] == "task_rescheduled" and e["time"] == 1.5 and e["task_id"] == 3
    assert e["category"] == "retry" and e["schema"] == 1


def test_every_known_event_has_valid_category():
    assert set(EVENT_CATEGORY.values()) <= set(CATEGORIES)


def test_count_by_category_has_all_keys():
    counts = count_by_category([make_event("task_failed", 0), make_event("task_failed", 1)])
    assert counts["failure"] == 2 and counts["retry"] == 0 and set(counts) >= set(CATEGORIES)


# ------------------------------------------------------------------ engine

def test_permanent_error_is_not_retried(client):
    report = FaultTolerantRunner(client, max_retries=3).run(raises_value_error, [1, 2])
    names = [e["event"] for e in report["events"]]
    assert report["status"] == "failed"
    assert names.count("task_rescheduled") == 0 and names.count("task_gave_up") == 2
    assert report["failed_attempts"] == 2
    gave_up = next(e for e in report["events"] if e["event"] == "task_gave_up")
    assert gave_up["reason"] == "permanent_error" and gave_up["error_class"] == "permanent"


def test_injected_failure_is_retried_with_growing_delay(client):
    policy = RetryPolicy(max_retries=3, base_delay=0.1, factor=2)
    report = FaultTolerantRunner(client, retry_policy=policy).run(
        slow_square, list(range(3)), fail_tasks={1: 3})
    assert report["status"] == "completed" and report["results"] == [0, 1, 4]
    delays = [e["delay"] for e in report["events"] if e["event"] == "task_rescheduled"]
    assert delays == [0.1, 0.2, 0.4]
    # the waits really happened: 0.1+0.2+0.4 plus execution time
    assert report["elapsed"] >= 0.7


def test_report_events_all_have_category_and_counts(client):
    report = FaultTolerantRunner(client, max_retries=2).run(
        slow_square, list(range(4)), fail_tasks={0: 1, 2: 99})
    assert all(e["category"] in CATEGORIES and e["schema"] == 1 for e in report["events"])
    c = report["event_counts"]
    assert c["retry"] == 3 and c["failure"] >= 3     # 1 + 2 reschedules; failures + give-up
    assert sum(c.values()) == len(report["events"])


def test_old_event_names_still_present(client):
    report = FaultTolerantRunner(client).run(slow_square, [1, 2], fail_tasks={0: 1})
    names = {e["event"] for e in report["events"]}
    assert {"task_failed", "task_rescheduled"} <= names


def test_invalid_retry_policy_type(client):
    with pytest.raises(ValueError):
        FaultTolerantRunner(client, retry_policy={"max_retries": 1})
