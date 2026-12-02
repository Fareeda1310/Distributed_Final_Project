"""
Extra tests: newer infrastructure functions, Fault Tolerance scenario and
regression tests for the Member 5 audit fixes (F-01 .. F-14).

Run:  python test_cluster_extra.py   (or: pytest test_cluster_extra.py)
"""

import json
import os
import signal
import subprocess
import sys
import time
from unittest.mock import Mock, patch

import psutil

import numpy as np

from distributed_infrastructure import (
    create_cluster,
    close_cluster,
    get_workers_info,
    get_cluster_status,
    split_data,
    split_into_n_chunks,
    chunk_ranges,
    aggregate_min,
    aggregate_max,
    aggregate_concat,
    aggregate_counts,
    aggregate_sum,
    submit_task,
    submit_tasks,
    submit_static,
    gather_results,
    iter_completed,
    run_with_retry,
    Timer,
    get_system_info,
    speedup,
    efficiency,
)


# Helper Functions

def square(x):
    return x * x


def fail_on_three(x):
    if x == 3:
        raise RuntimeError("Intentional failure")
    return x


def slow_square(x):
    time.sleep(0.5)
    return x * x


def get_pid(_=None):
    return os.getpid()


def allocate_memory(megabytes):
    block = bytearray(megabytes * 1024 * 1024)
    return len(block)


def expect_error(function, expected_error, test_name):
    try:
        function()
    except expected_error as error:
        print(f"Passed - {test_name}: {error}")
    else:
        raise AssertionError(f"{test_name}: Expected {expected_error.__name__}")


# Chunk Manager

def test_chunk_additions():
    print("\n========== CHUNK MANAGER (NEW) ==========")

    chunks = split_into_n_chunks(list(range(10)), 3)
    print("split_into_n_chunks(10, 3):", chunks)
    assert len(chunks) == 3
    assert sum(len(c) for c in chunks) == 10

    # More chunks than items -> one item per chunk
    assert len(split_into_n_chunks([1, 2], 10)) == 2
    assert split_into_n_chunks([], 3) == []

    arr_chunks = split_into_n_chunks(np.arange(100), 4)
    assert len(arr_chunks) == 4
    assert all(len(c) == 25 for c in arr_chunks)

    expect_error(lambda: split_into_n_chunks(None, 3), ValueError, "None Data")
    expect_error(lambda: split_into_n_chunks([1], 0), ValueError, "Zero Chunks")
    expect_error(lambda: split_into_n_chunks([1], 2.5), TypeError, "Float Chunks")
    expect_error(lambda: split_into_n_chunks(5, 2), TypeError, "Not Sized")

    ranges = chunk_ranges(10, 4)
    print("chunk_ranges(10, 4):", ranges)
    assert ranges == [(0, 4), (4, 8), (8, 10)]
    assert chunk_ranges(0, 4) == []
    assert chunk_ranges(3, 10) == [(0, 3)]

    expect_error(lambda: chunk_ranges(-1, 4), ValueError, "Negative Total")
    expect_error(lambda: chunk_ranges(True, 4), ValueError, "Boolean Total")
    expect_error(lambda: chunk_ranges(10, 0), ValueError, "Zero Chunk Size")


# Aggregation

def test_aggregation_additions():
    print("\n========== AGGREGATION (NEW) ==========")

    assert aggregate_min([5, 1, 3]) == 1
    assert aggregate_max([5, 1, 3]) == 5
    assert aggregate_min([2.5, -1.5]) == -1.5

    expect_error(lambda: aggregate_min([]), ValueError, "Empty Min")
    expect_error(lambda: aggregate_max(None), ValueError, "None Max")
    expect_error(lambda: aggregate_max([1, "a"]), TypeError, "Non-numeric Max")
    expect_error(lambda: aggregate_min([True, 2]), TypeError, "Boolean Min")

    joined = aggregate_concat([np.array([1, 2]), np.array([3]), np.array([4, 5])])
    print("aggregate_concat:", joined)
    np.testing.assert_array_equal(joined, np.array([1, 2, 3, 4, 5]))

    joined_2d = aggregate_concat([np.ones((2, 3)), np.zeros((1, 3))])
    assert joined_2d.shape == (3, 3)

    expect_error(lambda: aggregate_concat([]), ValueError, "Empty Concat")
    expect_error(lambda: aggregate_concat(None), ValueError, "None Concat")

    merged = aggregate_counts([{1: 2, 2: 1}, {1: 3, 5: 4}])
    print("aggregate_counts:", merged)
    assert merged == {1: 5, 2: 1, 5: 4}

    expect_error(lambda: aggregate_counts([]), ValueError, "Empty Counts")
    expect_error(lambda: aggregate_counts([[1, 2]]), TypeError, "Non-dict Counts")
    expect_error(lambda: aggregate_counts([{1: "a"}]), TypeError, "Non-numeric Count")


# Utils

def test_utils():
    print("\n========== UTILS ==========")

    with Timer() as timer:
        time.sleep(0.1)

    print("Timer elapsed:", timer.elapsed)
    assert 0.09 <= timer.elapsed < 1.0

    info = get_system_info()
    print("System info:", info)
    assert info["cpu_cores"] >= 1
    assert info["total_memory"] > 0
    assert 0 <= info["memory_percent"] <= 100

    assert speedup(10, 2) == 5
    assert efficiency(10, 2, 5) == 1.0
    assert efficiency(10, 5, 4) == 0.5

    expect_error(lambda: speedup(10, 0), ValueError, "Zero Parallel Time")
    expect_error(lambda: speedup(-1, 2), ValueError, "Negative Time")
    expect_error(lambda: efficiency(10, 2, 0), ValueError, "Zero Workers")
    expect_error(lambda: efficiency(10, 2, True), ValueError, "Boolean Workers")


# Task Scheduler

def test_scheduler_additions(client):
    print("\n========== TASK SCHEDULER (NEW) ==========")

    # Default pure value is False
    key_1 = submit_task(client, square, 7).key
    key_2 = submit_task(client, square, 7).key
    assert key_1 != key_2
    print("Default pure=False gives different keys: True")

    # Pin a task to a specific worker
    worker_address = list(client.scheduler_info()["workers"])[0]
    future = submit_task(client, get_pid, 0, workers=[worker_address])
    pid = future.result()
    print("Pinned task ran in process:", pid)
    assert isinstance(pid, int)

    # Static scheduling: round-robin placement
    futures = submit_static(client, get_pid, range(6))
    assert len(futures) == 6
    results = gather_results(client, futures)
    print("Static scheduling PIDs:", results)
    assert len(set(results)) == len(client.scheduler_info()["workers"])

    squares = gather_results(client, submit_static(client, square, range(6)))
    assert squares == [0, 1, 4, 9, 16, 25]

    expect_error(
        lambda: submit_static(None, square, [1]), ValueError, "None Client"
    )
    expect_error(
        lambda: submit_static(client, "not callable", [1]), TypeError, "Bad Function"
    )
    expect_error(
        lambda: submit_static(client, square, None), ValueError, "None Data"
    )

    # Dynamic scheduling with workers= argument
    dynamic = gather_results(
        client, submit_tasks(client, square, [1, 2, 3], workers=[worker_address])
    )
    assert dynamic == [1, 4, 9]

    # gather_results with failures
    futures = submit_tasks(client, fail_on_three, range(6))
    results, failed = gather_results(client, futures, skip_failed=True)
    print("Results:", results, "| Failed tasks:", len(failed))
    assert results == [0, 1, 2, 4, 5]
    assert len(failed) == 1

    # Without skip_failed the first exception is raised
    futures = submit_tasks(client, fail_on_three, range(6))
    expect_error(
        lambda: gather_results(client, futures), RuntimeError, "Failed Task Raised"
    )

    # iter_completed
    futures = submit_tasks(client, square, range(5))
    completed = sorted(f.result() for f in iter_completed(futures))
    assert completed == [0, 1, 4, 9, 16]
    print("iter_completed results:", completed)

    # run_with_retry
    retried = gather_results(client, run_with_retry(client, square, range(4)))
    assert retried == [0, 1, 4, 9]

    expect_error(
        lambda: run_with_retry(client, square, [1], retries=-1),
        ValueError,
        "Negative Retries"
    )
    expect_error(
        lambda: run_with_retry(client, square, [1], retries=True),
        ValueError,
        "Boolean Retries"
    )

    # Cluster status for the GUI
    status = get_cluster_status(client)
    print("Cluster status workers:", status["n_workers"])
    assert status["n_workers"] == len(get_workers_info(client))
    assert status["dashboard"]


# Fault Tolerance

def test_fault_tolerance():
    """
    1. Start a distributed computation.
    2. Terminate one worker during execution.
    3. Detect the failure.
    4. Tasks are rescheduled (retries).
    5. Computation completes.
    """

    print("\n========== FAULT TOLERANCE TEST ==========")

    cluster, client = create_cluster(n_workers=2)

    try:
        workers_before = len(client.scheduler_info()["workers"])
        print("Workers before failure:", workers_before)
        assert workers_before == 2

        data = list(range(12))

        futures = run_with_retry(client, slow_square, data, retries=3)

        # Let the workers start executing, then kill one of them
        time.sleep(1.0)

        pids = client.run(get_pid)
        victim_address, victim_pid = next(iter(pids.items()))

        print(f"Terminating worker {victim_address} (PID {victim_pid})")

        kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
        os.kill(victim_pid, kill_signal)

        # Failure detection: the scheduler must drop the dead worker
        detected = False
        deadline = time.time() + 30

        while time.time() < deadline:
            current = set(client.scheduler_info()["workers"])

            if victim_address not in current:
                detected = True
                break

            time.sleep(0.2)

        print("Worker failure detected by scheduler:", detected)
        assert detected, "Scheduler did not detect worker failure"

        # Recovery: all tasks must still complete
        results = gather_results(client, futures)

        print("Recovered results:", results)

        assert results == [x * x for x in data]

        print("All tasks were rescheduled and completed after worker failure")

        workers_after = len(client.scheduler_info()["workers"])
        print("Workers after recovery:", workers_after)
        assert workers_after >= 1

    finally:
        close_cluster(cluster, client)


# ============================================================
# Audit fix regression tests
# ============================================================

def test_import_does_not_load_numpy():
    """F-01: importing the package must not load NumPy / pandas."""

    code = (
        "import sys, distributed_infrastructure; "
        "assert 'numpy' not in sys.modules, 'numpy was imported'; "
        "assert 'pandas' not in sys.modules, 'pandas was imported'"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, timeout=120,
        cwd=os.path.dirname(os.path.abspath(__file__)) or "."
    )

    assert result.returncode == 0, result.stderr
    print("Passed - Import Does Not Load NumPy")


def test_memory_limit_configuration():
    """F-03 / F-14: memory limit and processes are configurable."""

    cluster, client = create_cluster(
        n_workers=1, memory_limit="300MB", processes=False
    )

    try:
        worker = next(iter(client.scheduler_info()["workers"].values()))
        assert 0 < worker["memory_limit"] <= 300 * 1024**2
        assert submit_task(client, square, 6).result() == 36
    finally:
        close_cluster(cluster, client)

    expect_error(
        lambda: create_cluster(processes="yes"), TypeError, "Non-boolean Processes"
    )

    env = dict(os.environ, DISTRIBUTED_MEMORY_LIMIT="2GB")
    result = subprocess.run(
        [sys.executable, "-c",
         "from distributed_infrastructure.config import MEMORY_LIMIT; print(MEMORY_LIMIT)"],
        capture_output=True, text=True, env=env, timeout=120,
        cwd=os.path.dirname(os.path.abspath(__file__)) or "."
    )

    assert result.stdout.strip() == "2GB", result.stdout + result.stderr
    print("Passed - Memory Limit Configuration")


def test_keyboard_interrupt_cleanup():
    """F-05: the cluster is closed even on KeyboardInterrupt."""

    mock_cluster = Mock()

    with patch(
        "distributed_infrastructure.cluster_manager.LocalCluster",
        return_value=mock_cluster
    ), patch(
        "distributed_infrastructure.cluster_manager.Client",
        side_effect=KeyboardInterrupt()
    ):
        expect_error(lambda: create_cluster(), KeyboardInterrupt, "Interrupted Client")

    mock_cluster.close.assert_called_once()


def test_aggregation_audit_fixes():
    """F-06 / F-08."""

    expect_error(lambda: aggregate_min([1, float("nan"), 0]), ValueError, "NaN Min")
    expect_error(lambda: aggregate_max([float("nan"), 1]), ValueError, "NaN Max")

    total = aggregate_sum([np.int64(2**62), np.int64(2**62)])
    assert total == 2**63 and isinstance(total, int)
    print("Passed - Integer Sum Does Not Overflow:", total)


def test_chunk_audit_fixes():
    """F-07 / F-11."""

    assert [len(c) for c in split_into_n_chunks(list(range(10)), 4)] == [3, 3, 2, 2]
    assert [len(c) for c in split_into_n_chunks(list(range(9)), 4)] == [3, 2, 2, 2]
    assert len(split_into_n_chunks(list(range(13)), 8)) == 8
    assert [x for c in split_into_n_chunks(list(range(13)), 5) for x in c] == list(range(13))

    ranges = chunk_ranges(np.int64(10), np.int64(3))
    assert all(type(v) is int for pair in ranges for v in pair)
    assert json.loads(json.dumps(ranges)) == [list(p) for p in ranges]
    print("Passed - Balanced Chunks and Python-int Ranges")


def test_utils_audit_fixes():
    """F-09 / F-10."""

    expect_error(lambda: speedup(0, 1), ValueError, "Zero Sequential Time")
    expect_error(lambda: speedup(float("nan"), 1), ValueError, "NaN Time")
    expect_error(lambda: speedup(1, float("inf")), ValueError, "Infinite Time")
    assert efficiency(10, 5, np.int64(2)) == 1.0

    info = get_system_info()
    assert 0 <= info["cpu_percent"] <= 100
    assert info["cpu_cores"] >= 1


def test_gather_results_audit_fixes(client):
    """F-02 (timeout argument) / F-13 (keep_indices)."""

    results, failed = gather_results(
        client, submit_tasks(client, fail_on_three, range(6)),
        skip_failed=True, keep_indices=True
    )

    assert results == {0: 0, 1: 1, 2: 2, 4: 4, 5: 5}
    assert list(failed) == [3]

    expect_error(
        lambda: gather_results(client, [], timeout=-1), ValueError, "Negative Timeout"
    )

    slow = submit_tasks(client, slow_square, range(4))
    expect_error(
        lambda: gather_results(client, slow, timeout=0.05), TimeoutError, "Short Timeout"
    )
    assert gather_results(client, slow, timeout=60) == [0, 1, 4, 9]


def test_static_scheduling_hang_is_bounded():
    """F-02: tasks pinned to a dead worker never finish; the timeout protects the caller."""

    cluster, client = create_cluster(n_workers=2)

    try:
        futures = submit_static(client, slow_square, range(8))
        time.sleep(0.7)

        victim_pid = next(iter(client.run(get_pid).values()))
        os.kill(victim_pid, getattr(signal, "SIGKILL", signal.SIGTERM))

        start = time.time()
        expect_error(
            lambda: gather_results(client, futures, timeout=10),
            TimeoutError,
            "Static Scheduling After Worker Death"
        )
        assert time.time() - start < 20
    finally:
        close_cluster(cluster, client)


def test_killed_worker_message():
    """F-03: a worker killed by the memory limit gives an actionable message."""

    cluster, client = create_cluster(n_workers=1, memory_limit="200MB")

    try:
        future = submit_task(client, allocate_memory, 600)

        try:
            gather_results(client, [future], timeout=120)
        except Exception as error:
            assert type(error).__name__ == "KilledWorker", repr(error)

            if hasattr(error, "add_note"):
                assert any("memory" in note for note in error.__notes__)

            print("Passed - KilledWorker has memory hint")
        else:
            raise AssertionError("Expected KilledWorker")
    finally:
        close_cluster(cluster, client)


def test_no_process_leak_after_close():
    """F-12: real (not mocked) cleanup check."""

    def workers_alive():
        return [
            p for p in psutil.Process().children(recursive=True)
            if "resource_tracker" not in " ".join(p.cmdline())
        ]

    before = len(workers_alive())

    for _ in range(2):
        cluster, client = create_cluster(n_workers=2)
        close_cluster(cluster, client)

    deadline = time.time() + 15

    while time.time() < deadline and len(workers_alive()) > before:
        time.sleep(0.2)

    assert len(workers_alive()) <= before, "Worker processes leaked"
    print("Passed - No Process Leak After close_cluster")


# Main

def main():
    test_chunk_additions()
    test_aggregation_additions()
    test_utils()
    test_import_does_not_load_numpy()
    test_aggregation_audit_fixes()
    test_chunk_audit_fixes()
    test_utils_audit_fixes()
    test_keyboard_interrupt_cleanup()
    test_memory_limit_configuration()

    cluster, client = create_cluster(n_workers=2)

    try:
        test_scheduler_additions(client)
        test_gather_results_audit_fixes(client)
    finally:
        close_cluster(cluster, client)

    test_fault_tolerance()
    test_static_scheduling_hang_is_bounded()
    test_killed_worker_message()
    test_no_process_leak_after_close()

    print("\nAll Extra Tests Passed!")


if __name__ == "__main__":
    main()