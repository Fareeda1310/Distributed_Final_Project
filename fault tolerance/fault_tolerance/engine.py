"""
Fault Tolerance Engine (Member 7)
=================================

Runs a list of independent tasks on a Dask cluster and survives failures.

What it adds on top of Dask / Member 5's infrastructure:

1. Failure DETECTION   - the set of workers is compared every ``check_interval``
                         seconds; a missing worker is logged as ``worker_lost``.
2. Task RECOVERY       - a task that raised an error (or whose worker died too
                         many times) is submitted again, up to ``max_retries``.
                         Dask itself already re-runs tasks that were running on
                         a dead worker; we record which ones they were.
3. Failure INJECTION   - ``kill_worker_after`` kills one worker process,
                         ``fail_tasks`` makes chosen tasks fail on purpose.
4. A REPORT            - events, counters and per-task records that the GUI can
                         show (failed tasks, recovered tasks, lost tasks).

Scheduling and recovery:
    dynamic (default) -> tasks can run on any worker, so tasks of a dead worker
                         are recovered.
    static            -> task i is pinned to one worker. If that worker dies the
                         task can never run again (Dask leaves it pending
                         forever), so it is reported as LOST after ``timeout``.

Usage:
    runner = FaultTolerantRunner(client, max_retries=3)
    report = runner.run(my_function, list_of_tasks, kill_worker_after=1.0)
    report["results"]   # one value per task, in order (None if the task failed)
"""

import os
import signal
import time

from distributed_infrastructure import iter_completed, submit_static, submit_task, submit_tasks

from .events import count_by_category, make_event
from .policy import RetryPolicy, classify_error, is_retryable


class InjectedFailure(Exception):
    """Raised on purpose by ``fail_tasks`` (simulated task failure)."""


def _run_packed(packed):
    """Runs ON THE WORKER. Times the task and reports which worker ran it."""
    func, task, task_id, attempt, fail_attempts = packed
    started = time.time()
    t0 = time.perf_counter()

    if attempt <= fail_attempts:
        raise InjectedFailure(f"injected failure (task {task_id}, attempt {attempt})")

    value = func(task)

    try:
        from distributed import get_worker
        worker = get_worker().address
    except Exception:       # noqa: BLE001
        worker = None

    return {"task_id": task_id, "value": value, "worker": worker,
            "task_time": time.perf_counter() - t0, "started": started,
            "finished": time.time()}


class FaultTolerantRunner:
    def __init__(self, client, max_retries=3, check_interval=0.2, timeout=300,
                 retry_policy=None):
        """
        max_retries     extra attempts for a task that failed
        retry_policy    optional RetryPolicy (back-off). When given it replaces
                        ``max_retries``. Default: immediate retry, as before.
        check_interval  seconds between two worker-list checks
        timeout         give up waiting after this many seconds (tasks still
                        unfinished are reported as lost, never an endless wait)
        """
        if client is None:
            raise ValueError("Dask client cannot be None")
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.client = client
        if retry_policy is None:
            retry_policy = RetryPolicy(max_retries=max_retries)
        elif not isinstance(retry_policy, RetryPolicy):
            raise ValueError("retry_policy must be a RetryPolicy")
        self.retry_policy = retry_policy
        self.max_retries = retry_policy.max_retries
        self.check_interval = check_interval
        self.timeout = timeout

    # ------------------------------------------------------------------ failure injection
    def kill_worker(self):
        """Kill one worker process. Returns (address, pid, keys of tasks assigned to it)."""
        pids = self.client.run(os.getpid)
        victim, pid = sorted(pids.items())[0]
        assigned = list(self.client.processing().get(victim, []))
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        return victim, pid, assigned

    # ------------------------------------------------------------------ main entry point
    def run(self, func, tasks, scheduling="dynamic", kill_worker_after=None,
            fail_tasks=None, progress_cb=None, stop_event=None):
        """
        func               function applied to every task (must be picklable)
        tasks              list of task inputs
        scheduling         "dynamic" or "static"
        kill_worker_after  seconds after start at which one worker is killed
        fail_tasks         {task_id: n} -> task fails on its first n attempts
        progress_cb        called with a dict after every finished task
        stop_event         anything with is_set(); stops the run (status "cancelled")
        """
        if scheduling not in ("dynamic", "static"):
            raise ValueError("scheduling must be 'dynamic' or 'static'")

        tasks = list(tasks)
        n = len(tasks)
        fail_tasks = dict(fail_tasks or {})
        client = self.client

        events = []
        t0 = time.perf_counter()

        def log(event, **info):
            events.append(make_event(event, time.perf_counter() - t0, **info))

        results = [None] * n
        attempts = [1] * n
        done, failed = set(), set()
        task_records = []
        failed_attempts = 0
        cancelled = False
        pending = []             # [(due_time, task_id)] retries waiting for their back-off

        known_workers = set(client.scheduler_info()["workers"])
        n_workers_start = len(known_workers)
        lost_workers = []
        killed = None            # (victim, pid, task ids that were assigned to it)
        last_check = 0.0

        packed = [(func, tasks[i], i, 1, fail_tasks.get(i, 0)) for i in range(n)]
        submit = submit_static if scheduling == "static" else submit_tasks
        futures = submit(client, _run_packed, packed) if n else []
        key_to_id = {f.key: i for i, f in enumerate(futures)}
        stream = iter_completed(futures) if n else None

        def submit_retry(task_id):
            new = submit_task(client, _run_packed,
                              (func, tasks[task_id], task_id, attempts[task_id],
                               fail_tasks.get(task_id, 0)))
            key_to_id[new.key] = task_id
            futures.append(new)
            stream.add(new)

        def notify():
            if progress_cb is None:
                return
            finished = len(done) + len(failed)
            progress_cb({
                "completed_tasks": len(done), "failed_tasks": len(failed),
                "total_tasks": n, "progress": finished / n if n else 1.0,
                "elapsed": time.perf_counter() - t0,
                "active_workers": len(known_workers),
                "retried_tasks": sum(1 for a in attempts if a > 1),
                # live view: tasks re-run after an error + tasks that were on a worker the engine has detected as lost
                "rescheduled_tasks": len({i for i, a in enumerate(attempts) if a > 1}
                                         | (set(killed[2]) if killed is not None and lost_workers else set())),
                "worker_failures": len(lost_workers),
            })

        while stream is not None and (not stream.is_empty() or pending):
            elapsed = time.perf_counter() - t0

            if stop_event is not None and stop_event.is_set():
                cancelled = True
                client.cancel(futures)
                log("cancelled")
                break

            if self.timeout is not None and elapsed > self.timeout:
                log("timeout", note="gave up waiting; unfinished tasks are lost")
                client.cancel(futures)
                break

            # 1. fault injection: kill one worker
            if kill_worker_after is not None and killed is None and elapsed >= kill_worker_after:
                victim, pid, keys = self.kill_worker()
                ids = sorted(key_to_id[k] for k in keys if k in key_to_id)
                killed = (victim, pid, ids)
                log("worker_killed", worker=victim, pid=int(pid), tasks_assigned=ids)

            # 2. fault detection: compare the worker list
            if elapsed - last_check >= self.check_interval:
                last_check = elapsed
                current = set(client.scheduler_info()["workers"])
                for w in sorted(known_workers - current):
                    lost_workers.append(w)
                    log("worker_lost", worker=w, workers_now=len(current))
                for w in sorted(current - known_workers):
                    log("worker_joined", worker=w, note="replacement worker")
                known_workers = current

            # 2b. submit retries whose back-off time has passed (never blocks the loop)
            if pending:
                due = [p for p in pending if p[0] <= elapsed]
                pending[:] = [p for p in pending if p[0] > elapsed]
                for _due, tid in due:
                    submit_retry(tid)

            # 3. collect finished tasks, recover failed ones
            batch = [] if stream.is_empty() else stream.next_batch(block=False)
            if not batch:
                time.sleep(0.02)
                continue

            for fut in batch:
                task_id = key_to_id[fut.key]
                try:
                    out = fut.result()
                except Exception as exc:        # noqa: BLE001
                    failed_attempts += 1
                    error = f"{type(exc).__name__}: {exc}"
                    error_class = classify_error(exc)
                    retryable = is_retryable(error_class)
                    log("task_failed", task_id=task_id, attempt=attempts[task_id], error=error,
                        error_class=error_class, retryable=retryable)

                    if scheduling == "dynamic" and self.retry_policy.should_retry(
                            attempts[task_id] - 1, error_class):
                        delay = self.retry_policy.delay(attempts[task_id])
                        attempts[task_id] += 1
                        log("task_rescheduled", task_id=task_id, attempt=attempts[task_id],
                            error_class=error_class, delay=delay)
                        if delay > 0:
                            pending.append((time.perf_counter() - t0 + delay, task_id))
                        else:
                            submit_retry(task_id)
                    else:
                        failed.add(task_id)
                        if scheduling != "dynamic":
                            reason = "static_scheduling"
                        elif not retryable:
                            reason = "permanent_error"
                        else:
                            reason = "max_retries"
                        log("task_gave_up", task_id=task_id, attempts=attempts[task_id],
                            error_class=error_class, reason=reason)
                    notify()
                    continue

                results[task_id] = out["value"]
                done.add(task_id)
                task_records.append({"task_id": task_id, "worker": out["worker"],
                                     "task_time": out["task_time"], "attempts": attempts[task_id],
                                     "started": out["started"], "finished": out["finished"]})
                notify()

        # ---------------------------------------------------------------- final report
        elapsed = time.perf_counter() - t0
        lost = sorted(set(range(n)) - done - failed)

        if kill_worker_after is not None and killed is None and not cancelled:
            log("kill_skipped", note="computation finished before the kill delay")

        recovered = []
        if killed is not None:
            victim, _pid, assigned = killed
            recovered = [i for i in assigned if i in done]
            killed_at = next(e["time"] for e in events if e["event"] == "worker_killed")
            detected = next((e["time"] for e in events if e["event"] == "worker_lost"), None)
            log("recovery_summary", tasks_assigned_to_failed_worker=len(assigned),
                recovered=len(recovered), not_recovered=len(assigned) - len(recovered),
                detection_delay=None if detected is None else detected - killed_at)

        if cancelled:
            status = "cancelled"
        elif not done and n:
            status = "failed"
        elif failed or lost:
            status = "partial"
        else:
            status = "completed"

        notify()

        return {
            "status": status,
            "scheduling": scheduling,
            "n_tasks": n,
            "completed_tasks": len(done),
            "failed_tasks": len(failed),
            "lost_tasks": len(lost),
            "failed_attempts": failed_attempts,
            "retried_tasks": sum(1 for a in attempts if a > 1),
            "worker_failures": len(lost_workers),
            "n_workers_start": n_workers_start,
            "n_workers_end": len(known_workers),
            "failed_task_ids": sorted(failed),
            "lost_task_ids": lost,
            "recovered_task_ids": recovered,
            "results": results,
            "task_records": sorted(task_records, key=lambda r: r["task_id"]),
            "events": events,
            "event_counts": count_by_category(events),
            "elapsed": elapsed,
        }
