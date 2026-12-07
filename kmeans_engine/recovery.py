"""Worker-failure recovery for the Dask K-Means engine (Phase 3 / P3).

What goes wrong without it (reproduced, not assumed):
    ``client.scatter`` data lives ONLY on the workers. When a worker dies, Dask cannot rebuild that data
    (there is no task that produced it), so the scheduler logs "lost scattered data, which can't be recovered"
    and every task that needs it fails with ``FutureCancelledError``. The whole fit used to fail.

What this module does:
    The original data is still on the driver, so only the lost chunks are scattered again and only the tasks
    of those chunks run again. Same chunk + same centroids = same statistics, and the statistics are still
    aggregated in chunk order, so inertia / centroids / labels are identical to a run without failures.

    - failures are classified with the P1 ``classify_error`` (permanent errors are raised at once)
    - retries are bounded and delayed by the P1 ``RetryPolicy`` (back-off)
    - every step is logged with the P1 event schema (``make_event``: failure / retry / recovery / ...)
    - the time spent recovering is recorded SEPARATELY (``recovery_time``), never hidden in a timing
"""

import os
import signal
import sys
import threading
import time

import numpy as np

from . import kmeans_core

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_fault_tolerance():
    """The P1 package lives in the folder ``fault tolerance/`` (a space in its name): put it on sys.path."""
    folder = os.path.join(PROJECT_ROOT, "fault tolerance")
    if os.path.isdir(os.path.join(folder, "fault_tolerance")) and folder not in sys.path:
        sys.path.insert(0, folder)
    from fault_tolerance.events import count_by_category, make_event
    from fault_tolerance.policy import RetryPolicy, classify_error, is_retryable

    return RetryPolicy, classify_error, is_retryable, make_event, count_by_category


(RetryPolicy, classify_error, is_retryable, make_event, count_by_category) = _load_fault_tolerance()

DEFAULT_WAIT_FOR_WORKERS = 30.0     # seconds to wait for the Nanny to bring a killed worker back


class ChunkDataLost(OSError):
    """A scattered chunk disappeared with its worker (found before a step was submitted). Transient: retryable."""


class KMeansRecoveryError(RuntimeError):
    """Recovery gave up (retries used up). The last worker-side error is the ``__cause__``."""


class FaultTracker:
    """Events and counters of one K-Means run. Thread-safe for appends (the kill thread writes too)."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.events = []
        self.failures = 0
        self.retries = 0
        self.workers_lost = 0
        self.chunks_recovered = 0
        self.recovery_rounds = 0
        self.recovery_seconds = 0.0
        self.rescatter_seconds = 0.0
        self.injected = False
        self.recovered = False
        self.kill_time = None
        self.first_failure_time = None
        self._finished = False

    def log(self, event, **info):
        self.events.append(make_event(event, time.perf_counter() - self.t0, **info))

    @property
    def counts(self):
        return count_by_category(self.events)

    def finish(self):
        """Append the ``recovery_summary`` event (once, and only if something happened)."""
        if self._finished or not (self.failures or self.injected):
            return
        self._finished = True
        detection = None
        if self.kill_time is not None and self.first_failure_time is not None:
            detection = self.first_failure_time - self.kill_time
        self.log("recovery_summary", recovered=self.chunks_recovered, not_recovered=0,
                 failures=self.failures, retries=self.retries, recovery_rounds=self.recovery_rounds,
                 recovery_time=self.recovery_seconds, rescatter_time=self.rescatter_seconds,
                 detection_delay=detection)


class WorkerKiller(threading.Thread):
    """Fault injection: kills one worker process ``delay`` seconds after ``start()``.

    ``stop()`` cancels it; if it never fired a ``kill_skipped`` event is logged (the fit was faster).
    """

    def __init__(self, client, tracker, delay, chunk_futures=None):
        super().__init__(daemon=True, name="kmeans-worker-killer")
        self.client, self.tracker, self.delay = client, tracker, float(delay)
        self.chunk_futures = chunk_futures
        self._cancel = threading.Event()
        self.fired = False

    def run(self):
        if self._cancel.wait(self.delay):
            return
        try:
            pids = self.client.run(os.getpid)
            victim = self._pick_victim(sorted(pids))
            pid = pids[victim]
            self.tracker.kill_time = time.perf_counter() - self.tracker.t0
            self.tracker.injected = True
            self.fired = True
            self.tracker.log("worker_killed", worker=victim, pid=int(pid), holds_data=self._holds_data(victim))
            os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        except Exception:       # noqa: BLE001  (client closed meanwhile: nothing to kill)
            pass

    def _holds_data(self, worker):
        try:
            keys = {f.key for f in (self.chunk_futures or [])}
            return bool(keys & set(self.client.has_what([worker]).get(worker, ())))
        except Exception:       # noqa: BLE001
            return None

    def _pick_victim(self, workers):
        """A worker that holds scattered chunks (killing an idle one would test nothing); else the first one."""
        for worker in workers:
            if self._holds_data(worker):
                return worker
        return workers[0]

    def stop(self):
        self._cancel.set()
        if self.is_alive():
            self.join(timeout=10)
        if not self.fired:
            self.tracker.log("kill_skipped", note="computation finished before the kill delay")


def _chunk_array(data, bounds):
    start, end = bounds
    return np.ascontiguousarray(data[start:end])


class ChunkRecovery:
    """Runs one K-Means statistics step on scattered chunks and repairs it if a worker dies.

    ``chunk_futures`` is the SAME list the engine holds; lost entries are replaced in place.
    """

    def __init__(self, client, infrastructure, data, chunk_bounds, chunk_futures, n_workers,
                 policy, tracker, task_fn=None, wait_timeout=DEFAULT_WAIT_FOR_WORKERS):
        self.client, self.infra = client, infrastructure
        self.data, self.bounds, self.chunk_futures = data, chunk_bounds, chunk_futures
        self.n_workers, self.policy, self.tracker = n_workers, policy, tracker
        self.task_fn = task_fn or kmeans_core.compute_chunk_statistics_timed
        self.wait_timeout = wait_timeout
        self.known_workers = set(client.scheduler_info()["workers"])

    # ---------------------------------------------------------------- one step (all chunks)
    def collect(self, centroids, return_labels):
        """``[(statistics, TaskTime), ...]`` in chunk order."""
        n = len(self.chunk_futures)
        pairs = [None] * n
        todo = list(range(n))
        attempt = 0
        recovery_start = None

        while True:
            # Data lost with a worker BETWEEN two steps (the scheduler already cancelled the chunk): this is a
            # failure too, counted and recovered like a failed task, never repaired silently.
            stale = [i for i, f in enumerate(self.chunk_futures) if f.status != "finished"]
            if stale:
                recovery_start = self._begin_recovery(recovery_start)
                attempt += 1
                self._handle_failure(stale, [ChunkDataLost(f"chunk {i} was lost with its worker") for i in stale],
                                     attempt)
            task_futures = [self.infra.submit_task(self.client, self.task_fn, self.chunk_futures[i],
                                                   centroids, return_labels, pure=False) for i in todo]
            # Not gather_results(skip_failed=True): its wait() raises on a future the scheduler cancelled, and a
            # lost worker produces exactly that. Waiting future by future keeps every failure separate.
            failed, errors = [], {}
            for position, future in enumerate(task_futures):
                try:
                    pairs[todo[position]] = future.result()
                except Exception as error:      # noqa: BLE001
                    failed.append(position)
                    errors[position] = error
            if not failed:
                break

            recovery_start = self._begin_recovery(recovery_start)
            failed_ids = [todo[position] for position in failed]
            attempt += 1
            self._handle_failure(failed_ids, [errors[p] for p in failed], attempt)
            todo = failed_ids

        if recovery_start is not None:
            self.tracker.recovery_seconds += time.perf_counter() - recovery_start
            self.tracker.recovered = True
        return pairs

    # ---------------------------------------------------------------- failure handling
    def _begin_recovery(self, recovery_start):
        if recovery_start is None:
            recovery_start = time.perf_counter()
            if self.tracker.first_failure_time is None:
                self.tracker.first_failure_time = recovery_start - self.tracker.t0
        return recovery_start

    def _handle_failure(self, failed_ids, errors, attempt):
        tracker = self.tracker
        classes = [classify_error(e) for e in errors]
        for chunk, error, error_class in zip(failed_ids, errors, classes):
            tracker.failures += 1
            tracker.log("task_failed", task_id=chunk, attempt=attempt,
                        error=f"{type(error).__name__}: {error}", error_class=error_class,
                        retryable=is_retryable(error_class))

        permanent = next((e for e, c in zip(errors, classes) if not is_retryable(c)), None)
        if permanent is not None or not self.policy.should_retry(attempt - 1, "transient"):
            for chunk, error_class in zip(failed_ids, classes):
                tracker.log("task_gave_up", task_id=chunk, attempts=attempt, error_class=error_class,
                            reason="permanent_error" if permanent is not None else "max_retries")
            tracker.finish()
            if permanent is not None:
                raise permanent
            last = errors[-1]
            if type(last).__name__ == "KilledWorker" and hasattr(last, "add_note"):
                last.add_note("K-Means recovery gave up after repeated worker failures.")
            raise KMeansRecoveryError(
                f"K-Means step failed after {attempt - 1} recovery attempt(s): "
                f"{type(last).__name__}: {last}") from last

        delay = self.policy.delay(attempt)
        if delay > 0:
            time.sleep(delay)

        self._wait_for_workers()
        self._detect_worker_changes()
        rescattered, rescatter_seconds = self._rescatter(failed_ids)
        for chunk, error_class in zip(failed_ids, classes):
            tracker.retries += 1
            tracker.log("task_rescheduled", task_id=chunk, attempt=attempt + 1, error_class=error_class,
                        delay=delay, rescattered_chunks=rescattered, rescatter_seconds=rescatter_seconds)
        tracker.recovery_rounds += 1
        tracker.chunks_recovered += len(failed_ids)

    def _wait_for_workers(self):
        try:
            self.client.wait_for_workers(self.n_workers, timeout=self.wait_timeout)
        except Exception:       # noqa: BLE001  (carry on with the workers that are alive)
            self.tracker.log("timeout", note=f"fewer than {self.n_workers} workers after "
                                             f"{self.wait_timeout}s; continuing with the live ones")

    def detect_worker_changes(self):
        """Public: log workers lost / joined since the last look (also when no task was affected)."""
        self._detect_worker_changes()

    def _detect_worker_changes(self):
        current = set(self.client.scheduler_info()["workers"])
        for worker in sorted(self.known_workers - current):
            self.tracker.workers_lost += 1
            self.tracker.log("worker_lost", worker=worker, workers_now=len(current))
        for worker in sorted(current - self.known_workers):
            self.tracker.log("worker_joined", worker=worker, note="replacement worker")
        self.known_workers = current

    # ---------------------------------------------------------------- data repair
    def _lost_chunks(self):
        """Chunks that are not held by any live worker any more."""
        try:
            holders = self.client.who_has(self.chunk_futures)
        except Exception:       # noqa: BLE001
            return list(range(len(self.chunk_futures)))
        return [i for i, f in enumerate(self.chunk_futures)
                if f.status != "finished" or not holders.get(f.key)]

    def _rescatter(self, failed_ids):
        started = time.perf_counter()
        # also every other chunk whose data died with the worker (their tasks may have finished already)
        ids = sorted(set(failed_ids) | set(self._lost_chunks()))
        arrays = [_chunk_array(self.data, self.bounds[i]) for i in ids]
        for i, future in zip(ids, self.client.scatter(arrays, hash=False)):
            self.chunk_futures[i] = future
        elapsed = time.perf_counter() - started
        self.tracker.rescatter_seconds += elapsed
        return ids, elapsed
