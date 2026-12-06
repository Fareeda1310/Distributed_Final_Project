"""
Task scheduling and load balancing study (requirements 5.1 and 5.2).

Two scheduling approaches, executed with real worker processes and timed
per task and per worker:

* STATIC   - every task is assigned to a worker BEFORE execution starts.
             Strategies: ``block`` (contiguous slices), ``round_robin`` and
             ``lpt`` (Longest Processing Time first: a load-balancing strategy
             that uses a cost estimate per task).
* DYNAMIC  - tasks wait in a shared queue and a worker takes a new one as soon
             as it becomes free (``multiprocessing.Pool.imap_unordered``).

Typical use (also what ``python -m performance.benchmark`` does):

    costs    = skewed_costs(200, skew=6)            # uneven tasks
    out      = compare_scheduling(cpu_task, costs, n_workers=4, costs=costs)
    print(out["table"])                             # before / after comparison

``func`` must be a top-level function (picklable) - required on Windows.
"""

import heapq
import multiprocessing as mp
import os
import queue as queue_module
import random
import threading
import time

from .metrics import (communication_overhead, coefficient_of_variation,
                      load_imbalance, worker_utilization)

STATIC_STRATEGIES = ("block", "round_robin", "lpt")


# --------------------------------------------------------------------------- workload helpers
def cpu_task(iterations):
    """Deterministic CPU-bound task: cost is proportional to ``iterations``."""
    total = 0
    for i in range(int(iterations)):
        total += (i * i) % 7
    return total


def skewed_costs(n_tasks, skew=5.0, base=20_000, seed=0):
    """Task costs (loop iterations) that grow along the list: the last tasks are
    ``1 + skew`` times heavier than the first. ``skew=0`` gives equal tasks.
    This is the classic situation where static block scheduling is unbalanced."""
    rng = random.Random(seed)
    costs = []
    for i in range(n_tasks):
        position = i / (n_tasks - 1) if n_tasks > 1 else 0.0
        costs.append(int(base * (1.0 + skew * position ** 2) * rng.uniform(0.9, 1.1)))
    return costs


# --------------------------------------------------------------------------- assignment (static)
def assign_tasks(n_tasks, n_workers, strategy="block", costs=None):
    """Return one list of task indices per worker."""
    if n_tasks < 0 or n_workers <= 0:
        raise ValueError("n_tasks must be >= 0 and n_workers > 0")
    if strategy not in STATIC_STRATEGIES:
        raise ValueError(f"strategy must be one of {STATIC_STRATEGIES}")

    groups = [[] for _ in range(n_workers)]

    if strategy == "block":
        base, extra = divmod(n_tasks, n_workers)
        start = 0
        for w in range(n_workers):
            size = base + (1 if w < extra else 0)
            groups[w] = list(range(start, start + size))
            start += size
    elif strategy == "round_robin":
        for i in range(n_tasks):
            groups[i % n_workers].append(i)
    else:  # lpt
        if costs is None or len(costs) != n_tasks:
            raise ValueError("'lpt' needs one cost per task")
        heap = [(0.0, w) for w in range(n_workers)]        # (load, worker)
        heapq.heapify(heap)
        for i in sorted(range(n_tasks), key=lambda t: costs[t], reverse=True):
            load, w = heapq.heappop(heap)
            groups[w].append(i)
            heapq.heappush(heap, (load + costs[i], w))
        for g in groups:
            g.sort()
    return groups


def estimated_makespan(assignment, costs):
    """Predicted finishing time of the slowest worker for an assignment."""
    return max((sum(costs[i] for i in g) for g in assignment), default=0.0)


# --------------------------------------------------------------------------- worker side
def _timed_call(func, task_id, payload):
    # perf_counter is monotonic and shared by all processes of the machine
    start = time.perf_counter()
    try:
        value, error = func(payload), None
    except Exception as exc:                      # a failed task must not kill the run
        value, error = None, repr(exc)
    return {"task_id": task_id, "pid": os.getpid(), "start": start,
            "end": time.perf_counter(), "result": value, "error": error}


def _noop(_):
    return None


def _static_worker(func, batch, out_queue, worker_index, barrier):
    barrier.wait()                                # all workers start together: process start-up
    out_queue.put((worker_index, [_timed_call(func, tid, p) for tid, p in batch]))   # is not "idle time"


def _dynamic_call(args):
    func, task_id, payload = args
    return _timed_call(func, task_id, payload)


# --------------------------------------------------------------------------- runners
def run_static(func, payloads, n_workers, strategy="block", costs=None):
    """Static scheduling: the assignment is fixed before any task starts."""
    t_begin = time.perf_counter()
    n_tasks = len(payloads)
    groups = assign_tasks(n_tasks, n_workers, strategy, costs)

    out_queue = mp.Queue()
    barrier = mp.Barrier(n_workers + 1)
    processes = []
    for w, group in enumerate(groups):
        batch = [(i, payloads[i]) for i in group]
        proc = mp.Process(target=_static_worker, args=(func, batch, out_queue, w, barrier))
        proc.start()
        processes.append(proc)
    try:
        barrier.wait(timeout=60)                  # released when every worker is running
    except threading.BrokenBarrierError:
        for proc in processes:
            proc.terminate()
        raise RuntimeError("static workers did not start in time")
    t0 = time.perf_counter()

    records, owner, received = [], {}, 0
    while received < len(processes):
        try:
            w, recs = out_queue.get(timeout=0.5)
        except queue_module.Empty:
            if not any(p.is_alive() for p in processes):
                break                              # a worker died: its tasks are lost
            continue
        received += 1
        for r in recs:
            owner[r["task_id"]] = w
        records.extend(recs)
    for proc in processes:
        proc.join()

    return _build_result("static", strategy, n_workers, n_tasks, records, owner, t_begin, t0)


def run_dynamic(func, payloads, n_workers, chunksize=1):
    """Dynamic scheduling: a free worker takes the next task from the queue."""
    t_begin = time.perf_counter()
    n_tasks = len(payloads)
    jobs = [(func, i, payloads[i]) for i in range(n_tasks)]

    with mp.Pool(n_workers) as pool:
        pool.map(_noop, range(n_workers * 2), chunksize=1)   # warm-up: workers exist before timing
        t0 = time.perf_counter()
        records = list(pool.imap_unordered(_dynamic_call, jobs, chunksize=chunksize))

    pids = []
    for r in sorted(records, key=lambda r: r["start"]):
        if r["pid"] not in pids:
            pids.append(r["pid"])
    owner = {r["task_id"]: pids.index(r["pid"]) for r in records}

    return _build_result("dynamic", "dynamic", n_workers, n_tasks, records, owner, t_begin, t0)


def _build_result(scheduling, strategy, n_workers, n_tasks, records, owner, t_begin, t0):
    total_time = time.perf_counter() - t_begin
    ok = [r for r in records if r["error"] is None]
    if records:                                   # a worker may resume a few microseconds before the parent
        t0 = min(t0, min(r["start"] for r in records))   # notes the common start: never a negative start
    # makespan: from the moment all workers were ready to the end of the last task
    wall = max(r["end"] for r in records) - t0 if records else 0.0

    busy = {w: 0.0 for w in range(n_workers)}
    task_records = []
    for r in sorted(records, key=lambda r: r["task_id"]):
        w = owner[r["task_id"]]
        duration = r["end"] - r["start"]
        busy[w] += duration
        task_records.append({"task_id": r["task_id"], "worker": w, "start": r["start"] - t0,
                             "end": r["end"] - t0, "duration": duration, "error": r["error"]})

    task_times = [t["duration"] for t in task_records if t["error"] is None]
    overhead, overhead_fraction = communication_overhead(wall, task_times, n_workers)
    values = [None] * n_tasks
    for r in ok:
        values[r["task_id"]] = r["result"]

    return {
        "scheduling": scheduling, "strategy": strategy,
        "n_workers": n_workers, "n_tasks": n_tasks,
        "wall_time": wall, "total_time": total_time, "startup_time": max(0.0, t0 - t_begin),
        "completed_tasks": len(ok), "failed_tasks": n_tasks - len(ok),
        "task_records": task_records, "worker_busy": busy,
        "utilization": worker_utilization(busy, wall) if wall > 0 else {w: 0.0 for w in busy},
        "load_imbalance": load_imbalance(busy), "cv": coefficient_of_variation(busy),
        "communication_overhead": overhead, "overhead_fraction": overhead_fraction,
        "results": values,
    }


# --------------------------------------------------------------------------- comparison
def compare_scheduling(func, payloads, n_workers, costs=None, chunksize=1):
    """Run static (block, round_robin, lpt) and dynamic scheduling and compare.

    The FIRST run (static block) is the baseline = "before optimization".
    Every other strategy is an optimization; ``improvement`` is
    baseline wall time / strategy wall time (>1 means faster than baseline).

    Returns ``{"runs": [...], "table": [...], "best": name}``.
    """
    runs = [run_static(func, payloads, n_workers, "block"),
            run_static(func, payloads, n_workers, "round_robin")]
    if costs is not None:
        runs.append(run_static(func, payloads, n_workers, "lpt", costs=costs))
    runs.append(run_dynamic(func, payloads, n_workers, chunksize=chunksize))

    base = runs[0]["wall_time"]
    table = []
    for r in runs:
        util = list(r["utilization"].values())
        table.append({
            "scheduling": r["scheduling"], "strategy": r["strategy"],
            "wall_time": r["wall_time"],
            "load_imbalance": r["load_imbalance"],
            "avg_utilization": sum(util) / len(util) if util else 0.0,
            "overhead_fraction": r["overhead_fraction"],
            "improvement": base / r["wall_time"] if r["wall_time"] > 0 else 0.0,
        })
    best = min(table, key=lambda row: row["wall_time"])["strategy"]
    return {"runs": runs, "table": table, "best": best}
