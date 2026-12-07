# Fault Tolerance Engine (Member 7)

Runs independent tasks on a Dask cluster, detects worker failures, recovers
unfinished tasks and reports everything for the GUI.

```python
from fault_tolerance import FaultTolerantRunner
report = FaultTolerantRunner(client, max_retries=3).run(func, tasks, kill_worker_after=1.0)
```

| Option | Meaning |
|---|---|
| `scheduling` | `"dynamic"` (default) or `"static"` (task i pinned to one worker) |
| `kill_worker_after` | kill one worker process N seconds after start (simulated failure) |
| `fail_tasks={id: n}` | task `id` raises an error on its first `n` attempts (simulated task failure) |
| `max_retries` | extra attempts for a failed task |
| `retry_policy` | `RetryPolicy(max_retries, base_delay, factor, max_delay, jitter)`: exponential back-off (default: immediate retry). Permanent errors (ValueError, TypeError...) are never retried |
| `timeout` | stop waiting after N seconds; unfinished tasks are reported as *lost* |
| `progress_cb`, `stop_event` | live progress for the GUI, and the Stop button |

Run the demo for the presentation: `python -m fault_tolerance.demo` (add `--static` for the failing case).
Tests: `python -m pytest fault_tolerance -v`.

## What happens when a worker fails

The scenario below was observed with `python -m fault_tolerance.demo` and is checked by the tests.

1. **The worker process dies** (killed with SIGKILL). Its CPU work stops immediately.
2. **Detection (about 0.02-0.2 s).** The Dask scheduler drops the dead worker. The engine compares the worker list
   every 0.2 s and logs `worker_lost`.
3. **Recovery.**
   * *Dynamic scheduling:* tasks assigned to the dead worker are not pinned, so Dask runs them again on the other
     worker. The engine records which tasks were assigned to the dead worker (`worker_killed.tasks_assigned`) and
     checks at the end that all of them finished (`recovery_summary.recovered`).
   * A task that **raises an error** is submitted again by the engine (`task_failed` -> `task_rescheduled`), up to
     `max_retries` times. After that it is reported in `failed_task_ids` (`task_gave_up`).
4. **Replacement.** Dask's nanny process starts a new worker (`worker_joined`), so the cluster returns to full size.
5. **Completion.** Status is `completed` when every task has a result.

## Which tasks can be recovered?

| Situation | Recovered? | Why |
|---|---|---|
| Task finished and its result was already collected by the driver | Yes (nothing lost) | The result is stored in the driver, not only on the worker. The engine collects results as soon as tasks finish. |
| Task running or waiting on the dead worker, **dynamic** scheduling | **Yes** | Any worker may run it, so it is rescheduled. |
| Task raised an exception | Yes, up to `max_retries` | Resubmitted. A task that always fails ends in `failed_task_ids`. |
| Task running or waiting on the dead worker, **static** scheduling | **No** | The task is pinned to that worker's address. Dask keeps it `pending` forever (measured: 6 finished, 5 pending, 1 lost of 12). After `timeout` the engine reports it in `lost_task_ids` (status `partial`). |
| The driver (this Python program) or the Dask scheduler dies | No | They hold the task list and results. The whole run must be restarted. |
| All workers die and none comes back | No | Nothing can run the tasks; the run ends by timeout. |

**Conclusion:** dynamic scheduling is fault tolerant, static scheduling is not. This is the price of assigning tasks
before execution.

## Report fields

`status` (`completed` / `partial` / `failed` / `cancelled`), `completed_tasks`, `failed_tasks`, `lost_tasks`,
`failed_attempts`, `retried_tasks`, `worker_failures`, `recovered_task_ids`, `failed_task_ids`, `lost_task_ids`,
`event_counts` (events per category: injection / detection / failure / retry / recovery / control), `events` (list of `{event, time, category, schema, ...}` for the GUI), `task_records` (worker and time of every task), `results`.

## Using it from another engine (e.g. K-Means)

K-Means needs one fault-tolerant call per iteration: `FaultTolerantRunner(client).run(assign_chunk, chunks)` returns
the partial sums in chunk order. The Monte Carlo engine has its own built-in fault injection (`kill_worker_after`),
which also works through the Experiment Manager.
