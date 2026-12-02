# distributed_infrastructure (Member 5)

Shared Dask infrastructure used by every engine.

## Typical use
```python
from distributed_infrastructure import (
    create_cluster, close_cluster, chunk_ranges, submit_tasks, gather_results,
)

if __name__ == "__main__":            # required on Windows / macOS (spawn)
    cluster, client = create_cluster(n_workers=4, memory_limit="2GB")
    try:
        futures = submit_tasks(client, work, chunk_ranges(1_000_000, 50_000))
        partials = gather_results(client, futures, timeout=600)
    finally:
        close_cluster(cluster, client)
```

## Things to know
* **Memory limit** is per worker (default `1GB`). A task above it kills the worker
  (`KilledWorker`). Change it with `create_cluster(memory_limit=...)` or the
  `DISTRIBUTED_MEMORY_LIMIT` environment variable. `processes=False` runs workers as threads.
* **No NumPy at import time.** `import distributed_infrastructure` does not load NumPy/pandas,
  so `monte_carlo` can still set BLAS thread limits first. Do not add top-level `numpy`,
  `pandas` or `distributed` imports to this package (import them inside functions).
* **`pure=False` is the default** for `submit_task(s)` (needed for random tasks).
* **Scheduling**
  * `submit_tasks`: dynamic - free workers take the next task.
  * `submit_static`: tasks pinned round-robin. If a worker dies, its pinned tasks never
    finish (the restarted worker has a new address). Always use `gather_results(timeout=...)`.
  * `run_with_retry`: `retries` re-runs tasks that raised; tasks lost with a dead worker are
    rescheduled by the Dask scheduler itself.
* **`gather_results`**: `timeout=` raises `TimeoutError`; `skip_failed=True` returns
  `(results, failed)`; add `keep_indices=True` to get `{index: result}` / `{index: future}`.
* `speedup` / `efficiency` require positive, finite times.

## Tests
`pytest test_cluster.py test_cluster_extra.py` (or run each file with `python`).
