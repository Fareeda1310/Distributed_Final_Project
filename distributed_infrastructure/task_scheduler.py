# ``distributed`` is imported lazily inside the functions that need it: importing
# it loads NumPy, which must not happen as a side effect of importing this
# package (BLAS thread limits are set by monte_carlo before NumPy loads).

_MEMORY_NOTE = (
    "A worker was killed, most likely because a task exceeded the per-worker "
    "memory limit (default 1GB). Increase it with "
    "create_cluster(memory_limit='2GB') or the DISTRIBUTED_MEMORY_LIMIT "
    "environment variable, or use smaller chunks."
)


def _validate_timeout(timeout):
    if timeout is None:
        return

    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("Timeout must be a positive number or None")


def _validate_task_inputs(client, function, pure):
    """
    Validate common task submission arguments.
    """

    if client is None:
        raise ValueError("Dask client cannot be None")

    if not callable(function):
        raise TypeError("Function must be callable")

    if not isinstance(pure, bool):
        raise TypeError("Pure must be a boolean")


def submit_task(client, function, *args, pure=False, workers=None):
    """
    Submit a single task to the Dask scheduler.

    Args:
        client: Active Dask Client.
        function: Function to execute.
        *args: Arguments passed to the function. Futures passed here
            become task dependencies.
        pure: Whether identical tasks can share the same key.
            Keep False for random or side-effect tasks (e.g. Monte Carlo).
        workers: Optional worker address (or list of addresses) to pin
            the task to.

    Returns:
        A Dask Future representing the submitted task.
    """

    _validate_task_inputs(client, function, pure)

    return client.submit(function, *args, pure=pure, workers=workers)


def submit_tasks(client, function, data, pure=False, workers=None):
    """
    Submit multiple tasks. Workers pick up new tasks as soon as they are
    free (dynamic scheduling).

    Returns:
        A list of Dask Futures, in the same order as the data.
    """

    _validate_task_inputs(client, function, pure)

    if data is None:
        raise ValueError("Data cannot be None")

    return client.map(function, list(data), pure=pure, workers=workers)


def submit_static(client, function, data, pure=False):
    """
    Static scheduling: item i is pinned to worker (i % number_of_workers)
    before execution starts. No other worker may take it.

    Warning: if a worker dies, the Nanny restarts it under a NEW address, so
    tasks pinned to the dead worker stay in the "no-worker" state forever and
    are never rescheduled. Always collect the results with
    gather_results(..., timeout=...) so the program does not hang. Use
    submit_tasks or run_with_retry when failure recovery is required.
    """

    _validate_task_inputs(client, function, pure)

    if data is None:
        raise ValueError("Data cannot be None")

    addresses = list(client.scheduler_info()["workers"])

    if not addresses:
        raise RuntimeError("No active workers available")

    return [
        client.submit(
            function,
            item,
            pure=pure,
            workers=[addresses[i % len(addresses)]],
            allow_other_workers=False
        )
        for i, item in enumerate(data)
    ]


def gather_results(
    client,
    futures,
    skip_failed=False,
    timeout=None,
    keep_indices=False
):
    """
    Collect results in input order.

    Args:
        client: Active Dask Client.
        futures: Futures returned by the submit_* functions.
        skip_failed: False raises the first task exception. True returns
            (results, failed_futures) instead of raising.
        timeout: Maximum seconds to wait for ALL tasks. Raises TimeoutError
            if some are still unfinished (pending futures are left running;
            cancel them if needed). None waits forever, which can hang after
            a worker death when submit_static was used.
        keep_indices: Only with skip_failed=True. Returns
            ({index: result}, {index: failed_future}) so the caller knows
            which input produced which result; otherwise the failed items
            are simply missing from the returned list.
    """

    if client is None:
        raise ValueError("Dask client cannot be None")

    _validate_timeout(timeout)

    futures = list(futures)

    if timeout is not None or skip_failed:
        from distributed import wait

        _, not_done = wait(futures, timeout=timeout)

        if not_done:
            raise TimeoutError(
                f"{len(not_done)} of {len(futures)} task(s) did not finish "
                f"within {timeout} seconds"
            )

    if not skip_failed:
        try:
            return client.gather(futures)

        except Exception as error:
            if type(error).__name__ == "KilledWorker" and hasattr(error, "add_note"):
                error.add_note(_MEMORY_NOTE)

            raise

    if keep_indices:
        results = {
            i: f.result() for i, f in enumerate(futures) if f.status == "finished"
        }
        failed = {
            i: f for i, f in enumerate(futures) if f.status != "finished"
        }

        return results, failed

    results = [f.result() for f in futures if f.status == "finished"]
    failed = [f for f in futures if f.status != "finished"]

    return results, failed


def iter_completed(futures):
    """
    Yield futures as they finish (for progress bars / completed counters).
    """

    from distributed import as_completed

    return as_completed(list(futures))


def run_with_retry(client, function, data, retries=3):
    """
    Submit tasks with automatic retries.

    ``retries`` re-runs a task that RAISED an exception (transient failures).
    Tasks lost because a worker process died are rescheduled by the Dask
    scheduler itself (its allowed-failures setting), not by ``retries``. The
    Nanny restarts the killed worker under a new address, and the lost tasks
    run again on any available worker.

    This function only submits. Collect with gather_results(..., timeout=...)
    to avoid waiting forever.
    """

    _validate_task_inputs(client, function, False)

    if data is None:
        raise ValueError("Data cannot be None")

    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("Retries must be a non-negative integer")

    return client.map(function, list(data), retries=retries, pure=False)