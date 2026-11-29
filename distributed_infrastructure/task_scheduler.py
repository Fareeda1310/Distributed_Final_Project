from distributed import as_completed, wait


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


def gather_results(client, futures, skip_failed=False):
    """
    Collect results in order.

    skip_failed=False: raises the first task exception.
    skip_failed=True : returns (results, failed_futures) so the engine can
        count failed tasks and reschedule them.
    """

    if client is None:
        raise ValueError("Dask client cannot be None")

    futures = list(futures)

    if not skip_failed:
        return client.gather(futures)

    wait(futures)

    results = [f.result() for f in futures if f.status == "finished"]
    failed = [f for f in futures if f.status != "finished"]

    return results, failed


def iter_completed(futures):
    """
    Yield futures as they finish (for progress bars / completed counters).
    """

    return as_completed(list(futures))


def run_with_retry(client, function, data, retries=3):
    """
    Submit tasks with automatic retries, so tasks lost when a worker dies
    are rescheduled on the remaining workers.
    """

    _validate_task_inputs(client, function, False)

    if data is None:
        raise ValueError("Data cannot be None")

    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("Retries must be a non-negative integer")

    return client.map(function, list(data), retries=retries, pure=False)