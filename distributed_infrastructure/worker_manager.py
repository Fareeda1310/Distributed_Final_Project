def get_workers_info(client):
    """
    Get information about all active Dask workers.

    Args:
        client: Active Dask Client.

    Returns:
        A list of dictionaries containing worker information.
        Memory values are reported in bytes.
    """

    if client is None:
        raise ValueError("Dask client cannot be None")

    scheduler_info = client.scheduler_info()

    if not isinstance(scheduler_info, dict):
        raise TypeError("Invalid scheduler information")

    workers = scheduler_info.get("workers", {})

    if not isinstance(workers, dict):
        raise TypeError("Invalid workers information")

    workers_info = []

    for worker_address, worker_data in workers.items():

        if not isinstance(worker_data, dict):
            continue

        metrics = worker_data.get("metrics") or {}

        if not isinstance(metrics, dict):
            metrics = {}

        info = {
            "address": worker_address,
            "name": worker_data.get("name"),
            "nthreads": worker_data.get("nthreads"),
            "memory_limit": worker_data.get("memory_limit"),
            "status": worker_data.get("status"),
            "task_counts": metrics.get("task_counts", {}),
            "memory_used": metrics.get("memory"),
            "cpu": metrics.get("cpu")
        }

        workers_info.append(info)

    return workers_info


def get_cluster_status(client):
    """
    Snapshot for the GUI monitoring screen.

    Returns number of workers, per-worker info and the dashboard link.
    """

    workers_info = get_workers_info(client)

    return {
        "n_workers": len(workers_info),
        "workers": workers_info,
        "dashboard": client.dashboard_link
    }