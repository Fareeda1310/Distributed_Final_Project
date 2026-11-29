import math
from numbers import Integral, Real

from dask.distributed import Client, LocalCluster
from dask.utils import parse_bytes

from .config import (
    DEFAULT_WORKERS,
    THREADS_PER_WORKER,
    PROCESSES,
    MEMORY_LIMIT
)


def create_cluster(
    n_workers=DEFAULT_WORKERS,
    threads_per_worker=THREADS_PER_WORKER,
    memory_limit=MEMORY_LIMIT
):
    """
    Create a local Dask cluster and connect a client to it.

    Args:
        n_workers: Number of workers.
        threads_per_worker: Number of threads per worker.
        memory_limit: Memory limit for each worker.

    Returns:
        A tuple containing the LocalCluster and Dask Client.
    """

    if isinstance(n_workers, bool) or not isinstance(n_workers, Integral):
        raise TypeError("Number of workers must be an integer")

    if n_workers <= 0:
        raise ValueError("Number of workers must be greater than zero")

    if isinstance(threads_per_worker, bool) or not isinstance(threads_per_worker, Integral):
        raise TypeError("Threads per worker must be an integer")

    if threads_per_worker <= 0:
        raise ValueError("Threads per worker must be greater than zero")

    if not isinstance(PROCESSES, bool):
        raise TypeError("PROCESSES configuration must be a boolean")

    if isinstance(memory_limit, bool):
        raise TypeError("Memory limit must be a positive number, string, or None")

    if isinstance(memory_limit, Real):
        if not math.isfinite(memory_limit):
            raise ValueError("Memory limit must be finite")

        if memory_limit <= 0:
            raise ValueError("Memory limit must be greater than zero")

    elif isinstance(memory_limit, str):
        if not memory_limit.strip():
            raise ValueError("Memory limit cannot be an empty string")

        if memory_limit.strip().lower() != "auto":
            try:
                parsed_limit = parse_bytes(memory_limit.strip())
            except Exception:
                raise ValueError(
                    f"Invalid memory limit format: {memory_limit!r}. "
                    "Use values such as '512MB' or '2GB'."
                ) from None

            if parsed_limit <= 0:
                raise ValueError("Memory limit must be greater than zero")

    elif memory_limit is not None:
        raise TypeError("Invalid memory limit type")

    cluster = LocalCluster(
        n_workers=int(n_workers),
        threads_per_worker=int(threads_per_worker),
        processes=PROCESSES,
        memory_limit=memory_limit
    )

    try:
        client = Client(cluster)

    except Exception:
        cluster.close()
        raise

    return cluster, client


def close_cluster(cluster, client):
    """
    Close the Dask client and cluster safely.
    """

    try:
        client.close()

    finally:
        cluster.close()