"""
BLAS thread control.

Environment variables such as OMP_NUM_THREADS only work if they are set BEFORE numpy
is imported, which nobody can guarantee (for example pytest's conftest imports numpy
through distributed_infrastructure before this package). ``threadpoolctl`` changes the
limit of the already-loaded BLAS library, so it works at any time.

Why it matters: with the default settings every "sequential" process can silently use
all cores through BLAS, and every pool/Dask worker would start N threads of its own
(N workers x N threads). Speed-up and efficiency would then be meaningless.
"""

import os
from contextlib import contextmanager

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:                                     # pragma: no cover
    threadpool_info = None
    threadpool_limits = None

AVAILABLE = threadpool_limits is not None


def blas_thread_info():
    """Real thread counts of the loaded native libraries: [(api, library, num_threads), ...]."""

    if threadpool_info is None:
        return []

    return [(i.get("user_api"), i.get("internal_api"), i.get("num_threads")) for i in threadpool_info()]


def max_blas_threads():
    """Largest thread count among the loaded BLAS/OpenMP libraries (0 if none found)."""

    return max((n for _, _, n in blas_thread_info() if n), default=0)


def limit_blas_threads(n=1):
    """
    Limit BLAS/OpenMP threads of THIS process until the process ends.
    Used once per worker process (multiprocessing initializer, Dask warm-up).
    Returns the thread count actually in effect afterwards.
    """

    if threadpool_limits is not None:
        threadpool_limits(limits=n)

    return max_blas_threads()


@contextmanager
def single_threaded(n=1):
    """Temporary limit for the calling process (sequential mode); restored on exit."""

    if threadpool_limits is None:
        yield
    else:
        with threadpool_limits(limits=n):
            yield
