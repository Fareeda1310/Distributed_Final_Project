"""Thread limiting for the SEQUENTIAL baseline.

A "sequential" run must use one core, otherwise the baseline is faster than it should be and every speedup computed
from it is understated. NumPy / SciPy / scikit-learn can run BLAS / OpenMP threads inside a single call; this module
caps them at one for the duration of the sequential fit only. The parallel engines are not touched.

``threadpoolctl`` is optional at run time: without it the limit is not applied (``single_thread_applied()`` says so).
"""
from contextlib import nullcontext

try:
    from threadpoolctl import threadpool_limits, threadpool_info
except ImportError:                                    # pragma: no cover - threadpoolctl is in requirements.txt
    threadpool_limits = threadpool_info = None


def single_thread():
    """Context manager: every BLAS / OpenMP thread pool is limited to 1 thread inside the ``with`` block."""
    return threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()


def single_thread_applied():
    return threadpool_limits is not None


def pool_info():
    """``threadpoolctl.threadpool_info()`` (list of dicts: library, num_threads, ...) or [] when unavailable."""
    return threadpool_info() if threadpool_info is not None else []
