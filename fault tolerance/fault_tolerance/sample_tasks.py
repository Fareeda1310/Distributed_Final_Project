"""
Small tasks used by the fault-tolerance demo and tests.

They live in a real module (not inside a test file) so that Dask worker
processes can import them.
"""

import time


def slow_square(x):
    """Takes ~0.4 s so that a worker can be killed while it is busy."""
    time.sleep(0.4)
    return x * x


def busy_work(n):
    """Pure CPU work (sum of squares), n controls the cost."""
    total = 0
    for i in range(int(n)):
        total += i * i
    return total


def raises_value_error(x):
    """Permanent error: a bug in the task data, retrying cannot help."""
    raise ValueError(f"bad task data: {x}")
