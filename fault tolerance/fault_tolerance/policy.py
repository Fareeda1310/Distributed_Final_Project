"""
Retry policy and error classification (Phase 3 / P1).

``RetryPolicy`` decides HOW MANY times and HOW LONG to wait between attempts.
``classify_error`` decides WHETHER an error is worth retrying at all.

Defaults keep the old behaviour exactly: ``base_delay=0`` means an immediate
retry, so nothing changes until the caller asks for a back-off.
"""

import random
from dataclasses import dataclass

# Error classes
TRANSIENT = "transient"      # infrastructure problem, a retry can help
INJECTED = "injected"        # failure created on purpose by the test harness
PERMANENT = "permanent"      # bug in the task / its data, a retry cannot help
UNKNOWN = "unknown"          # not recognised: retried (the safe choice)

ERROR_CLASSES = (TRANSIENT, INJECTED, PERMANENT, UNKNOWN)

_TRANSIENT_NAMES = {
    "KilledWorker", "CommClosedError", "CancelledError", "TimeoutError",
    "OSError", "ConnectionError", "ConnectionResetError", "ConnectionRefusedError",
    "BrokenPipeError", "EOFError", "IOError", "WorkerStoppedException",
}
_PERMANENT_NAMES = {
    "ValueError", "TypeError", "ZeroDivisionError", "KeyError", "IndexError",
    "AttributeError", "AssertionError", "NotImplementedError", "ArithmeticError",
    "LookupError", "UnicodeError", "ImportError", "ModuleNotFoundError",
}
_INJECTED_NAMES = {"InjectedFailure"}


def classify_error(exc):
    """Return one of ``ERROR_CLASSES`` for an exception (instance or type).

    The whole class hierarchy is checked by NAME, so a subclass of ValueError is
    permanent and exceptions that were re-created on the driver (Dask) still
    classify correctly without importing the worker-side class.
    """
    cls = exc if isinstance(exc, type) else type(exc)
    names = [c.__name__ for c in cls.__mro__]

    if any(n in _INJECTED_NAMES for n in names):
        return INJECTED
    # Transient wins over permanent: e.g. TimeoutError is an OSError subclass,
    # ConnectionError too; none of them is a data bug.
    if any(n in _TRANSIENT_NAMES for n in names):
        return TRANSIENT
    if any(n in _PERMANENT_NAMES for n in names):
        return PERMANENT
    return UNKNOWN


def is_retryable(error_class):
    """Permanent errors are never retried; everything else is."""
    return error_class != PERMANENT


@dataclass(frozen=True)
class RetryPolicy:
    """``delay(attempt) = min(max_delay, base_delay * factor**(attempt-1)) + jitter``

    attempt   1-based number of the retry (1 = first retry).
    jitter    maximum random extra seconds; 0 keeps results deterministic.
    """
    max_retries: int = 3
    base_delay: float = 0.0
    factor: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.0

    def __post_init__(self):
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if self.base_delay < 0 or self.max_delay < 0 or self.jitter < 0:
            raise ValueError("delays and jitter must be >= 0")
        if self.factor < 1:
            raise ValueError("factor must be >= 1")

    def delay(self, attempt, rng=None):
        attempt = max(1, int(attempt))
        d = min(self.max_delay, self.base_delay * self.factor ** (attempt - 1))
        if self.jitter:
            d += (rng or random).uniform(0, self.jitter)
        return d

    def should_retry(self, retries_done, error_class):
        """True if another attempt is allowed after ``retries_done`` retries."""
        return retries_done < self.max_retries and is_retryable(error_class)
