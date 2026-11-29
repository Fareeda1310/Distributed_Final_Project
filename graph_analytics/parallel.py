"""
_parallel_utils.py
==================

Small shared helpers used by both the Degree Centrality and PageRank
multiprocessing implementations. Internal module (leading underscore):
not part of the public API, kept here only to avoid duplicating the exact
same chunking logic in two files.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, TypeVar

T = TypeVar("T")


def validate_parallel_params(num_processes: int, chunk_size: Optional[int]) -> None:
    """
    Validate the two parameters every multiprocessing entry point accepts.

    Raises
    ------
    TypeError
        If ``num_processes`` or ``chunk_size`` is not an int (bool is
        rejected too, since ``bool`` is technically a subclass of ``int``
        in Python but is never a meaningful process/chunk count).
    ValueError
        If ``num_processes`` is not a positive integer, or ``chunk_size``
        is given but is not a positive integer.

    Invalid values are never silently replaced with a default — the caller
    gets an explicit, immediate error instead of a quietly-wrong run.
    """
    if isinstance(num_processes, bool) or not isinstance(num_processes, int):
        raise TypeError(
            f"num_processes must be an int, got {type(num_processes).__name__} ({num_processes!r})"
        )
    if num_processes <= 0:
        raise ValueError(f"num_processes must be a positive integer, got {num_processes}")

    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
            raise TypeError(
                f"chunk_size must be an int or None, got {type(chunk_size).__name__} ({chunk_size!r})"
            )
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")


def make_chunks(items: Sequence[T], num_processes: int, chunk_size: Optional[int] = None) -> List[List[T]]:
    """
    Split ``items`` into chunks for distribution across worker processes.

    If ``chunk_size`` is given, that fixed chunk size is used (last chunk
    may be smaller). Otherwise the items are split into ``num_processes``
    roughly-equal contiguous chunks, which keeps the number of task
    objects handed to the pool small (one per worker) rather than creating
    many tiny tasks.
    """
    items = list(items)
    n = len(items)
    if n == 0:
        return []

    if chunk_size is not None and chunk_size > 0:
        return [items[i : i + chunk_size] for i in range(0, n, chunk_size)]

    num_processes = max(1, num_processes)
    base_size = max(1, (n + num_processes - 1) // num_processes)
    return [items[i : i + base_size] for i in range(0, n, base_size)]