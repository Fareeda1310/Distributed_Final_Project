"""
parallel.py
===========

**Compatibility shim - the canonical helpers live in** :mod:`graph_analytics._parallel_utils`.

This file used to hold an older, weaker copy of ``_parallel_utils`` (its own
``validate_parallel_params`` that returned ``None``, plus a list-based ``make_chunks``).
Nothing in the project imports it any more (degree centrality, PageRank, the Dask
module, the benchmark and the tests all use ``_parallel_utils``), so it now only
re-exports the canonical functions - no second validation implementation can drift.

Note the one intentional difference from the old copy: ``validate_parallel_params``
now *returns* the validated ``(num_processes, chunk_size)`` tuple (callers that ignored
the old ``None`` return value are unaffected) and also rejects ``numpy`` integer
look-alikes that are really bools / floats.

``make_chunks`` (list-of-items chunking) is kept here because it has no equivalent in
``_parallel_utils``, which partitions by index range (``make_ranges``) so that large
graphs never have to be copied into per-chunk lists.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, TypeVar

from ._parallel_utils import (  # noqa: F401  (re-exports)
    make_ranges,
    managed_pool,
    pickle_cost,
    require_finite_number,
    require_graph,
    require_positive_int,
    validate_parallel_params,
)

T = TypeVar("T")


def make_chunks(items: Sequence[T], num_processes: int, chunk_size: Optional[int] = None) -> List[List[T]]:
    """Split ``items`` into contiguous chunks (same boundaries as :func:`make_ranges`)."""
    items = list(items)
    return [items[s:e] for s, e in make_ranges(len(items), max(1, num_processes), chunk_size)]


__all__ = [
    "make_chunks", "make_ranges", "managed_pool", "pickle_cost", "require_finite_number",
    "require_graph", "require_positive_int", "validate_parallel_params",
]
