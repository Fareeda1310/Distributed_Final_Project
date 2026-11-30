"""
data_loader.py
==============

**Deprecated alias - the canonical loader is** :mod:`graph_analytics.data_loading`.

This module used to be an older, independent copy of ``data_loading.py`` (its own
``GraphData`` / ``GraphLoadReport`` classes and its own CSV code). Nothing in the project
imported it - the package ``__init__``, every algorithm module, the benchmark, the tests and
the notebook all use ``data_loading`` - so keeping two implementations only risked the two
drifting apart (they already had: the copy had no strict mode, no CSR view and weaker
validation).

It is kept, rather than deleted, so that any outside code doing
``from graph_analytics.data_loader import load_graph`` keeps working. It now contains **no
logic of its own**: every name below *is* the object from ``data_loading``.

Behavioural differences from the old copy (all are the canonical, stricter behaviour):

* a missing required column raises ``GraphDataError`` (a ``ValueError`` subclass, so existing
  ``except ValueError`` code still works);
* ``build_graph_from_edges`` rejects + reports an edge with an unknown node id instead of
  raising ``ValueError`` (pass ``strict=True`` to raise ``GraphDataError``, which is a
  ``ValueError``);
* ``GraphData.degree(node)`` / ``.neighbors(node)`` raise ``KeyError`` for unknown nodes instead
  of returning ``0`` / ``[]``.

New code should import from ``graph_analytics`` (or ``graph_analytics.data_loading``).
"""

import warnings as _warnings

from .data_loading import (  # noqa: F401  (re-exports)
    REQUIRED_EDGE_COLUMNS,
    REQUIRED_NODE_COLUMNS,
    CSRGraph,
    GraphData,
    GraphDataError,
    GraphLoadReport,
    NodeId,
    build_graph_from_edges,
    load_graph,
)

_warnings.warn(
    "graph_analytics.data_loader is a deprecated alias; import from graph_analytics.data_loading "
    "(or graph_analytics) instead.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "CSRGraph", "GraphData", "GraphDataError", "GraphLoadReport", "NodeId",
    "REQUIRED_EDGE_COLUMNS", "REQUIRED_NODE_COLUMNS", "build_graph_from_edges", "load_graph",
]