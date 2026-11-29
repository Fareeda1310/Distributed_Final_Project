"""
data_loading.py
===============

Graph loading and validation for the Graph Analytics Engine (Member 3).

Reads the shared dataset's ``network_nodes.csv`` and ``network_edges.csv``
(read-only; the files are never modified) and builds an in-memory,
**undirected** adjacency-list graph.

Graph representation
--------------------
* ``network_nodes.csv`` defines the node set. Every node listed there exists
  in the graph, **even if it has no edges** (isolated nodes).
* ``network_edges.csv`` stores each undirected edge ONCE. Every accepted edge
  ``(u, v)`` is inserted in BOTH directions: ``v`` into ``adjacency[u]`` and
  ``u`` into ``adjacency[v]``.
* ``relationship_strength`` is kept separately in ``GraphData.edge_weights``
  (keyed by ``frozenset({u, v})``). It is NOT stored in the adjacency lists
  and is NOT used by the unweighted baseline algorithms.

Data-quality policy (identical for CSV loading and in-memory building)
-----------------------------------------------------------------------
============================  ===============================================
Situation                     Behaviour
============================  ===============================================
Missing required column       always raises ``GraphDataError`` (cannot proceed)
Missing file                  raises ``FileNotFoundError`` with a clear message
Unknown node id in an edge    edge rejected + recorded in the report
Self-loop (u == u)            edge rejected + recorded in the report
Duplicate edge (u,v)/(v,u)    first occurrence kept, later ones rejected+recorded
Invalid relationship_strength edge is KEPT (baseline algorithms ignore weights),
 (empty, non-numeric, nan/inf) weight stored as ``nan``, warning recorded
Node row without node_id      row rejected + recorded
Duplicate node_id             first kept, later ones rejected + recorded
============================  ===============================================

With ``strict=True`` every one of the "rejected/recorded" situations raises
``GraphDataError`` immediately instead (the message names the file/line).
Nothing is ever dropped silently: the :class:`GraphLoadReport` returned with
the graph lists every rejected row and why.
"""

from __future__ import annotations

import csv
import math
import os
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Tuple

NodeId = Any  # numeric-looking ids are normalised to int, others stay str

REQUIRED_NODE_COLUMNS = ("node_id", "investor_id", "investor_type")
REQUIRED_EDGE_COLUMNS = ("source", "target", "relationship_strength")


class GraphDataError(ValueError):
    """Raised for unusable dataset files (or for any issue in strict mode)."""


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #

@dataclass
class GraphLoadReport:
    """Everything that happened while loading/validating a graph."""

    nodes_file: str = "<memory>"
    edges_file: str = "<memory>"

    nodes_total_rows: int = 0
    nodes_loaded: int = 0
    nodes_rejected: List[Dict[str, Any]] = field(default_factory=list)

    edges_total_rows: int = 0
    edges_loaded: int = 0
    edges_rejected_missing_columns: List[Dict[str, Any]] = field(default_factory=list)
    edges_rejected_unknown_node: List[Dict[str, Any]] = field(default_factory=list)
    edges_rejected_self_loop: List[Dict[str, Any]] = field(default_factory=list)
    edges_rejected_duplicate: List[Dict[str, Any]] = field(default_factory=list)
    edges_weight_parse_warnings: List[Dict[str, Any]] = field(default_factory=list)

    isolated_node_count: int = 0

    @property
    def has_issues(self) -> bool:
        return bool(
            self.nodes_rejected
            or self.edges_rejected_missing_columns
            or self.edges_rejected_unknown_node
            or self.edges_rejected_self_loop
            or self.edges_rejected_duplicate
            or self.edges_weight_parse_warnings
        )

    def summary(self) -> str:
        return "\n".join([
            f"Nodes file : {self.nodes_file}",
            f"Edges file : {self.edges_file}",
            f"Nodes      : {self.nodes_loaded} loaded / {self.nodes_total_rows} rows "
            f"({len(self.nodes_rejected)} rejected)",
            f"Edges      : {self.edges_loaded} loaded / {self.edges_total_rows} rows",
            f"  - rejected (missing source/target) : {len(self.edges_rejected_missing_columns)}",
            f"  - rejected (unknown node id)       : {len(self.edges_rejected_unknown_node)}",
            f"  - rejected (self-loop)             : {len(self.edges_rejected_self_loop)}",
            f"  - rejected (duplicate edge)        : {len(self.edges_rejected_duplicate)}",
            f"  - invalid relationship_strength    : {len(self.edges_weight_parse_warnings)} (edge kept)",
            f"Isolated nodes (degree 0) : {self.isolated_node_count}",
        ])


@dataclass
class CSRGraph:
    """
    Compact index-based (CSR) view of a :class:`GraphData`.

    Node ``i`` is ``node_ids[i]``. Its neighbours (as indices) are
    ``neighbors[offsets[i]:offsets[i+1]]``. Typed ``array`` buffers pickle as
    raw bytes, which makes them much cheaper to send to worker processes than
    dicts of Python objects. Used internally by the PageRank implementations.
    """

    node_ids: List[NodeId]
    offsets: "array[int]"    # typecode 'q', length N + 1
    neighbors: "array[int]"  # typecode 'i', length 2 * num_edges

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)


@dataclass
class GraphData:
    """
    Undirected graph as adjacency lists.

    ``adjacency[v]`` lists every neighbour of ``v``; every undirected edge
    appears in both endpoints' lists. Memory is O(N + E) (about 2E list
    entries) instead of the O(N^2) of a dense matrix, and "neighbours of v" is
    an O(1) lookup plus O(degree) iteration, which is exactly what Degree
    Centrality and PageRank need.

    Treat a ``GraphData`` as immutable once built.
    """

    node_ids: List[NodeId]  # original ids, in nodes-file order
    node_attributes: Dict[NodeId, Dict[str, Any]]
    adjacency: Dict[NodeId, List[NodeId]]
    edge_weights: Dict[FrozenSet[NodeId], float]  # relationship_strength (nan if invalid)
    is_directed: bool = False

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        """Number of unique undirected edges (NOT adjacency-list entries)."""
        return len(self.edge_weights)

    def has_node(self, node: NodeId) -> bool:
        return node in self.adjacency

    def degree(self, node: NodeId) -> int:
        """Number of distinct neighbours. Raises KeyError for an unknown node."""
        try:
            return len(self.adjacency[node])
        except KeyError:
            raise KeyError(f"Unknown node id: {node!r}") from None

    def neighbors(self, node: NodeId) -> List[NodeId]:
        """Neighbours of ``node``. Raises KeyError for an unknown node."""
        try:
            return self.adjacency[node]
        except KeyError:
            raise KeyError(f"Unknown node id: {node!r}") from None

    def to_csr(self) -> CSRGraph:
        """Build the compact index-based view (O(N + E)); see :class:`CSRGraph`."""
        index = {node: i for i, node in enumerate(self.node_ids)}
        offsets = array("q", [0])
        neighbors = array("i")
        total = 0
        for node in self.node_ids:
            nbrs = self.adjacency[node]
            neighbors.extend(index[u] for u in nbrs)
            total += len(nbrs)
            offsets.append(total)
        return CSRGraph(node_ids=list(self.node_ids), offsets=offsets, neighbors=neighbors)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def _coerce_id(raw: Any) -> NodeId:
    """Normalise ids: ``'7'``, ``' 7 '`` and ``7`` are the same node (int 7)."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    try:
        return int(s)
    except ValueError:
        return s


def _parse_weight(raw: Any) -> Tuple[float, bool]:
    """Return ``(value, is_valid)``. Invalid -> ``(nan, False)``."""
    try:
        value = float(raw.strip() if isinstance(raw, str) else raw)
    except (TypeError, ValueError):
        return float("nan"), False
    if not math.isfinite(value):
        return float("nan"), False
    return value, True


class _EdgeBuilder:
    """
    The single place that implements the edge policy (unknown node, self-loop,
    duplicate, invalid weight, insertion in both directions). Used by both
    :func:`load_graph` and :func:`build_graph_from_edges`, so the two can
    never disagree.
    """

    def __init__(self, node_ids: List[NodeId], report: GraphLoadReport, strict: bool, where: str):
        self.report = report
        self.strict = strict
        self.where = where
        self.valid = set(node_ids)
        self.adjacency: Dict[NodeId, List[NodeId]] = {nid: [] for nid in node_ids}
        self.edge_weights: Dict[FrozenSet[NodeId], float] = {}

    def _reject(self, bucket: List[Dict[str, Any]], row_index: int, reason: str, row: Any, line: Optional[int]) -> None:
        if self.strict:
            loc = f"line {line}" if line is not None else f"edge #{row_index}"
            raise GraphDataError(f"{self.where}, {loc}: {reason} (strict mode). Row: {row}")
        bucket.append({"row_index": row_index, "line": line, "reason": reason, "row": row})

    def add(self, source: NodeId, target: NodeId, raw_weight: Any, row_index: int,
            row: Any = None, line: Optional[int] = None) -> None:
        rep = self.report
        if row is None:
            row = (source, target, raw_weight)

        if source not in self.valid or target not in self.valid:
            self._reject(rep.edges_rejected_unknown_node, row_index,
                         "source or target is not a node of the node list", row, line)
            return
        if source == target:
            self._reject(rep.edges_rejected_self_loop, row_index,
                         "self-loop edge", row, line)
            return
        key = frozenset((source, target))
        if key in self.edge_weights:
            self._reject(rep.edges_rejected_duplicate, row_index,
                         "duplicate undirected edge (same pair seen before, in either direction)", row, line)
            return

        weight, ok = _parse_weight(raw_weight)
        if not ok:
            self._reject(rep.edges_weight_parse_warnings, row_index,
                         "relationship_strength missing/non-numeric/non-finite; edge kept, weight stored as nan",
                         row, line)
            # (non-strict path continues: the edge itself is still valid)

        self.edge_weights[key] = weight
        self.adjacency[source].append(target)   # undirected: both directions
        self.adjacency[target].append(source)
        rep.edges_loaded += 1


def _finish(node_ids: List[NodeId], node_attributes: Dict[NodeId, Dict[str, Any]],
            builder: _EdgeBuilder, report: GraphLoadReport) -> GraphData:
    report.isolated_node_count = sum(1 for nid in node_ids if not builder.adjacency[nid])
    return GraphData(
        node_ids=node_ids,
        node_attributes=node_attributes,
        adjacency=builder.adjacency,
        edge_weights=builder.edge_weights,
        is_directed=False,
    )


# --------------------------------------------------------------------------- #
# CSV loading
# --------------------------------------------------------------------------- #

def _open_csv(path: str, required: Iterable[str], label: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{label} not found: {path!r}. Place the shared dataset in "
            f"data/financial_analytics_dataset/ (or pass the correct path)."
        )
    f = open(path, "r", newline="", encoding="utf-8-sig")  # read-only; tolerates a BOM
    reader = csv.DictReader(f)
    if reader.fieldnames is not None:
        reader.fieldnames = [c.strip() for c in reader.fieldnames]
    missing = [c for c in required if c not in (reader.fieldnames or [])]
    if missing:
        found = reader.fieldnames
        f.close()
        raise GraphDataError(
            f"{label} ({path}) is missing required column(s) {missing}; found columns: {found}. "
            f"The file may be empty or have no header row."
        )
    return f, reader


def _load_nodes(nodes_path: str, report: GraphLoadReport, strict: bool):
    node_ids: List[NodeId] = []
    node_attributes: Dict[NodeId, Dict[str, Any]] = {}

    f, reader = _open_csv(nodes_path, REQUIRED_NODE_COLUMNS, "network_nodes.csv")
    with f:
        for row_index, row in enumerate(reader):
            report.nodes_total_rows += 1
            raw_id = row.get("node_id")
            reason = None
            if raw_id is None or raw_id.strip() == "":
                reason = "missing node_id"
            else:
                node_id = _coerce_id(raw_id)
                if node_id in node_attributes:
                    reason = "duplicate node_id"
            if reason:
                if strict:
                    raise GraphDataError(f"network_nodes.csv, line {reader.line_num}: {reason} (strict mode). Row: {row}")
                report.nodes_rejected.append(
                    {"row_index": row_index, "line": reader.line_num, "reason": reason, "row": row}
                )
                continue

            node_attributes[node_id] = {
                "investor_id": row.get("investor_id"),
                "investor_type": row.get("investor_type"),
            }
            node_ids.append(node_id)
            report.nodes_loaded += 1
    return node_ids, node_attributes


def load_graph(nodes_path: str, edges_path: str, strict: bool = False) -> Tuple[GraphData, GraphLoadReport]:
    """
    Load ``network_nodes.csv`` / ``network_edges.csv`` into a :class:`GraphData`.

    Files are opened read-only and never modified. Returns
    ``(graph, report)``; see the module docstring for the data-quality policy.
    With ``strict=True`` any rejected row / invalid weight raises
    :class:`GraphDataError` instead of being recorded.
    """
    report = GraphLoadReport(nodes_file=str(nodes_path), edges_file=str(edges_path))
    node_ids, node_attributes = _load_nodes(nodes_path, report, strict)
    builder = _EdgeBuilder(node_ids, report, strict, where="network_edges.csv")

    f, reader = _open_csv(edges_path, REQUIRED_EDGE_COLUMNS, "network_edges.csv")
    with f:
        for row_index, row in enumerate(reader):
            report.edges_total_rows += 1
            raw_s, raw_t = row.get("source"), row.get("target")
            if raw_s is None or raw_t is None or raw_s.strip() == "" or raw_t.strip() == "":
                builder._reject(report.edges_rejected_missing_columns, row_index,
                                "missing source/target value", row, reader.line_num)
                continue
            builder.add(_coerce_id(raw_s), _coerce_id(raw_t), row.get("relationship_strength"),
                        row_index, row=row, line=reader.line_num)

    return _finish(node_ids, node_attributes, builder, report), report


def build_graph_from_edges(
    node_ids: List[NodeId],
    edges: Iterable[Tuple[NodeId, NodeId, Optional[float]]],
    strict: bool = False,
    report: Optional[GraphLoadReport] = None,
) -> GraphData:
    """
    Build a :class:`GraphData` from in-memory ``(source, target, weight)``
    tuples (used by the synthetic tests; no CSV needed). Applies exactly the
    same policy as :func:`load_graph`. Pass a :class:`GraphLoadReport` to
    inspect what was rejected.
    """
    if report is None:
        report = GraphLoadReport()
    node_ids = list(node_ids)
    clean_ids: List[NodeId] = []
    seen = set()
    for i, nid in enumerate(node_ids):
        nid = _coerce_id(nid)
        if nid in seen:
            if strict:
                raise GraphDataError(f"node list entry #{i}: duplicate node id {nid!r} (strict mode)")
            report.nodes_rejected.append({"row_index": i, "line": None, "reason": "duplicate node_id", "row": nid})
            continue
        seen.add(nid)
        clean_ids.append(nid)
    report.nodes_total_rows += len(node_ids)
    report.nodes_loaded += len(clean_ids)

    builder = _EdgeBuilder(clean_ids, report, strict, where="edge list")
    for i, edge in enumerate(edges):
        report.edges_total_rows += 1
        source, target, weight = edge
        builder.add(_coerce_id(source), _coerce_id(target), weight, i)

    return _finish(clean_ids, {nid: {} for nid in clean_ids}, builder, report)
