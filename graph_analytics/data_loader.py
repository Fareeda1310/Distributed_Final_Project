"""
data_loading.py
================

Graph Data Loading and Validation for the Graph Analytics Engine.

Reads the shared dataset's ``network_nodes.csv`` and ``network_edges.csv``
WITHOUT modifying the original files, validates them, and builds an
efficient in-memory graph representation (adjacency lists).

Resolved convention (per dataset documentation and project decision)
----------------------------------------------------------------------
``README.txt`` / ``DATA_DICTIONARY.txt`` in the shared dataset package state
explicitly that ``network_edges.csv`` contains **undirected** edges
("100,000 unique undirected edges", "source, target: endpoints of an
undirected edge"). This is treated as the authoritative convention for this
project (confirmed with the project owner), overriding the generic
"default to directed" fallback that only applies when no convention exists.

Consequences of this decision, applied consistently everywhere in this
package:

- Every edge ``(source, target)`` is stored as a *mutual* connection: an
  edge appears in both ``adjacency[source]`` and ``adjacency[target]``.
- There is only one kind of degree (no separate in-degree / out-degree).
- ``relationship_strength`` is preserved as edge metadata but is NOT used by
  the required baseline (unweighted) Degree Centrality / PageRank
  algorithms. It is kept available for optional weighted analysis later.

Data-quality handling
----------------------
Rows that cannot be safely used are never silently dropped: they are kept
out of the computational graph (because including them would make the
algorithms produce wrong numbers) but every rejection is recorded in a
:class:`GraphLoadReport` that the caller can inspect, log, or display.

Rejected categories:

- Missing/unparseable required columns.
- Edges referencing a ``source``/``target`` node id that does not exist in
  ``network_nodes.csv``.
- Self-loop edges (``source == target``): a self-loop breaks the simple
  degree/PageRank formulas used here, so it is reported and excluded from
  the adjacency structure rather than silently corrupting results.
- Duplicate edge pairs (the same undirected edge seen more than once): the
  first occurrence is kept, later duplicates are reported and skipped.
- Rows with a non-numeric ``relationship_strength`` are still loaded (the
  baseline algorithms do not need the weight), but the issue is reported.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Tuple


NodeId = Any  # original node id type is preserved as read from the CSV


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #

@dataclass
class GraphLoadReport:
    """Everything that happened while loading/validating the dataset."""

    nodes_file: str
    edges_file: str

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

    def summary(self) -> str:
        lines = [
            f"Nodes file : {self.nodes_file}",
            f"Edges file : {self.edges_file}",
            f"Nodes      : {self.nodes_loaded} loaded / {self.nodes_total_rows} rows "
            f"({len(self.nodes_rejected)} rejected)",
            f"Edges      : {self.edges_loaded} loaded / {self.edges_total_rows} rows",
            f"  - rejected (missing columns) : {len(self.edges_rejected_missing_columns)}",
            f"  - rejected (unknown node id) : {len(self.edges_rejected_unknown_node)}",
            f"  - rejected (self-loop)       : {len(self.edges_rejected_self_loop)}",
            f"  - rejected (duplicate)       : {len(self.edges_rejected_duplicate)}",
            f"  - weight parse warnings      : {len(self.edges_weight_parse_warnings)}",
            f"Isolated nodes (degree 0) : {self.isolated_node_count}",
        ]
        return "\n".join(lines)


@dataclass
class GraphData:
    """
    In-memory undirected graph representation.

    Adjacency lists are the chosen structure because the required
    algorithms (degree centrality, PageRank) only ever need "neighbors of
    node v", which adjacency lists give in O(1) lookup + O(degree)
    iteration, with memory proportional to 2 * num_edges (each undirected
    edge contributes one entry to each endpoint's list) rather than an
    O(N^2) dense matrix. For this dataset's scale (20K nodes / 100K edges)
    that is roughly 200K small integers/ids of adjacency entries, which is
    far cheaper than a 20,000 x 20,000 matrix.
    """

    node_ids: List[NodeId]  # preserves original ids and first-seen order
    node_attributes: Dict[NodeId, Dict[str, Any]]
    adjacency: Dict[NodeId, List[NodeId]]
    edge_weights: Dict[FrozenSet[NodeId], float]
    is_directed: bool = False  # resolved convention: undirected

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        """Number of unique undirected edges (not adjacency-list entries)."""
        return len(self.edge_weights)

    def degree(self, node: NodeId) -> int:
        """Degree of a node (number of distinct neighbors)."""
        return len(self.adjacency.get(node, []))

    def neighbors(self, node: NodeId) -> List[NodeId]:
        return self.adjacency.get(node, [])


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

REQUIRED_NODE_COLUMNS = ("node_id", "investor_id", "investor_type")
REQUIRED_EDGE_COLUMNS = ("source", "target", "relationship_strength")


def _coerce_id(raw: str) -> NodeId:
    """
    Preserve the original node id value, but normalize numeric-looking ids
    to int so that '7' and ' 7 ' and 7 all refer to the same node. Falls
    back to the original (stripped) string if it is not purely numeric,
    so non-numeric ids used elsewhere in the project still work.
    """
    s = raw.strip()
    try:
        return int(s)
    except (ValueError, TypeError):
        return s


def _load_nodes(nodes_path: str, report: GraphLoadReport) -> Tuple[List[NodeId], Dict[NodeId, Dict[str, Any]]]:
    node_ids: List[NodeId] = []
    node_attributes: Dict[NodeId, Dict[str, Any]] = {}

    with open(nodes_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_NODE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"network_nodes.csv is missing required column(s): {missing}. "
                f"Found columns: {reader.fieldnames}"
            )

        for row_index, row in enumerate(reader):
            report.nodes_total_rows += 1
            raw_id = row.get("node_id")
            if raw_id is None or raw_id.strip() == "":
                report.nodes_rejected.append(
                    {"row_index": row_index, "reason": "missing node_id", "row": row}
                )
                continue

            node_id = _coerce_id(raw_id)
            if node_id in node_attributes:
                # Duplicate node row: keep the first, report the rest.
                report.nodes_rejected.append(
                    {"row_index": row_index, "reason": "duplicate node_id", "row": row}
                )
                continue

            node_attributes[node_id] = {
                "investor_id": row.get("investor_id"),
                "investor_type": row.get("investor_type"),
            }
            node_ids.append(node_id)
            report.nodes_loaded += 1

    return node_ids, node_attributes


def _load_edges(
    edges_path: str,
    valid_node_ids: set,
    report: GraphLoadReport,
) -> Tuple[Dict[NodeId, List[NodeId]], Dict[FrozenSet[NodeId], float]]:
    adjacency: Dict[NodeId, List[NodeId]] = {nid: [] for nid in valid_node_ids}
    edge_weights: Dict[FrozenSet[NodeId], float] = {}

    with open(edges_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_EDGE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(
                f"network_edges.csv is missing required column(s): {missing}. "
                f"Found columns: {reader.fieldnames}"
            )

        for row_index, row in enumerate(reader):
            report.edges_total_rows += 1

            raw_source = row.get("source")
            raw_target = row.get("target")
            if raw_source is None or raw_target is None or raw_source.strip() == "" or raw_target.strip() == "":
                report.edges_rejected_missing_columns.append(
                    {"row_index": row_index, "reason": "missing source/target", "row": row}
                )
                continue

            source = _coerce_id(raw_source)
            target = _coerce_id(raw_target)

            if source not in valid_node_ids or target not in valid_node_ids:
                report.edges_rejected_unknown_node.append(
                    {
                        "row_index": row_index,
                        "reason": "source or target not present in network_nodes.csv",
                        "row": row,
                    }
                )
                continue

            if source == target:
                report.edges_rejected_self_loop.append(
                    {"row_index": row_index, "reason": "self-loop", "row": row}
                )
                continue

            edge_key = frozenset((source, target))
            if edge_key in edge_weights:
                report.edges_rejected_duplicate.append(
                    {"row_index": row_index, "reason": "duplicate undirected edge", "row": row}
                )
                continue

            raw_weight = row.get("relationship_strength")
            weight: Optional[float]
            try:
                weight = float(raw_weight)
            except (TypeError, ValueError):
                weight = None
                report.edges_weight_parse_warnings.append(
                    {
                        "row_index": row_index,
                        "reason": "relationship_strength not numeric; stored as None",
                        "row": row,
                    }
                )

            edge_weights[edge_key] = weight if weight is not None else float("nan")

            # Undirected: add the connection to BOTH endpoints' adjacency lists.
            adjacency[source].append(target)
            adjacency[target].append(source)
            report.edges_loaded += 1

    return adjacency, edge_weights


def load_graph(nodes_path: str, edges_path: str) -> Tuple[GraphData, GraphLoadReport]:
    """
    Load and validate the shared dataset into a GraphData structure.

    Never modifies the original CSV files (open in read-only mode only).

    Returns
    -------
    (GraphData, GraphLoadReport)

    Raises
    ------
    FileNotFoundError
        With a clear message naming the missing path, if either CSV file
        does not exist.
    ValueError
        If a required column is missing from either CSV file's header.
    """
    for path, label in ((nodes_path, "nodes_path"), (edges_path, "edges_path")):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} does not point to an existing file: {path!r}")

    report = GraphLoadReport(nodes_file=nodes_path, edges_file=edges_path)

    node_ids, node_attributes = _load_nodes(nodes_path, report)
    valid_node_ids = set(node_ids)

    adjacency, edge_weights = _load_edges(edges_path, valid_node_ids, report)

    report.isolated_node_count = sum(1 for nid in node_ids if len(adjacency[nid]) == 0)

    graph = GraphData(
        node_ids=node_ids,
        node_attributes=node_attributes,
        adjacency=adjacency,
        edge_weights=edge_weights,
        is_directed=False,
    )
    return graph, report


def build_graph_from_edges(
    node_ids: List[NodeId],
    edges: List[Tuple[NodeId, NodeId, Optional[float]]],
) -> GraphData:
    """
    Build a GraphData directly from an in-memory node/edge list.

    Used by the synthetic test suite to construct small, hand-verifiable
    graphs without needing CSV files on disk. Applies the same undirected,
    no-self-loop, no-duplicate-edge rules as :func:`load_graph`.
    """
    valid = set(node_ids)
    adjacency: Dict[NodeId, List[NodeId]] = {nid: [] for nid in node_ids}
    edge_weights: Dict[FrozenSet[NodeId], float] = {}

    for source, target, weight in edges:
        if source not in valid or target not in valid:
            raise ValueError(f"Edge ({source}, {target}) references an unknown node id")
        if source == target:
            continue  # self-loop: excluded, same policy as load_graph
        key = frozenset((source, target))
        if key in edge_weights:
            continue  # duplicate: first occurrence wins
        edge_weights[key] = weight if weight is not None else float("nan")
        adjacency[source].append(target)
        adjacency[target].append(source)

    return GraphData(
        node_ids=list(node_ids),
        node_attributes={nid: {} for nid in node_ids},
        adjacency=adjacency,
        edge_weights=edge_weights,
        is_directed=False,
    )