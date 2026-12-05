"""
graph_builder.py
================

Graph construction helpers for the Graph Analytics Engine (Member 3).

Everything here produces the project's one graph representation,
:class:`~graph_analytics.data_loading.GraphData` (undirected, adjacency lists,
every edge stored in both directions, no self-loops, no duplicate edges), so the
results can be fed straight into Degree Centrality / PageRank in any mode.

What lives here
---------------
* **Synthetic graphs** - :func:`generate_synthetic_graph`: reproducible (seeded),
  configurable size (nodes + edges / density / average degree) and structure
  (``"random"``, ``"power_law"``, ``"community"``), optional isolated nodes
  (which are the *dangling* nodes of PageRank). Used by the scalability
  benchmark so every execution mode is measured on the *same* graph.
* **Fast builders** - :func:`graph_from_edge_arrays` (NumPy index arrays, for
  big graphs) and :func:`graph_from_adjacency` (neighbour lists). Both validate
  their input and raise :class:`GraphDataError` instead of guessing. Dirty
  edge lists (duplicates, self-loops, unknown ids) belong to
  ``build_graph_from_edges`` / ``load_graph``, which implement the project's
  data-quality policy and report what they rejected.
* **Small closed-form factories** - :func:`path_graph`, :func:`ring_graph`,
  :func:`star_graph`, :func:`complete_graph`, :func:`isolated_graph`; handy for
  tests because their degrees / PageRank are known analytically.
* **Utilities** - :func:`edge_list`, :func:`induced_subgraph`,
  :func:`subsample_edges` (moved here from the benchmark, which re-exports
  them) and :func:`graph_fingerprint` (a hash proving that two runs used the
  identical graph).

Memory note
-----------
The weight map of a loaded graph (``frozenset`` key + float per edge) costs
about 250 bytes per edge, i.e. most of a graph's memory. Synthetic graphs are
therefore built **without** it by default (``with_weights=False``; the edge
count is kept in ``GraphData.stored_edge_count``). The algorithms never use
weights, so results are unaffected. Without weights an edge's weight is
``nan`` in :func:`edge_list`.

NumPy is imported lazily, only by the functions that need it, so
``import graph_analytics`` keeps working without it.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .data_loading import GraphData, GraphDataError, NodeId, build_graph_from_edges

STRUCTURES = ("random", "power_law", "community")

_MAX_ROUNDS = 60  # rejection-sampling rounds before giving up on placing all edges


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #

def _int_arg(name: str, value: Any, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r} ({type(value).__name__})")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _real_arg(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r} ({type(value).__name__})")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:  # pragma: no cover - numpy is in requirements.txt
        raise ImportError(
            "This function needs NumPy (`pip install numpy`); it is listed in requirements.txt."
        ) from exc


# --------------------------------------------------------------------------- #
# Building a GraphData from clean index arrays
# --------------------------------------------------------------------------- #

def graph_from_edge_arrays(
    num_nodes: int,
    sources: Any,
    targets: Any,
    weights: Any = None,
    validate: bool = True,
) -> GraphData:
    """
    Build a graph on nodes ``0 .. num_nodes-1`` from two equally long integer
    arrays: undirected edge ``k`` is ``{sources[k], targets[k]}`` (stored once).

    The input must already be a *simple* graph: ``validate=True`` (default)
    raises :class:`GraphDataError` for out-of-range indices, self-loops or
    duplicate edges (in either direction). ``validate=False`` skips those
    checks - use it only for edges you generated yourself.

    ``weights`` (optional, length E) fills ``edge_weights``; when omitted the
    weight map stays empty and ``stored_edge_count`` carries the edge count
    (see the module docstring). Neighbour order in ``adjacency[v]`` follows the
    order of the input edges, so the result is deterministic.
    """
    np = _numpy()
    n = _int_arg("num_nodes", num_nodes)
    src = np.asarray(sources)
    dst = np.asarray(targets)
    if src.ndim != 1 or dst.ndim != 1 or src.shape != dst.shape:
        raise GraphDataError(
            f"sources and targets must be 1-D arrays of equal length, got shapes {src.shape} and {dst.shape}")
    if src.size and (src.dtype.kind not in "iu" or dst.dtype.kind not in "iu"):
        raise GraphDataError(f"sources/targets must be integer arrays, got {src.dtype} and {dst.dtype}")
    src = src.astype(np.int64, copy=False)
    dst = dst.astype(np.int64, copy=False)
    m = int(src.size)

    w = None
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (m,):
            raise GraphDataError(f"weights must have one entry per edge ({m}), got shape {w.shape}")

    if validate and m:
        if int(src.min()) < 0 or int(dst.min()) < 0 or int(src.max()) >= n or int(dst.max()) >= n:
            raise GraphDataError(f"edge endpoint outside 0..{n - 1}")
        if bool((src == dst).any()):
            raise GraphDataError("self-loop edge found (the graph model is simple: no self-loops)")
        lo, hi = np.minimum(src, dst), np.maximum(src, dst)
        if np.unique(lo * n + hi).size != m:
            raise GraphDataError("duplicate edge found (same pair, in either direction)")

    # Both directions, grouped by node with a stable sort (keeps input edge order inside each list).
    both_a = np.concatenate((src, dst))
    both_b = np.concatenate((dst, src))
    order = np.argsort(both_a, kind="stable")
    both_b = both_b[order]
    offsets = np.concatenate(([0], np.cumsum(np.bincount(both_a, minlength=n)))).tolist()

    # One shared Python int object per node id: adjacency entries then cost 8 bytes (a pointer), not 36.
    ids = np.arange(n, dtype=np.int64).astype(object)
    flat = ids[both_b].tolist()
    node_ids: List[NodeId] = ids.tolist()
    adjacency = {nid: flat[offsets[i]:offsets[i + 1]] for i, nid in enumerate(node_ids)}

    edge_weights: Dict[Any, float] = {}
    if w is not None:
        edge_weights = {frozenset((u, v)): x for u, v, x in zip(src.tolist(), dst.tolist(), w.tolist())}

    return GraphData(
        node_ids=node_ids, node_attributes={}, adjacency=adjacency, edge_weights=edge_weights,
        is_directed=False, stored_edge_count=None if w is not None else m,
    )


def graph_from_adjacency(
    adjacency: Mapping[NodeId, Iterable[NodeId]],
    node_ids: Optional[Sequence[NodeId]] = None,
) -> GraphData:
    """
    Build a graph from neighbour lists ``{node: [neighbours]}``.

    The mapping must describe a simple undirected graph: every neighbour is a
    known node, no self-loops, no repeated neighbour, and the relation is
    symmetric (``v in adjacency[u]`` <=> ``u in adjacency[v]``). Violations
    raise :class:`GraphDataError` naming the offending pair - nothing is
    repaired silently. Node order is ``node_ids`` if given, else the mapping's
    key order; ``node_ids`` may list nodes that have no entry (isolated nodes).
    Neighbour order in the result may differ from the input order.
    """
    keys = list(adjacency.keys())
    nodes = list(node_ids) if node_ids is not None else keys
    known = set(nodes)
    if len(known) != len(nodes):
        raise GraphDataError("node_ids contains duplicate ids")
    for k in keys:
        if k not in known:
            raise GraphDataError(f"adjacency has an entry for {k!r}, which is not in node_ids")

    directed = set()
    for u in keys:
        for v in adjacency[u]:
            if v not in known:
                raise GraphDataError(f"node {u!r} lists unknown neighbour {v!r}")
            if u == v:
                raise GraphDataError(f"self-loop at node {u!r}")
            if (u, v) in directed:
                raise GraphDataError(f"node {u!r} lists neighbour {v!r} more than once")
            directed.add((u, v))
    for u, v in directed:
        if (v, u) not in directed:
            raise GraphDataError(f"asymmetric adjacency: {u!r} lists {v!r} but {v!r} does not list {u!r}")

    index = {n: i for i, n in enumerate(nodes)}
    edges = [(u, v, None) for (u, v) in sorted(directed, key=lambda p: (index[p[0]], index[p[1]]))
             if index[u] < index[v]]
    return build_graph_from_edges(nodes, edges, strict=True)


# --------------------------------------------------------------------------- #
# Small closed-form graphs (nodes 0..n-1)
# --------------------------------------------------------------------------- #

def _unit_edges(pairs: Iterable[Tuple[int, int]]) -> List[Tuple[int, int, float]]:
    return [(u, v, 1.0) for u, v in pairs]


def isolated_graph(num_nodes: int) -> GraphData:
    """``num_nodes`` nodes and no edges (every node is dangling)."""
    n = _int_arg("num_nodes", num_nodes)
    return build_graph_from_edges(list(range(n)), [])


def path_graph(num_nodes: int) -> GraphData:
    """Path 0-1-2-...-(n-1)."""
    n = _int_arg("num_nodes", num_nodes)
    return build_graph_from_edges(list(range(n)), _unit_edges((i, i + 1) for i in range(n - 1)))


def ring_graph(num_nodes: int) -> GraphData:
    """Cycle 0-1-...-(n-1)-0. ``n`` must be >= 3 (smaller cycles would need self-loops / duplicates)."""
    n = _int_arg("num_nodes", num_nodes, minimum=3)
    return build_graph_from_edges(list(range(n)), _unit_edges((i, (i + 1) % n) for i in range(n)))


def star_graph(num_leaves: int) -> GraphData:
    """Hub 0 connected to leaves 1..k."""
    k = _int_arg("num_leaves", num_leaves)
    return build_graph_from_edges(list(range(k + 1)), _unit_edges((0, i) for i in range(1, k + 1)))


def complete_graph(num_nodes: int) -> GraphData:
    """Every pair of the ``num_nodes`` nodes is connected."""
    n = _int_arg("num_nodes", num_nodes)
    return build_graph_from_edges(
        list(range(n)), _unit_edges((i, j) for i in range(n) for j in range(i + 1, n)))


# --------------------------------------------------------------------------- #
# Synthetic graph generation
# --------------------------------------------------------------------------- #

def _first_unique(np, a: int, m: int, draw, max_rounds: int = _MAX_ROUNDS):
    """
    Draw candidate pairs with ``draw(k) -> (u, v)`` until ``m`` distinct undirected
    non-loop pairs over ``0..a-1`` exist; return them in first-occurrence order
    (so the result depends only on the RNG stream, never on a sort).
    """
    keys = np.empty(0, dtype=np.int64)
    for _ in range(max_rounds):
        need = m - keys.size
        if need <= 0:
            break
        u, v = draw(int(need * 1.25) + 32)
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        fresh = (lo * a + hi)[lo != hi]
        merged = np.concatenate((keys, fresh))
        _, first = np.unique(merged, return_index=True)
        first.sort()
        keys = merged[first]
    if keys.size < m:
        raise GraphDataError(
            f"could only place {keys.size} of {m} distinct edges after {max_rounds} sampling rounds; "
            f"the requested graph is too dense for this structure - lower num_edges/density or use "
            f"structure='random'")
    keys = keys[:m]
    return keys // a, keys % a


def generate_synthetic_graph(
    num_nodes: int,
    num_edges: Optional[int] = None,
    *,
    density: Optional[float] = None,
    avg_degree: Optional[float] = None,
    seed: int = 42,
    structure: str = "random",
    isolated_fraction: float = 0.0,
    num_communities: int = 10,
    intra_fraction: float = 0.9,
    power_law_exponent: float = 2.5,
    with_weights: bool = False,
) -> GraphData:
    """
    Generate a reproducible synthetic undirected graph on nodes ``0 .. num_nodes-1``.

    Size - give at most one of:

    * ``num_edges``  exact number of undirected edges;
    * ``density``    fraction of all ``N(N-1)/2`` possible edges (0..1);
    * ``avg_degree`` average degree, i.e. ``round(avg_degree * N / 2)`` edges.

    With none of them, ``avg_degree = min(10, N-1)`` is used (the shared dataset has
    20,000 nodes / 100,000 edges = average degree 10). Explicit sizes that cannot be
    realised raise an error instead of being clamped.

    Structure (``structure=``):

    * ``"random"``     Erdos-Renyi G(N, M): every pair equally likely.
    * ``"power_law"``  Chung-Lu model: expected degrees follow a power law with the given
                       ``power_law_exponent`` (> 2), giving a few high-degree hubs. Hubs are
                       assigned to random node ids, not to the lowest ids.
    * ``"community"``  ``num_communities`` equal blocks of consecutive (active) node
                       indices; a fraction ``intra_fraction`` of the edges stays inside a block.

    ``isolated_fraction`` makes that share of the nodes (chosen at random) isolated,
    i.e. dangling nodes for PageRank; edges are placed among the remaining nodes.

    The result depends only on the arguments (NumPy ``default_rng(seed)``), so two
    calls with the same arguments give identical graphs - :func:`graph_fingerprint`
    proves it. Streams of ``numpy.random.Generator`` are stable for a fixed NumPy
    version; a different NumPy version may in principle produce a different graph for
    the same seed. ``with_weights=True`` also fills ``edge_weights`` with uniform
    (0.01, 1.0] values (costs ~250 bytes per edge; the algorithms ignore them).
    """
    np = _numpy()
    n = _int_arg("num_nodes", num_nodes)
    seed = _int_arg("seed", seed, minimum=0)
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}, got {structure!r}")
    isolated_fraction = _real_arg("isolated_fraction", isolated_fraction)
    if not 0.0 <= isolated_fraction < 1.0:
        raise ValueError(f"isolated_fraction must satisfy 0 <= f < 1, got {isolated_fraction}")
    given = [x for x in (num_edges, density, avg_degree) if x is not None]
    if len(given) > 1:
        raise ValueError("give at most one of num_edges, density and avg_degree")

    max_pairs = n * (n - 1) // 2
    if num_edges is not None:
        m = _int_arg("num_edges", num_edges)
    elif density is not None:
        density = _real_arg("density", density)
        if not 0.0 <= density <= 1.0:
            raise ValueError(f"density must be in [0, 1], got {density}")
        m = int(round(density * max_pairs))
    elif avg_degree is not None:
        avg_degree = _real_arg("avg_degree", avg_degree)
        if avg_degree < 0:
            raise ValueError(f"avg_degree must be >= 0, got {avg_degree}")
        m = int(round(avg_degree * n / 2))
    else:
        m = int(round(min(10.0, max(n - 1, 0)) * n / 2))

    rng = np.random.default_rng(seed)

    # Active (non-isolated) nodes: edges live on indices 0..a-1 of this sorted array.
    n_isolated = int(round(isolated_fraction * n))
    if n_isolated:
        isolated = rng.choice(n, size=n_isolated, replace=False)
        mask = np.ones(n, dtype=bool)
        mask[isolated] = False
        active = np.flatnonzero(mask)
    else:
        active = np.arange(n, dtype=np.int64)
    a = int(active.size)
    capacity = a * (a - 1) // 2
    if m > capacity:
        raise GraphDataError(
            f"cannot place {m} edges: only {capacity} distinct edges exist among the {a} non-isolated "
            f"nodes (num_nodes={n}, isolated_fraction={isolated_fraction})")

    if m == 0:
        u = v = np.empty(0, dtype=np.int64)
    elif structure == "random":
        if capacity <= 2_000_000:   # small/dense: exact uniform sample over all pairs
            iu, iv = np.triu_indices(a, k=1)
            pick = rng.choice(capacity, size=m, replace=False)   # random order, no repeats
            u, v = iu[pick], iv[pick]
        else:
            u, v = _first_unique(np, a, m, lambda k: (rng.integers(0, a, k), rng.integers(0, a, k)))
    elif structure == "power_law":
        gamma = _real_arg("power_law_exponent", power_law_exponent)
        if gamma <= 2.0:
            raise ValueError(f"power_law_exponent must be > 2, got {gamma}")
        weight = (np.arange(a, dtype=np.float64) + 1.0) ** (-1.0 / (gamma - 1.0))
        weight = weight[rng.permutation(a)]
        cdf = np.cumsum(weight)
        cdf /= cdf[-1]

        def draw_pl(k):
            return (np.minimum(np.searchsorted(cdf, rng.random(k)), a - 1),
                    np.minimum(np.searchsorted(cdf, rng.random(k)), a - 1))
        u, v = _first_unique(np, a, m, draw_pl)
    else:  # community
        k_comm = _int_arg("num_communities", num_communities, minimum=1)
        if k_comm > a:
            raise ValueError(f"num_communities ({k_comm}) cannot exceed the number of non-isolated nodes ({a})")
        p_in = _real_arg("intra_fraction", intra_fraction)
        if not 0.0 <= p_in <= 1.0:
            raise ValueError(f"intra_fraction must be in [0, 1], got {p_in}")
        bounds = (np.arange(k_comm + 1, dtype=np.int64) * a) // k_comm

        def draw_comm(k):
            c = rng.integers(0, k_comm, k)
            start, size = bounds[c], bounds[c + 1] - bounds[c]
            inside = rng.random(k) < p_in
            u_in = start + (rng.random(k) * size).astype(np.int64)
            v_in = start + (rng.random(k) * size).astype(np.int64)
            return (np.where(inside, u_in, rng.integers(0, a, k)),
                    np.where(inside, v_in, rng.integers(0, a, k)))
        u, v = _first_unique(np, a, m, draw_comm)

    src, dst = active[u], active[v]
    weights = None
    if with_weights:
        weights = 0.01 + 0.99 * rng.random(m)
    return graph_from_edge_arrays(n, src, dst, weights=weights, validate=False)


# --------------------------------------------------------------------------- #
# Utilities on existing graphs
# --------------------------------------------------------------------------- #

def edge_list(graph: GraphData) -> List[Tuple[Any, Any, float]]:
    """
    Unique undirected edges as ``(u, v, weight)`` in deterministic order (nodes-file order
    of ``u``, then adjacency order). The weight is ``nan`` when the graph has no weight map.
    """
    index = {n: i for i, n in enumerate(graph.node_ids)}
    nan = float("nan")
    weights = graph.edge_weights
    return [(u, v, weights.get(frozenset((u, v)), nan))
            for u in graph.node_ids for v in graph.adjacency[u] if index[u] < index[v]]


def induced_subgraph(graph: GraphData, num_nodes: int) -> GraphData:
    """The first ``num_nodes`` nodes (nodes-file order) and the edges among them."""
    num_nodes = _int_arg("num_nodes", num_nodes)
    if num_nodes >= graph.num_nodes:
        return graph
    keep = graph.node_ids[:num_nodes]
    kept = set(keep)
    return build_graph_from_edges(keep, [e for e in edge_list(graph) if e[0] in kept and e[1] in kept])


def subsample_edges(graph: GraphData, fraction: float, seed: int = 42) -> GraphData:
    """Keep a seeded random ``fraction`` of the edges (all nodes kept; may create isolated nodes)."""
    fraction = _real_arg("fraction", fraction)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    if fraction >= 1.0:
        return graph
    edges = edge_list(graph)
    chosen = random.Random(seed).sample(edges, int(round(len(edges) * fraction)))
    return build_graph_from_edges(graph.node_ids, chosen)


def graph_fingerprint(graph: GraphData) -> str:
    """
    SHA-256 (hex) of the graph's node order and its adjacency lists *in stored order*.
    Equal fingerprints mean identical graphs down to neighbour order, so a benchmark can
    prove that every execution mode received the same input. Weights/attributes are not hashed.
    """
    csr = graph.to_csr()
    h = hashlib.sha256()
    h.update(repr(csr.node_ids).encode("utf-8"))
    h.update(csr.offsets.tobytes())
    h.update(csr.neighbors.tobytes())
    return h.hexdigest()


def generate_graph(num_nodes: int, density: float = 0.2, seed: Optional[int] = None) -> GraphData:
    """
    Build a reproducible seeded undirected ``GraphData`` with 1-based node IDs ``1..num_nodes``.

    Parameters
    ----------
    num_nodes : int >= 0
    density   : float in ``[0.0, 1.0]`` (fraction of possible undirected edges)
    seed      : optional RNG seed for reproducibility

    Note: constant ``density`` implies O(N^2) edges for large N; for large sparse
    graphs with a target average degree, prefer :func:`generate_synthetic_graph`.
    """
    num_nodes = _int_arg("num_nodes", num_nodes, minimum=0)
    density = _real_arg("density", density)
    if not (0.0 <= density <= 1.0):
        raise ValueError(f"density must be in [0, 1], got {density}")

    node_ids = list(range(1, num_nodes + 1))
    max_edges = num_nodes * (num_nodes - 1) // 2
    target_edges = int(density * max_edges)
    if target_edges == 0 or num_nodes < 2:
        return build_graph_from_edges(node_ids, [])

    if target_edges == max_edges:
        edges = [
            (u, v, 1.0)
            for u in range(1, num_nodes + 1)
            for v in range(u + 1, num_nodes + 1)
        ]
        return build_graph_from_edges(node_ids, edges)

    rng = random.Random(seed)
    if density > 0.5:
        missing_count = max_edges - target_edges
        missing: set = set()
        while len(missing) < missing_count:
            a, b = rng.randint(1, num_nodes), rng.randint(1, num_nodes)
            if a == b:
                continue
            pair = (a, b) if a < b else (b, a)
            missing.add(pair)
        edges = [
            (u, v, 1.0)
            for u in range(1, num_nodes + 1)
            for v in range(u + 1, num_nodes + 1)
            if (u, v) not in missing
        ]
    else:
        chosen: set = set()
        while len(chosen) < target_edges:
            a, b = rng.randint(1, num_nodes), rng.randint(1, num_nodes)
            if a == b:
                continue
            pair = (a, b) if a < b else (b, a)
            chosen.add(pair)
        edges = [(u, v, 1.0) for u, v in chosen]
    return build_graph_from_edges(node_ids, edges)
