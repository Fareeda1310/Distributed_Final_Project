"""NetworkX as the GROUND TRUTH for the hand-written graph algorithms.

The project statement asks that BFS, Degree Centrality and PageRank be validated against an established
library. Before this module NetworkX was not used anywhere. Here every algorithm is compared with the
NetworkX function that computes the same quantity.

What is compared with what, and the decisions that make the comparison fair
---------------------------------------------------------------------------
* The graph is rebuilt in NetworkX from the project's own ``GraphData`` (every node, including isolated ones,
  and every undirected edge once). The edge count is checked, so a faulty conversion cannot hide a bug.
* UNWEIGHTED. The engines ignore edge weights (the shared dataset has a ``relationship_strength`` column,
  they do not use it). NetworkX's ``pagerank`` defaults to ``weight="weight"``; the NetworkX graph here has
  no weight attributes and ``weight=None`` is passed explicitly, so both sides treat every edge as 1.
* Degree centrality: ``degree / (n - 1)`` in both (``networkx.degree_centrality``). Compared per node.
* PageRank: same damping, uniform teleportation and uniform redistribution of dangling (isolated) nodes, which
  is what ``networkx.pagerank`` does by default. Both are run with a very small tolerance so the difference
  measures correctness, not the stopping rule (the engines stop on L1 change < tolerance, NetworkX on
  L1 change < n * tol).
* BFS: ``networkx.single_source_shortest_path_length`` must give exactly the same node -> hop-distance map
  (same reachable set, same distances).
* Shortest path: a shortest path is NOT unique, so the exact node list is not compared. Compared instead:
  the distance equals NetworkX's, and the returned path is a valid path in the NetworkX graph (starts at the
  source, ends at the target, every step is a real edge, no repeated node, length equals the distance).
  Unreachable pairs must give distance -1 and an empty path.

``networkx`` is only needed to validate (it is in ``requirements.txt``); the engines never import it.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Tuple

import networkx as nx

PAGERANK_ATOL = 1e-9           # absolute per-node difference allowed at the tight tolerances below
DEGREE_ATOL = 1e-12            # same formula d / (n - 1) on both sides: only float rounding can differ

# Tolerances for a validation-grade comparison (the engines' default is 1e-6, far looser).
ENGINE_PAGERANK_TOLERANCE = 1e-13
NETWORKX_PAGERANK_TOL = 1e-15


def to_networkx(graph) -> "nx.Graph":
    """Rebuild a ``GraphData`` as an unweighted ``networkx.Graph`` (isolated nodes included)."""
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(graph.node_ids)
    order = {node: index for index, node in enumerate(graph.node_ids)}
    for node in graph.node_ids:
        for neighbour in graph.adjacency[node]:
            if order[node] < order[neighbour]:           # each undirected edge once
                nx_graph.add_edge(node, neighbour)
    if nx_graph.number_of_nodes() != graph.num_nodes or nx_graph.number_of_edges() != graph.num_edges:
        raise ValueError(
            f"conversion to NetworkX changed the graph: nodes {graph.num_nodes} -> {nx_graph.number_of_nodes()}, "
            f"edges {graph.num_edges} -> {nx_graph.number_of_edges()}"
        )
    return nx_graph


# --------------------------------------------------------------------------- #
# Degree centrality
# --------------------------------------------------------------------------- #

def compare_degree_centrality(result, nx_graph) -> Dict[str, Any]:
    """``result`` is a ``DegreeCentralityResult``. Returns max absolute difference and whether it matches."""
    expected = nx.degree_centrality(nx_graph)
    return _compare_score_maps(result.centrality, expected, DEGREE_ATOL)


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #

def networkx_pagerank(nx_graph, damping: float = 0.85, max_iterations: int = 10_000) -> Dict[Any, float]:
    return nx.pagerank(nx_graph, alpha=damping, tol=NETWORKX_PAGERANK_TOL, max_iter=max_iterations, weight=None)


def compare_pagerank(result, nx_graph, damping: Optional[float] = None) -> Dict[str, Any]:
    """``result`` is a ``PageRankResult``; it must have been computed with a tolerance of about
    ``ENGINE_PAGERANK_TOLERANCE``, otherwise the stopping rule (not a bug) will dominate the difference."""
    expected = networkx_pagerank(nx_graph, result.damping if damping is None else damping)
    comparison = _compare_score_maps(result.scores, expected, PAGERANK_ATOL)
    comparison["engine_converged"] = bool(result.converged)
    comparison["engine_scores_sum"] = float(result.scores_sum)
    comparison["rank_order_matches"] = _same_ranking(result.scores, expected)
    comparison["match"] = bool(comparison["match"] and result.converged)
    return comparison


def _same_ranking(scores: Dict[Any, float], expected: Dict[Any, float], top: int = 50) -> bool:
    """The top-``top`` nodes are the same SET (ties at the cut-off can legitimately be ordered differently)."""
    def top_nodes(values):
        ranked = sorted(values.items(), key=lambda item: (-item[1], str(item[0])))
        cutoff = ranked[min(top, len(ranked)) - 1][1] if ranked else 0.0
        return {node for node, value in ranked if value > cutoff + 1e-12}
    return top_nodes(scores) == top_nodes(expected)


# --------------------------------------------------------------------------- #
# BFS and shortest path
# --------------------------------------------------------------------------- #

def compare_bfs(distances_by_source: Dict[Any, Dict[Any, int]], nx_graph) -> Dict[str, Any]:
    """Exact comparison of every ``source -> {node: hops}`` map with NetworkX."""
    mismatched_sources = []
    for source, distances in distances_by_source.items():
        expected = dict(nx.single_source_shortest_path_length(nx_graph, source))
        if distances != expected:
            mismatched_sources.append(source)
    return {
        "sources_checked": len(distances_by_source),
        "sources_mismatched": mismatched_sources,
        "match": not mismatched_sources,
    }


def compare_shortest_paths(paths: Dict[Tuple[Any, Any], list], distances: Dict[Tuple[Any, Any], int],
                           nx_graph) -> Dict[str, Any]:
    """Distance equal to NetworkX's and the path itself valid (see the module docstring)."""
    problems = []
    for (source, target), path in paths.items():
        distance = distances[(source, target)]
        try:
            expected = nx.shortest_path_length(nx_graph, source, target)
        except nx.NetworkXNoPath:
            expected = -1
        if distance != expected:
            problems.append(((source, target), f"distance {distance} != networkx {expected}"))
            continue
        if expected == -1:
            if path:
                problems.append(((source, target), "unreachable pair must have an empty path"))
            continue
        if not path or path[0] != source or path[-1] != target:
            problems.append(((source, target), "path does not start at the source and end at the target"))
        elif len(path) - 1 != expected or len(set(path)) != len(path):
            problems.append(((source, target), "path length is not the shortest or repeats a node"))
        elif not all(nx_graph.has_edge(a, b) for a, b in zip(path, path[1:])):
            problems.append(((source, target), "path uses a step that is not an edge"))
    return {"pairs_checked": len(paths), "problems": problems, "match": not problems}


# --------------------------------------------------------------------------- #
# Shared helper
# --------------------------------------------------------------------------- #

def _compare_score_maps(actual: Dict[Any, float], expected: Dict[Any, float], atol: float) -> Dict[str, Any]:
    missing = set(expected) ^ set(actual)
    if missing:
        return {"max_abs_diff": float("inf"), "node_sets_equal": False, "match": False}
    max_diff = max((abs(actual[node] - expected[node]) for node in expected), default=0.0)
    return {"max_abs_diff": float(max_diff), "node_sets_equal": True, "match": bool(max_diff <= atol)}


def pagerank_kwargs() -> Dict[str, float]:
    """Arguments to give the engines so that ``compare_pagerank`` compares correctness, not stopping rules."""
    return {"tolerance": ENGINE_PAGERANK_TOLERANCE, "max_iterations": 10_000}


def validate_all(graph, sources: Iterable[Any], pairs: Iterable[Tuple[Any, Any]], damping: float = 0.85) -> Dict[str, Any]:
    """One call that runs the sequential engines and checks all four quantities. Used by the command line:
    ``python -m graph_analytics.networkx_reference``."""
    from .degree_centrality import degree_centrality_sequential
    from .pagerank import pagerank_sequential
    from .traversal import bfs_sequential, shortest_path_sequential

    nx_graph = to_networkx(graph)
    sources, pairs = list(sources), list(pairs)
    bfs_result = bfs_sequential(graph, sources)
    path_result = shortest_path_sequential(graph, pairs)
    return {
        "degree_centrality": compare_degree_centrality(degree_centrality_sequential(graph), nx_graph),
        "pagerank": compare_pagerank(pagerank_sequential(graph, damping=damping, **pagerank_kwargs()), nx_graph, damping),
        "bfs": compare_bfs(bfs_result.distances_by_source, nx_graph),
        "shortest_path": compare_shortest_paths(path_result.paths, path_result.distances, nx_graph),
    }


def main(argv=None) -> int:
    import argparse
    from .graph_builder import generate_synthetic_graph

    parser = argparse.ArgumentParser(description="Validate the graph engines against NetworkX.")
    parser.add_argument("--nodes", type=int, default=2_000)
    parser.add_argument("--avg-degree", type=float, default=6.0)
    parser.add_argument("--isolated-fraction", type=float, default=0.05)
    parser.add_argument("--structure", default="random", choices=["random", "power_law", "community"])
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args(argv)

    graph = generate_synthetic_graph(arguments.nodes, avg_degree=arguments.avg_degree, seed=arguments.seed,
                                     structure=arguments.structure, isolated_fraction=arguments.isolated_fraction)
    ids = graph.node_ids
    sources = ids[:: max(1, len(ids) // 20)][:20]
    pairs = [(ids[i], ids[-1 - i]) for i in range(0, min(20, len(ids) // 2))]
    report = validate_all(graph, sources, pairs)
    print(f"graph: {graph.num_nodes:,} nodes, {graph.num_edges:,} edges ({arguments.structure}, seed {arguments.seed})")
    ok = True
    for name, outcome in report.items():
        detail = {k: v for k, v in outcome.items() if k not in ("match", "problems", "sources_mismatched")}
        print(f"  {name:<18} {'PASS' if outcome['match'] else 'FAIL'}   {detail}")
        ok &= outcome["match"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
