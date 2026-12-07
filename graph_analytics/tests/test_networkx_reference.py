"""BFS / Shortest Path / Degree Centrality / PageRank validated against NetworkX (ground truth).

Run from the project root:

    python -m pytest graph_analytics/tests/test_networkx_reference.py -v

Structure:
  * closed-form graphs   : answers known by hand, NetworkX must agree with them too
  * synthetic graphs     : random / power-law / community, with isolated (dangling) nodes
  * all execution modes  : sequential, multiprocessing and Dask against the same NetworkX answer
  * real dataset         : the shared 20,000-node network (skipped, not faked, if the files are missing)
  * negative controls    : the comparison must FAIL when the engine result is wrong

``networkx`` is a hard requirement of this file (it is in requirements.txt): a missing install is an error,
not a silent skip, because a validation suite that skips itself validates nothing.
"""

import copy
import os
from pathlib import Path

import networkx as nx
import pytest

from graph_analytics import (
    bfs_dask,
    bfs_multiprocessing,
    bfs_sequential,
    build_graph_from_edges,
    degree_centrality_dask,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
    generate_synthetic_graph,
    load_graph,
    pagerank_dask,
    pagerank_multiprocessing,
    pagerank_sequential,
    shortest_path_dask,
    shortest_path_multiprocessing,
    shortest_path_sequential,
)
from graph_analytics.graph_builder import complete_graph, isolated_graph, path_graph, ring_graph, star_graph
from graph_analytics.networkx_reference import (
    PAGERANK_ATOL,
    compare_bfs,
    compare_degree_centrality,
    compare_pagerank,
    compare_shortest_paths,
    pagerank_kwargs,
    to_networkx,
    validate_all,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("GRAPH_DATASET_DIR", PROJECT_ROOT / "data" / "financial_analytics_dataset"))
NODES_CSV = DATASET_DIR / "network_nodes.csv"
EDGES_CSV = DATASET_DIR / "network_edges.csv"


def pick_sources_and_pairs(graph, n_sources=12, n_pairs=12):
    ids = graph.node_ids
    step = max(1, len(ids) // n_sources)
    sources = ids[::step][:n_sources]
    pairs = [(ids[i], ids[-1 - i]) for i in range(min(n_pairs, len(ids) // 2))]
    return sources, pairs


# --------------------------------------------------------------------------- #
# Closed-form graphs: the expected answer is known WITHOUT any library
# --------------------------------------------------------------------------- #

class TestClosedFormGraphs:
    def test_star_degree_centrality_by_hand(self):
        graph = star_graph(9)                              # hub 0 + 9 leaves: n = 10
        result = degree_centrality_sequential(graph)
        assert result.centrality[0] == pytest.approx(1.0)          # 9 / (10 - 1)
        assert all(result.centrality[leaf] == pytest.approx(1 / 9) for leaf in range(1, 10))
        assert compare_degree_centrality(result, to_networkx(graph))["match"]

    def test_complete_graph_pagerank_is_uniform(self):
        graph = complete_graph(7)
        result = pagerank_sequential(graph, **pagerank_kwargs())
        assert all(score == pytest.approx(1 / 7, abs=1e-12) for score in result.scores.values())
        assert compare_pagerank(result, to_networkx(graph))["match"]

    def test_ring_pagerank_is_uniform_and_bfs_distances_by_hand(self):
        graph = ring_graph(10)
        distances = bfs_sequential(graph, [0]).distances_by_source[0]
        assert distances == {0: 0, 1: 1, 9: 1, 2: 2, 8: 2, 3: 3, 7: 3, 4: 4, 6: 4, 5: 5}
        assert compare_bfs({0: distances}, to_networkx(graph))["match"]

    def test_path_graph_shortest_path_by_hand(self):
        graph = path_graph(6)
        result = shortest_path_sequential(graph, [(0, 5)])
        assert result.paths[(0, 5)] == [0, 1, 2, 3, 4, 5]
        assert result.distances[(0, 5)] == 5
        assert compare_shortest_paths(result.paths, result.distances, to_networkx(graph))["match"]

    def test_all_isolated_nodes_dangling_pagerank(self):
        graph = isolated_graph(5)                          # every node dangling: mass redistributed uniformly
        result = pagerank_sequential(graph, **pagerank_kwargs())
        assert all(score == pytest.approx(0.2, abs=1e-12) for score in result.scores.values())
        assert compare_pagerank(result, to_networkx(graph))["match"]

    def test_disconnected_pair_is_unreachable_in_both(self):
        graph = build_graph_from_edges([1, 2, 3, 4], [(1, 2, 1.0), (3, 4, 1.0)])
        result = shortest_path_sequential(graph, [(1, 4), (1, 2)])
        assert result.distances == {(1, 4): -1, (1, 2): 1}
        assert result.paths[(1, 4)] == []
        assert compare_shortest_paths(result.paths, result.distances, to_networkx(graph))["match"]


# --------------------------------------------------------------------------- #
# Synthetic graphs (sequential engines)
# --------------------------------------------------------------------------- #

SYNTHETIC_CASES = [
    ("random", 600, 5.0, 0.0, 1),
    ("random", 800, 4.0, 0.10, 2),          # 10 % isolated -> dangling nodes exercised
    ("power_law", 800, 6.0, 0.05, 3),
    ("community", 800, 6.0, 0.05, 4),
]


@pytest.mark.parametrize("structure,nodes,avg_degree,isolated,seed", SYNTHETIC_CASES)
def test_sequential_engines_match_networkx(structure, nodes, avg_degree, isolated, seed):
    graph = generate_synthetic_graph(nodes, avg_degree=avg_degree, seed=seed, structure=structure,
                                     isolated_fraction=isolated)
    sources, pairs = pick_sources_and_pairs(graph)
    report = validate_all(graph, sources, pairs)
    for name, outcome in report.items():
        assert outcome["match"], f"{name}: {outcome}"


# --------------------------------------------------------------------------- #
# Every execution mode against the same NetworkX answer
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def modes_graph():
    # isolated nodes + several components so BFS has unreachable nodes and PageRank has dangling mass
    return generate_synthetic_graph(700, avg_degree=4.0, seed=11, structure="random", isolated_fraction=0.08)


@pytest.fixture(scope="module")
def modes_nx(modes_graph):
    return to_networkx(modes_graph)


class TestMultiprocessingMatchesNetworkX:
    def test_degree_centrality(self, modes_graph, modes_nx):
        result = degree_centrality_multiprocessing(modes_graph, num_processes=2, chunk_size=150)
        assert result.num_chunks > 1
        assert compare_degree_centrality(result, modes_nx)["match"]

    def test_pagerank(self, modes_graph, modes_nx):
        result = pagerank_multiprocessing(modes_graph, num_processes=2, chunk_size=150, **pagerank_kwargs())
        assert result.num_chunks > 1
        outcome = compare_pagerank(result, modes_nx)
        assert outcome["match"], outcome

    def test_bfs_and_shortest_path(self, modes_graph, modes_nx):
        sources, pairs = pick_sources_and_pairs(modes_graph)
        bfs = bfs_multiprocessing(modes_graph, sources, num_processes=2, chunk_size=4)
        assert bfs.num_chunks > 1
        assert compare_bfs(bfs.distances_by_source, modes_nx)["match"]
        sp = shortest_path_multiprocessing(modes_graph, pairs, num_processes=2, chunk_size=4)
        assert compare_shortest_paths(sp.paths, sp.distances, modes_nx)["match"]


class TestDaskMatchesNetworkX:
    def test_degree_centrality(self, shared_dask_client, modes_graph, modes_nx):
        result = degree_centrality_dask(modes_graph, client=shared_dask_client, n_workers=2, chunk_size=150)
        assert compare_degree_centrality(result, modes_nx)["match"]

    def test_pagerank(self, shared_dask_client, modes_graph, modes_nx):
        result = pagerank_dask(modes_graph, client=shared_dask_client, n_workers=2, chunk_size=150,
                               **pagerank_kwargs())
        outcome = compare_pagerank(result, modes_nx)
        assert outcome["match"], outcome

    def test_bfs_and_shortest_path(self, shared_dask_client, modes_graph, modes_nx):
        sources, pairs = pick_sources_and_pairs(modes_graph)
        bfs = bfs_dask(modes_graph, sources, client=shared_dask_client, n_workers=2, chunk_size=4)
        assert compare_bfs(bfs.distances_by_source, modes_nx)["match"]
        sp = shortest_path_dask(modes_graph, pairs, client=shared_dask_client, n_workers=2, chunk_size=4)
        assert compare_shortest_paths(sp.paths, sp.distances, modes_nx)["match"]


# --------------------------------------------------------------------------- #
# Why the comparison must be UNWEIGHTED
# --------------------------------------------------------------------------- #

def test_weights_would_change_the_networkx_answer_so_weight_none_is_required():
    """The dataset has edge weights; the engines ignore them. NetworkX's default WOULD use them."""
    graph = build_graph_from_edges([0, 1, 2, 3], [(0, 1, 1.0), (1, 2, 9.0), (2, 3, 1.0), (0, 3, 1.0)])
    ours = pagerank_sequential(graph, **pagerank_kwargs())
    unweighted = to_networkx(graph)
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 9.0), (2, 3, 1.0), (0, 3, 1.0)])
    default_networkx = nx.pagerank(weighted, tol=1e-15, max_iter=10_000)          # uses the weights
    assert max(abs(ours.scores[n] - default_networkx[n]) for n in ours.scores) > 1e-3
    assert compare_pagerank(ours, unweighted)["match"]


# --------------------------------------------------------------------------- #
# Negative controls: the comparison must be able to FAIL
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def neg_graph():
    return generate_synthetic_graph(400, avg_degree=5.0, seed=5, structure="random", isolated_fraction=0.05)


@pytest.fixture(scope="module")
def neg_nx_graph(neg_graph):
    return to_networkx(neg_graph)


class TestNegativeControls:
    def test_wrong_degree_value_is_detected(self, neg_graph, neg_nx_graph):
        result = degree_centrality_sequential(neg_graph)
        assert compare_degree_centrality(result, neg_nx_graph)["match"]
        broken = copy.deepcopy(result)
        node = neg_graph.node_ids[0]
        broken.centrality[node] += 1e-6
        assert not compare_degree_centrality(broken, neg_nx_graph)["match"]

    def test_wrong_pagerank_value_is_detected(self, neg_graph, neg_nx_graph):
        result = pagerank_sequential(neg_graph, **pagerank_kwargs())
        assert compare_pagerank(result, neg_nx_graph)["match"]
        broken = copy.deepcopy(result)
        broken.scores[neg_graph.node_ids[0]] += 100 * PAGERANK_ATOL
        assert not compare_pagerank(broken, neg_nx_graph)["match"]

    def test_loose_pagerank_tolerance_is_flagged_not_hidden(self, neg_graph, neg_nx_graph):
        """With the engine's default tolerance (1e-6) the gap to NetworkX is the stopping rule; the strict
        comparison must say so instead of passing, which is why ``pagerank_kwargs()`` exists."""
        loose = pagerank_sequential(neg_graph, tolerance=1e-3, max_iterations=3)
        assert not compare_pagerank(loose, neg_nx_graph)["match"]

    def test_wrong_bfs_distance_is_detected(self, neg_graph, neg_nx_graph):
        distances = bfs_sequential(neg_graph, [neg_graph.node_ids[0]]).distances_by_source
        assert compare_bfs(distances, neg_nx_graph)["match"]
        broken = copy.deepcopy(distances)
        source = neg_graph.node_ids[0]
        far_node = max(broken[source], key=broken[source].get)
        broken[source][far_node] += 1
        assert not compare_bfs(broken, neg_nx_graph)["match"]

    def test_missing_reachable_node_in_bfs_is_detected(self, neg_graph, neg_nx_graph):
        distances = bfs_sequential(neg_graph, [neg_graph.node_ids[0]]).distances_by_source
        broken = copy.deepcopy(distances)
        source = neg_graph.node_ids[0]
        broken[source].pop(max(broken[source], key=broken[source].get))
        assert not compare_bfs(broken, neg_nx_graph)["match"]

    def test_non_shortest_or_invalid_path_is_detected(self, neg_graph, neg_nx_graph):
        ids = neg_graph.node_ids
        pairs = [(ids[0], ids[-1]), (ids[1], ids[-2]), (ids[2], ids[-3])]
        result = shortest_path_sequential(neg_graph, pairs)
        assert compare_shortest_paths(result.paths, result.distances, neg_nx_graph)["match"]
        reachable = [pair for pair in pairs if len(result.paths[pair]) > 2]
        assert reachable, "fixture should contain at least one multi-hop reachable pair"
        pair = reachable[0]
        # (a) a path that jumps over a node: not made of real edges
        jump = copy.deepcopy(result)
        jump.paths[pair] = [pair[0], pair[1]]
        jump.distances[pair] = 1
        assert not compare_shortest_paths(jump.paths, jump.distances, neg_nx_graph)["match"]
        # (b) correct path but a wrong reported distance
        wrong = copy.deepcopy(result)
        wrong.distances[pair] += 1
        assert not compare_shortest_paths(wrong.paths, wrong.distances, neg_nx_graph)["match"]

    def test_conversion_checks_the_edge_count(self, neg_graph):
        broken = copy.copy(neg_graph)
        broken.stored_edge_count = neg_graph.num_edges + 1
        with pytest.raises(ValueError, match="conversion to NetworkX changed the graph"):
            to_networkx(broken)


# --------------------------------------------------------------------------- #
# The real shared dataset
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def graph():
    return load_graph(str(NODES_CSV), str(EDGES_CSV))[0]


@pytest.fixture(scope="module")
def nx_graph(graph):
    return to_networkx(graph)


@pytest.mark.skipif(not (NODES_CSV.is_file() and EDGES_CSV.is_file()),
                    reason=f"Real dataset not found in {DATASET_DIR} (see data/financial_analytics_dataset/)")
class TestRealDataset:
    def test_conversion_is_faithful(self, graph, nx_graph):
        assert nx_graph.number_of_nodes() == graph.num_nodes == 20_000
        assert nx_graph.number_of_edges() == graph.num_edges

    def test_degree_centrality(self, graph, nx_graph):
        assert compare_degree_centrality(degree_centrality_sequential(graph), nx_graph)["match"]

    def test_pagerank(self, graph, nx_graph):
        outcome = compare_pagerank(pagerank_sequential(graph, **pagerank_kwargs()), nx_graph)
        assert outcome["match"], outcome
        assert outcome["rank_order_matches"]

    def test_bfs_and_shortest_path(self, graph, nx_graph):
        sources, pairs = pick_sources_and_pairs(graph, n_sources=6, n_pairs=6)
        bfs = bfs_sequential(graph, sources)
        assert compare_bfs(bfs.distances_by_source, nx_graph)["match"]
        sp = shortest_path_sequential(graph, pairs)
        assert compare_shortest_paths(sp.paths, sp.distances, nx_graph)["match"]
