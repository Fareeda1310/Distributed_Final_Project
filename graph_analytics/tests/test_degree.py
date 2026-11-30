"""
Degree Centrality tests (Sequential / Multiprocessing / Dask).

Run from the project root::

    python -m pytest graph_analytics/tests/test_degree.py -v

How the expected values are obtained (nothing is compared with the code under test itself):

* closed forms - path, ring, star, complete and isolated graphs have degrees known by construction;
* an independent oracle - degrees are *counted from the edge list* (each edge adds 1 to both endpoints),
  never read from ``graph.adjacency``;
* the handshake lemma - sum of degrees == 2 * number of edges;
* the density identity - mean DC of a graph with density rho equals rho.

Multiprocessing tests spawn real worker pools and Dask tests use the shared 2-worker cluster
(``conftest.py``); both are kept to a handful of configurations because process start-up is slow on Windows.
"""

import math

import pytest

from graph_analytics import (
    build_graph_from_edges,
    degree_centrality_dask,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
    generate_synthetic_graph,
)
from graph_analytics._parallel_utils import make_ranges
from graph_analytics.graph_builder import (
    complete_graph,
    edge_list,
    isolated_graph,
    path_graph,
    ring_graph,
    star_graph,
)

TOL = 1e-12


def counted_degrees(graph):
    """Independent oracle: degree of every node counted from the undirected edge list."""
    deg = {v: 0 for v in graph.node_ids}
    for u, v, _ in edge_list(graph):
        deg[u] += 1
        deg[v] += 1
    return deg


def normalised(deg, n):
    return {v: (d / (n - 1) if n > 1 else 0.0) for v, d in deg.items()}


# --------------------------------------------------------------------------- #
# Mathematical correctness (sequential is the unit under test)
# --------------------------------------------------------------------------- #

class TestFormula:
    def test_path_graph_closed_form(self):
        r = degree_centrality_sequential(path_graph(5))
        assert r.degree == {0: 1, 1: 2, 2: 2, 3: 2, 4: 1}
        assert r.centrality == {0: 0.25, 1: 0.5, 2: 0.5, 3: 0.5, 4: 0.25}

    def test_star_hub_has_centrality_one(self):
        r = degree_centrality_sequential(star_graph(6))
        assert r.centrality[0] == 1.0
        assert all(r.centrality[i] == pytest.approx(1 / 6) for i in range(1, 7))

    def test_ring_every_node_has_degree_two(self):
        r = degree_centrality_sequential(ring_graph(9))
        assert set(r.degree.values()) == {2}
        assert all(c == pytest.approx(2 / 8) for c in r.centrality.values())

    def test_complete_graph_everyone_is_one(self):
        r = degree_centrality_sequential(complete_graph(7))
        assert set(r.degree.values()) == {6}
        assert set(r.centrality.values()) == {1.0}

    def test_isolated_nodes_are_zero(self):
        r = degree_centrality_sequential(isolated_graph(4))
        assert set(r.degree.values()) == {0} and set(r.centrality.values()) == {0.0}

    @pytest.mark.parametrize("structure", ["random", "power_law", "community"])
    @pytest.mark.parametrize("avg_degree", [0.0, 1.0, 6.0, 20.0])
    def test_matches_independent_edge_count_oracle(self, structure, avg_degree):
        g = generate_synthetic_graph(300, avg_degree=avg_degree, seed=11, structure=structure, isolated_fraction=0.1)
        r = degree_centrality_sequential(g)
        expected = counted_degrees(g)
        assert r.degree == expected
        assert r.centrality == normalised(expected, g.num_nodes)

    @pytest.mark.parametrize("density", [0.0, 0.01, 0.1, 0.5, 1.0])
    def test_mean_centrality_equals_density(self, density):
        g = generate_synthetic_graph(60, density=density, seed=2)
        r = degree_centrality_sequential(g)
        assert sum(r.centrality.values()) / g.num_nodes == pytest.approx(g.num_edges / (60 * 59 / 2), abs=TOL)
        assert sum(r.centrality.values()) / g.num_nodes == pytest.approx(density, abs=0.5 / (60 * 59 / 2))

    @pytest.mark.parametrize("structure", ["random", "power_law", "community"])
    def test_handshake_lemma_and_range(self, structure):
        g = generate_synthetic_graph(500, 1500, seed=5, structure=structure)
        r = degree_centrality_sequential(g)
        assert sum(r.degree.values()) == 2 * g.num_edges
        assert all(0.0 <= c <= 1.0 for c in r.centrality.values())

    def test_power_law_has_much_larger_hub_than_random(self):
        rnd = max(degree_centrality_sequential(generate_synthetic_graph(2000, 8000, seed=1)).degree.values())
        pl = max(degree_centrality_sequential(
            generate_synthetic_graph(2000, 8000, seed=1, structure="power_law")).degree.values())
        assert pl > 3 * rnd

    def test_top_k_is_sorted_and_stable_in_size(self):
        r = degree_centrality_sequential(star_graph(5))
        top = r.top(3)
        assert top[0] == (0, 1.0) and len(top) == 3
        assert [c for _, c in top] == sorted((c for _, c in top), reverse=True)


# --------------------------------------------------------------------------- #
# Edge cases
# --------------------------------------------------------------------------- #

class TestEdgeCases:
    def test_empty_graph(self):
        r = degree_centrality_sequential(build_graph_from_edges([], []))
        assert r.degree == {} and r.centrality == {} and r.num_nodes == 0

    def test_single_node_is_defined_as_zero_not_division_by_zero(self):
        r = degree_centrality_sequential(build_graph_from_edges([42], []))
        assert r.degree == {42: 0} and r.centrality == {42: 0.0}

    def test_disconnected_graph_degree_is_local(self):
        # triangle + separate edge + isolated node
        g = build_graph_from_edges(list(range(6)), [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1)])
        r = degree_centrality_sequential(g)
        assert r.degree == {0: 2, 1: 2, 2: 2, 3: 1, 4: 1, 5: 0}
        assert r.centrality[0] == pytest.approx(2 / 5)

    def test_string_and_sparse_integer_ids(self):
        g = build_graph_from_edges(["x", "y", "z"], [("x", "y", 1)])
        assert degree_centrality_sequential(g).degree == {"x": 1, "y": 1, "z": 0}
        g = build_graph_from_edges([10, 500, 7], [(10, 7, 1), (500, 7, 1)])
        assert degree_centrality_sequential(g).degree == {10: 1, 500: 1, 7: 2}

    def test_input_graph_is_not_modified(self):
        g = generate_synthetic_graph(50, 100, seed=1)
        before = {k: list(v) for k, v in g.adjacency.items()}
        degree_centrality_sequential(g)
        assert g.adjacency == before


# --------------------------------------------------------------------------- #
# Chunk boundaries (no worker processes needed: tests the partitioning itself)
# --------------------------------------------------------------------------- #

class TestChunkBoundaries:
    @pytest.mark.parametrize("n", [0, 1, 2, 7, 37, 100, 1001])
    @pytest.mark.parametrize("processes", [1, 2, 3, 6, 8])
    @pytest.mark.parametrize("chunk", [None, 1, 2, 5, 36, 37, 38, 500, 10_000])
    def test_ranges_cover_every_index_exactly_once(self, n, processes, chunk):
        ranges = make_ranges(n, processes, chunk)
        covered = [i for s, e in ranges for i in range(s, e)]
        assert covered == list(range(n))                       # nothing missing, nothing duplicated, in order
        assert all(s < e for s, e in ranges)                    # no empty chunk
        if chunk is not None:
            assert all(e - s == chunk for s, e in ranges[:-1])  # fixed size, only the last may be shorter
        elif n:
            assert len(ranges) <= processes                     # default: at most one chunk per process


# --------------------------------------------------------------------------- #
# Sequential == Multiprocessing == Dask
# --------------------------------------------------------------------------- #

GRAPH_CASES = {
    "empty": lambda: build_graph_from_edges([], []),
    "single": lambda: build_graph_from_edges([1], []),
    "disconnected_with_isolated": lambda: generate_synthetic_graph(37, 30, seed=3, isolated_fraction=0.3),
    "sparse_random": lambda: generate_synthetic_graph(37, 40, seed=4),
    "dense_random": lambda: generate_synthetic_graph(37, density=0.6, seed=5),
    "power_law": lambda: generate_synthetic_graph(37, 90, seed=6, structure="power_law"),
}


def assert_same_degrees(a, b):
    assert list(a.degree) == list(b.degree)            # same nodes, same order: none missing, none duplicated
    assert a.degree == b.degree
    assert max((abs(a.centrality[k] - b.centrality[k]) for k in a.centrality), default=0.0) <= TOL


class TestMultiprocessingEquivalence:
    @pytest.mark.parametrize("name", list(GRAPH_CASES))
    def test_graph_cases(self, name):
        g = GRAPH_CASES[name]()
        assert_same_degrees(degree_centrality_sequential(g), degree_centrality_multiprocessing(g, 2))

    @pytest.mark.parametrize("chunk", [1, 5, 36, 37, 38, 1000, None])
    def test_chunk_sizes(self, chunk):
        g = GRAPH_CASES["sparse_random"]()                    # 37 nodes: chunk sizes straddle n-1, n, n+1
        r = degree_centrality_multiprocessing(g, 2, chunk)
        assert_same_degrees(degree_centrality_sequential(g), r)
        assert r.num_chunks == len(make_ranges(37, 2, chunk))

    @pytest.mark.parametrize("processes", [1, 2, 3])
    def test_worker_counts(self, processes):
        g = GRAPH_CASES["power_law"]()
        r = degree_centrality_multiprocessing(g, processes)
        assert_same_degrees(degree_centrality_sequential(g), r)
        assert r.num_processes == processes

    def test_more_processes_than_nodes(self):
        g = build_graph_from_edges([1, 2, 3], [(1, 2, 1)])
        assert_same_degrees(degree_centrality_sequential(g), degree_centrality_multiprocessing(g, 6))


class TestDaskEquivalence:
    @pytest.mark.parametrize("name", list(GRAPH_CASES))
    def test_graph_cases(self, shared_dask_client, name):
        g = GRAPH_CASES[name]()
        assert_same_degrees(degree_centrality_sequential(g), degree_centrality_dask(g, client=shared_dask_client))

    @pytest.mark.parametrize("chunk", [1, 5, 36, 37, 38, 1000, None])
    def test_chunk_sizes(self, shared_dask_client, chunk):
        g = GRAPH_CASES["sparse_random"]()
        r = degree_centrality_dask(g, client=shared_dask_client, chunk_size=chunk)
        assert_same_degrees(degree_centrality_sequential(g), r)
        assert r.mode == "dask" and r.num_processes == 2

    def test_all_three_modes_agree(self, shared_dask_client):
        g = generate_synthetic_graph(500, 1800, seed=9, structure="community", isolated_fraction=0.05)
        seq = degree_centrality_sequential(g)
        assert_same_degrees(seq, degree_centrality_multiprocessing(g, 2, chunk_size=64))
        assert_same_degrees(seq, degree_centrality_dask(g, client=shared_dask_client, chunk_size=64))


# --------------------------------------------------------------------------- #
# Invalid input -> meaningful errors
# --------------------------------------------------------------------------- #

class TestInvalidInput:
    @pytest.mark.parametrize("fn", [
        degree_centrality_sequential,
        lambda g: degree_centrality_multiprocessing(g, 2),
        degree_centrality_dask,
    ])
    @pytest.mark.parametrize("bad", [None, 5, "graph", {1: [2]}, [1, 2]])
    def test_graph_must_be_graphdata(self, fn, bad):
        with pytest.raises(TypeError, match="GraphData"):
            fn(bad)

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (-3, ValueError), (2.5, TypeError),
                                          (True, TypeError), ("2", TypeError), (None, TypeError)])
    def test_bad_process_count(self, bad, exc):
        with pytest.raises(exc, match="num_processes"):
            degree_centrality_multiprocessing(isolated_graph(3), num_processes=bad)

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)])
    def test_bad_chunk_size(self, bad, exc):
        with pytest.raises(exc, match="chunk_size"):
            degree_centrality_multiprocessing(isolated_graph(3), 2, chunk_size=bad)
        with pytest.raises(exc, match="chunk_size"):
            degree_centrality_dask(isolated_graph(3), chunk_size=bad)

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (2.0, TypeError), (False, TypeError)])
    def test_bad_dask_worker_count(self, bad, exc):
        with pytest.raises(exc, match="n_workers"):
            degree_centrality_dask(isolated_graph(3), n_workers=bad)

    def test_validation_runs_even_for_empty_graph(self):
        with pytest.raises(ValueError):
            degree_centrality_multiprocessing(build_graph_from_edges([], []), num_processes=0)