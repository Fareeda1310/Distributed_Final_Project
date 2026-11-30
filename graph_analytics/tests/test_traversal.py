"""
Tests for Member 2's Graph Traversal Engine:
- generate_graph (sizes, densities, reproducibility, validation)
- BFS & Shortest Path (sequential, multiprocessing, Dask)
- 3-way result equivalence and performance adapter integration
"""

import pytest

from graph_analytics import (
    BFSResult,
    ShortestPathResult,
    bfs_dask,
    bfs_multiprocessing,
    bfs_sequential,
    bfs_single_source,
    build_graph_from_edges,
    generate_graph,
    shortest_path_dask,
    shortest_path_multiprocessing,
    shortest_path_sequential,
    shortest_path_single_pair,
)
from performance import analysis, record_from_graph_result


def test_generate_graph_sizes_and_densities():
    g_empty = generate_graph(0, density=0.0, seed=1)
    assert g_empty.num_nodes == 0
    assert g_empty.num_edges == 0

    g_sparse = generate_graph(20, density=0.0, seed=1)
    assert g_sparse.num_nodes == 20
    assert g_sparse.num_edges == 0

    g_mid = generate_graph(20, density=0.3, seed=1)
    assert g_mid.num_nodes == 20
    assert g_mid.num_edges == int(0.3 * (20 * 19 // 2))

    g_dense = generate_graph(10, density=0.8, seed=1)
    assert g_dense.num_nodes == 10
    assert g_dense.num_edges == int(0.8 * (10 * 9 // 2))

    g_complete = generate_graph(10, density=1.0, seed=1)
    assert g_complete.num_nodes == 10
    assert g_complete.num_edges == 45


def test_generate_graph_seed_reproducibility():
    g1 = generate_graph(30, density=0.25, seed=42)
    g2 = generate_graph(30, density=0.25, seed=42)
    assert g1.node_ids == g2.node_ids
    assert g1.adjacency == g2.adjacency


def test_generate_graph_invalid_inputs():
    with pytest.raises(ValueError):
        generate_graph(-1, density=0.2)
    with pytest.raises(ValueError):
        generate_graph(10, density=-0.1)
    with pytest.raises(ValueError):
        generate_graph(10, density=1.5)


def test_bfs_and_shortest_path_deterministic():
    g = build_graph_from_edges(
        [1, 2, 3, 4, 5],
        [(1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0)],
    )
    dists = bfs_single_source(g, 1)
    assert dists == {1: 0, 2: 1, 3: 2, 4: 3}
    assert 5 not in dists

    assert shortest_path_single_pair(g, 1, 4) == [1, 2, 3, 4]
    assert shortest_path_single_pair(g, 2, 2) == [2]
    assert shortest_path_single_pair(g, 1, 5) == []

    with pytest.raises(KeyError):
        bfs_single_source(g, 999)
    with pytest.raises(KeyError):
        shortest_path_single_pair(g, 1, 999)


def test_bfs_three_way_equivalence(client):
    g = generate_graph(40, density=0.25, seed=42)
    sources = [1, 3, 5, 7, 10, 15, 20, 25]

    r_seq = bfs_sequential(g, sources)
    r_mp = bfs_multiprocessing(g, sources, num_processes=2, chunk_size=3)
    r_dask = bfs_dask(g, sources, client=client, chunk_size=3)

    assert isinstance(r_seq, BFSResult)
    assert r_seq.mode == "sequential"
    assert r_mp.mode == "multiprocessing"
    assert r_dask.mode == "distributed"

    assert r_seq.distances_by_source == r_mp.distances_by_source == r_dask.distances_by_source
    assert r_seq.visited_counts == r_mp.visited_counts == r_dask.visited_counts


def test_shortest_path_three_way_equivalence(client):
    g = generate_graph(40, density=0.25, seed=42)
    pairs = [(1, 10), (2, 20), (3, 30), (4, 40), (5, 5), (12, 35)]

    r_seq = shortest_path_sequential(g, pairs)
    r_mp = shortest_path_multiprocessing(g, pairs, num_processes=2, chunk_size=2)
    r_dask = shortest_path_dask(g, pairs, client=client, chunk_size=2)

    assert isinstance(r_seq, ShortestPathResult)
    assert r_seq.mode == "sequential"
    assert r_mp.mode == "multiprocessing"
    assert r_dask.mode == "distributed"

    assert r_seq.paths == r_mp.paths == r_dask.paths
    assert r_seq.distances == r_mp.distances == r_dask.distances


def test_empty_sources_and_pairs(client):
    g = generate_graph(10, density=0.2, seed=7)

    for res in (
        bfs_sequential(g, []),
        bfs_multiprocessing(g, [], num_processes=2),
        bfs_dask(g, [], client=client),
    ):
        assert res.num_sources == 0
        assert res.distances_by_source == {}

    for res in (
        shortest_path_sequential(g, []),
        shortest_path_multiprocessing(g, [], num_processes=2),
        shortest_path_dask(g, [], client=client),
    ):
        assert res.num_pairs == 0
        assert res.paths == {}


def test_performance_adapter_integration(client):
    g = generate_graph(30, density=0.2, seed=42)
    sources = list(range(1, 11))

    r_seq = bfs_sequential(g, sources)
    r_mp = bfs_multiprocessing(g, sources, num_processes=2)
    r_dask = bfs_dask(g, sources, client=client)

    records = [
        record_from_graph_result(r_seq, data_size=g.num_nodes, engine="graph_traversal"),
        record_from_graph_result(r_mp, data_size=g.num_nodes, engine="graph_traversal"),
        record_from_graph_result(r_dask, data_size=g.num_nodes, engine="graph_traversal"),
    ]
    df = analysis.build_comparison(records)
    assert len(df) == 3
    assert set(df["mode"]) == {"sequential", "multiprocessing", "distributed"}
