"""
Tests for Member 2's Graph Traversal Engine:
- generate_graph (sizes, densities, reproducibility, type/value validation)
- BFS & Shortest Path (sequential, multiprocessing, Dask)
- Independent reference oracle verification, edge cases, and invalid input handling
- Overhead instrumentation, warm-pool reuse, real dataset check, and ExperimentManager integration
"""

from collections import deque
from pathlib import Path

import pytest

from experiment_manager import ExperimentConfig, ExperimentManager
from graph_analytics import (
    BFSResult,
    ShortestPathResult,
    bfs_dask,
    bfs_multiprocessing,
    bfs_sequential,
    bfs_single_source,
    build_graph_from_edges,
    generate_graph,
    load_graph,
    shortest_path_dask,
    shortest_path_multiprocessing,
    shortest_path_sequential,
    shortest_path_single_pair,
)
from graph_analytics._parallel_utils import managed_pool
from graph_analytics.traversal import _init_worker
from performance import analysis, record_from_graph_result


# --------------------------------------------------------------------------- #
# Independent minimal reference oracle (no external graph library required)
# --------------------------------------------------------------------------- #

def _reference_bfs(graph, source):
    dist = {source: 0}
    q = deque([source])
    while q:
        u = q.popleft()
        for v in graph.adjacency[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _assert_valid_shortest_path(graph, source, target, path, ref_dists):
    if target not in ref_dists:
        assert path == []
        return
    expected_hops = ref_dists[target]
    assert len(path) - 1 == expected_hops
    assert path[0] == source
    assert path[-1] == target
    for a, b in zip(path, path[1:]):
        assert b in graph.adjacency[a]


# --------------------------------------------------------------------------- #
# generate_graph tests
# --------------------------------------------------------------------------- #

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
    for density in (0.25, 0.8):
        g1 = generate_graph(30, density=density, seed=42)
        g2 = generate_graph(30, density=density, seed=42)
        assert g1.node_ids == g2.node_ids
        assert g1.adjacency == g2.adjacency


def test_generate_graph_invalid_inputs():
    with pytest.raises(ValueError):
        generate_graph(-1, density=0.2)
    with pytest.raises(ValueError):
        generate_graph(10, density=-0.1)
    with pytest.raises(ValueError):
        generate_graph(10, density=1.5)
    with pytest.raises(TypeError):
        generate_graph(True, density=0.2)
    with pytest.raises(TypeError):
        generate_graph(10.5, density=0.2)
    with pytest.raises(TypeError):
        generate_graph(10, density=True)
    with pytest.raises(TypeError):
        generate_graph(10, density="0.2")


# --------------------------------------------------------------------------- #
# Core correctness & independent oracle equivalence
# --------------------------------------------------------------------------- #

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

    with pytest.raises(KeyError, match="999"):
        bfs_single_source(g, 999)
    with pytest.raises(KeyError, match="999"):
        shortest_path_single_pair(g, 1, 999)


def test_bfs_three_way_equivalence(shared_dask_client):
    g = generate_graph(40, density=0.25, seed=42)
    sources = [1, 3, 5, 7, 10, 15, 20, 25]

    r_seq = bfs_sequential(g, sources)
    r_mp = bfs_multiprocessing(g, sources, num_processes=2, chunk_size=3)
    r_dask = bfs_dask(g, sources, client=shared_dask_client, chunk_size=3)

    assert isinstance(r_seq, BFSResult)
    assert r_seq.mode == "sequential"
    assert r_mp.mode == "multiprocessing"
    assert r_dask.mode == "distributed"

    assert r_seq.distances_by_source == r_mp.distances_by_source == r_dask.distances_by_source
    assert r_seq.visited_counts == r_mp.visited_counts == r_dask.visited_counts


def test_shortest_path_three_way_equivalence(shared_dask_client):
    g = generate_graph(40, density=0.25, seed=42)
    pairs = [(1, 10), (2, 20), (3, 30), (4, 40), (5, 5), (12, 35)]

    r_seq = shortest_path_sequential(g, pairs)
    r_mp = shortest_path_multiprocessing(g, pairs, num_processes=2, chunk_size=2)
    r_dask = shortest_path_dask(g, pairs, client=shared_dask_client, chunk_size=2)

    assert isinstance(r_seq, ShortestPathResult)
    assert r_seq.mode == "sequential"
    assert r_mp.mode == "multiprocessing"
    assert r_dask.mode == "distributed"

    assert r_seq.paths == r_mp.paths == r_dask.paths
    assert r_seq.distances == r_mp.distances == r_dask.distances


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_reference_oracle_across_modes(shared_dask_client, seed):
    # Sparse low-density graph naturally includes disconnected nodes/components
    g = generate_graph(35, density=0.06, seed=seed)
    sources = [1, 5, 10, 20, 35]
    pairs = [(1, 10), (5, 20), (10, 35), (2, 2), (3, 30), (7, 25)]

    bfs_seq = bfs_sequential(g, sources)
    bfs_mp = bfs_multiprocessing(g, sources, num_processes=2)
    bfs_dk = bfs_dask(g, sources, client=shared_dask_client)
    assert bfs_seq.distances_by_source == bfs_mp.distances_by_source == bfs_dk.distances_by_source

    ref_by_src = {s: _reference_bfs(g, s) for s in sources}
    assert bfs_seq.distances_by_source == ref_by_src

    sp_seq = shortest_path_sequential(g, pairs)
    sp_mp = shortest_path_multiprocessing(g, pairs, num_processes=2)
    sp_dk = shortest_path_dask(g, pairs, client=shared_dask_client)
    assert sp_seq.distances == sp_mp.distances == sp_dk.distances

    for src, dst in pairs:
        ref = _reference_bfs(g, src)
        expected_dist = ref[dst] if dst in ref else -1
        for res in (sp_seq, sp_mp, sp_dk):
            assert res.distances[(src, dst)] == expected_dist
            _assert_valid_shortest_path(g, src, dst, res.paths[(src, dst)], ref)


# --------------------------------------------------------------------------- #
# Edge cases, unreachable nodes, unknown nodes, duplicates, string IDs
# --------------------------------------------------------------------------- #

def test_unreachable_and_disconnected_all_modes(shared_dask_client):
    g = build_graph_from_edges(
        [1, 2, 3, 4, 5, 6],
        [(1, 2, 1.0), (2, 3, 1.0), (4, 5, 1.0)],
    )
    sources = [1, 4, 6]
    pairs = [(1, 4), (1, 6), (4, 6), (1, 3), (4, 5)]

    b_seq = bfs_sequential(g, sources)
    b_mp = bfs_multiprocessing(g, sources, num_processes=2)
    b_dk = bfs_dask(g, sources, client=shared_dask_client)
    assert b_seq.distances_by_source == b_mp.distances_by_source == b_dk.distances_by_source
    assert b_seq.visited_counts == {1: 3, 4: 2, 6: 1}

    s_seq = shortest_path_sequential(g, pairs)
    s_mp = shortest_path_multiprocessing(g, pairs, num_processes=2)
    s_dk = shortest_path_dask(g, pairs, client=shared_dask_client)
    assert s_seq.paths == s_mp.paths == s_dk.paths
    assert s_seq.distances == s_mp.distances == s_dk.distances
    for unreachable in ((1, 4), (1, 6), (4, 6)):
        assert s_seq.paths[unreachable] == []
        assert s_seq.distances[unreachable] == -1


def test_unknown_node_raises_clear_keyerror_all_modes(shared_dask_client):
    g = generate_graph(10, density=0.3, seed=1)

    for fn in (
        lambda: bfs_single_source(g, 999),
        lambda: bfs_sequential(g, [1, 999]),
        lambda: bfs_multiprocessing(g, [1, 999], num_processes=2),
        lambda: bfs_dask(g, [1, 999], client=shared_dask_client),
        lambda: shortest_path_single_pair(g, 999, 1),
        lambda: shortest_path_single_pair(g, 1, 999),
        lambda: shortest_path_sequential(g, [(1, 999)]),
        lambda: shortest_path_multiprocessing(g, [(1, 999)], num_processes=2),
        lambda: shortest_path_dask(g, [(1, 999)], client=shared_dask_client),
    ):
        with pytest.raises(KeyError) as info:
            fn()
        msg = str(info.value)
        assert "999" in msg
        assert "Add a Source" not in msg


@pytest.mark.parametrize("bad_graph", [None, {1: [2]}, 42, "bad"])
def test_require_graph_validation_on_all_public_functions(bad_graph):
    with pytest.raises(TypeError, match="GraphData"):
        bfs_single_source(bad_graph, 1)
    with pytest.raises(TypeError, match="GraphData"):
        shortest_path_single_pair(bad_graph, 1, 2)
    with pytest.raises(TypeError, match="GraphData"):
        bfs_sequential(bad_graph, [1])
    with pytest.raises(TypeError, match="GraphData"):
        bfs_multiprocessing(bad_graph, [1], num_processes=2)
    with pytest.raises(TypeError, match="GraphData"):
        bfs_dask(bad_graph, [1], n_workers=2)
    with pytest.raises(TypeError, match="GraphData"):
        shortest_path_sequential(bad_graph, [(1, 2)])
    with pytest.raises(TypeError, match="GraphData"):
        shortest_path_multiprocessing(bad_graph, [(1, 2)], num_processes=2)
    with pytest.raises(TypeError, match="GraphData"):
        shortest_path_dask(bad_graph, [(1, 2)], n_workers=2)


@pytest.mark.parametrize("bad_val, exc", [
    (0, ValueError),
    (-1, ValueError),
    (True, TypeError),
    (1.5, TypeError),
])
def test_invalid_parallel_params(bad_val, exc):
    g = generate_graph(6, density=0.3, seed=1)
    with pytest.raises(exc):
        bfs_multiprocessing(g, [1], num_processes=bad_val)
    with pytest.raises(exc):
        shortest_path_multiprocessing(g, [(1, 2)], num_processes=bad_val)
    with pytest.raises(exc):
        bfs_multiprocessing(g, [1], num_processes=2, chunk_size=bad_val)
    with pytest.raises(exc):
        shortest_path_multiprocessing(g, [(1, 2)], num_processes=2, chunk_size=bad_val)
    with pytest.raises(exc):
        bfs_dask(g, [1], n_workers=bad_val)
    with pytest.raises(exc):
        shortest_path_dask(g, [(1, 2)], n_workers=bad_val)
    with pytest.raises(exc):
        bfs_dask(g, [1], n_workers=2, chunk_size=bad_val)
    with pytest.raises(exc):
        shortest_path_dask(g, [(1, 2)], n_workers=2, chunk_size=bad_val)


def test_bfs_sources_none_all_modes(shared_dask_client):
    g = generate_graph(12, density=0.3, seed=9)
    r_seq = bfs_sequential(g)
    r_mp = bfs_multiprocessing(g, num_processes=2)
    r_dk = bfs_dask(g, client=shared_dask_client)

    assert r_seq.num_sources == r_mp.num_sources == r_dk.num_sources == 12
    assert r_seq.distances_by_source == r_mp.distances_by_source == r_dk.distances_by_source


@pytest.mark.parametrize("chunk_size", [1, 100])
def test_edge_chunk_sizes_mp_and_dask(shared_dask_client, chunk_size):
    g = generate_graph(15, density=0.25, seed=3)
    sources = [1, 3, 5, 7, 9]
    pairs = [(1, 5), (2, 8), (3, 12), (4, 15)]

    b_seq = bfs_sequential(g, sources)
    b_mp = bfs_multiprocessing(g, sources, num_processes=2, chunk_size=chunk_size)
    b_dk = bfs_dask(g, sources, client=shared_dask_client, chunk_size=chunk_size)
    assert b_seq.distances_by_source == b_mp.distances_by_source == b_dk.distances_by_source

    s_seq = shortest_path_sequential(g, pairs)
    s_mp = shortest_path_multiprocessing(g, pairs, num_processes=2, chunk_size=chunk_size)
    s_dk = shortest_path_dask(g, pairs, client=shared_dask_client, chunk_size=chunk_size)
    assert s_seq.paths == s_mp.paths == s_dk.paths


def test_duplicate_sources_and_pairs_deduplicated(shared_dask_client):
    g = generate_graph(15, density=0.3, seed=5)
    sources = [1, 1, 2, 1]
    pairs = [(1, 2), (1, 2), (2, 3)]

    b_seq = bfs_sequential(g, sources)
    b_mp = bfs_multiprocessing(g, sources, num_processes=2)
    b_dk = bfs_dask(g, sources, client=shared_dask_client)
    for res in (b_seq, b_mp, b_dk):
        assert res.num_sources == 2
        assert len(res.distances_by_source) == 2
        assert len(res.visited_counts) == 2
    assert b_seq.distances_by_source == b_mp.distances_by_source == b_dk.distances_by_source

    s_seq = shortest_path_sequential(g, pairs)
    s_mp = shortest_path_multiprocessing(g, pairs, num_processes=2)
    s_dk = shortest_path_dask(g, pairs, client=shared_dask_client)
    for res in (s_seq, s_mp, s_dk):
        assert res.num_pairs == 2
        assert len(res.paths) == 2
        assert len(res.distances) == 2
    assert s_seq.paths == s_mp.paths == s_dk.paths


def test_string_node_ids_and_empty_graph(shared_dask_client):
    g_str = build_graph_from_edges(
        ["alice", "bob", "carol", "dave"],
        [("alice", "bob", 1.0), ("bob", "carol", 1.0)],
    )
    b_seq = bfs_sequential(g_str, ["alice", "dave"])
    b_mp = bfs_multiprocessing(g_str, ["alice", "dave"], num_processes=2)
    b_dk = bfs_dask(g_str, ["alice", "dave"], client=shared_dask_client)
    assert b_seq.distances_by_source == b_mp.distances_by_source == b_dk.distances_by_source
    assert b_seq.distances_by_source["alice"] == {"alice": 0, "bob": 1, "carol": 2}
    assert b_seq.distances_by_source["dave"] == {"dave": 0}

    s_seq = shortest_path_sequential(g_str, [("alice", "carol"), ("alice", "dave")])
    s_mp = shortest_path_multiprocessing(g_str, [("alice", "carol"), ("alice", "dave")], num_processes=2)
    s_dk = shortest_path_dask(g_str, [("alice", "carol"), ("alice", "dave")], client=shared_dask_client)
    assert s_seq.paths == s_mp.paths == s_dk.paths
    assert s_seq.paths[("alice", "carol")] == ["alice", "bob", "carol"]
    assert s_seq.paths[("alice", "dave")] == []

    g_empty = build_graph_from_edges([], [])
    for res in (
        bfs_sequential(g_empty),
        bfs_multiprocessing(g_empty, num_processes=2),
        bfs_dask(g_empty, client=shared_dask_client),
    ):
        assert res.num_nodes == 0
        assert res.num_sources == 0
        assert res.distances_by_source == {}


def test_empty_sources_and_pairs(shared_dask_client):
    g = generate_graph(10, density=0.2, seed=7)

    for res in (
        bfs_sequential(g, []),
        bfs_multiprocessing(g, [], num_processes=2),
        bfs_dask(g, [], client=shared_dask_client),
    ):
        assert res.num_sources == 0
        assert res.distances_by_source == {}

    for res in (
        shortest_path_sequential(g, []),
        shortest_path_multiprocessing(g, [], num_processes=2),
        shortest_path_dask(g, [], client=shared_dask_client),
    ):
        assert res.num_pairs == 0
        assert res.paths == {}


# --------------------------------------------------------------------------- #
# Overhead, warm pool, real dataset, performance adapter & ExperimentManager
# --------------------------------------------------------------------------- #

def test_overhead_and_measure_overhead_mp_and_dask(shared_dask_client):
    g = generate_graph(30, density=0.25, seed=42)
    sources = list(range(1, 13))
    pairs = [(1, 15), (2, 20), (3, 25), (4, 30)]

    results = [
        bfs_multiprocessing(g, sources, num_processes=2, measure_overhead=True),
        shortest_path_multiprocessing(g, pairs, num_processes=2, measure_overhead=True),
        bfs_dask(g, sources, client=shared_dask_client, measure_overhead=True),
        shortest_path_dask(g, pairs, client=shared_dask_client, measure_overhead=True),
    ]
    required_measured = {
        "parent_prep_seconds",
        "dispatch_wall_seconds",
        "merge_seconds",
        "worker_compute_seconds_sum",
        "worker_compute_seconds_max_task",
        "graph_payload_bytes",
        "task_payload_bytes_total",
        "result_payload_bytes_total",
    }
    required_estimated = {
        "first_dispatch_non_compute_seconds",
        "communication_overhead_seconds",
        "worker_utilization",
        "total_wall_seconds",
        "exec_only_seconds",
    }
    for res in results:
        measured = res.overhead["measured"]
        estimated = res.overhead["estimated"]
        assert required_measured <= set(measured.keys())
        assert required_estimated <= set(estimated.keys())
        assert measured["graph_payload_bytes"] > 0
        assert measured["task_payload_bytes_total"] > 0
        assert measured["result_payload_bytes_total"] > 0
        assert 0.0 <= estimated["worker_utilization"] <= 1.0
        assert estimated["total_wall_seconds"] >= estimated["exec_only_seconds"] >= 0.0


def test_warm_pool_multiprocessing_reuse():
    g = generate_graph(25, density=0.25, seed=13)
    sources = [1, 4, 8, 12, 16, 20]
    pairs = [(1, 12), (4, 16), (8, 20), (2, 24)]

    expected_bfs = bfs_sequential(g, sources)
    expected_sp = shortest_path_sequential(g, pairs)

    with managed_pool(2, initializer=_init_worker, initargs=(g,)) as pool:
        r_bfs = bfs_multiprocessing(g, sources, num_processes=2, pool=pool)
        r_sp = shortest_path_multiprocessing(g, pairs, num_processes=2, pool=pool)
        # Verify caller-owned pool is still alive and usable after both calls
        r_bfs_again = bfs_multiprocessing(g, sources[:2], num_processes=2, pool=pool)

    assert r_bfs.distances_by_source == expected_bfs.distances_by_source
    assert r_sp.paths == expected_sp.paths
    assert r_bfs_again.num_sources == 2
    assert "pool_create_seconds" not in r_bfs.overhead["measured"]


def test_real_dataset_sample_if_present():
    data_root = Path(__file__).resolve().parents[2] / "data"
    candidates = [data_root / "financial_analytics_dataset", data_root]
    nodes_path = edges_path = None
    for d in candidates:
        if (d / "network_nodes.csv").exists() and (d / "network_edges.csv").exists():
            nodes_path, edges_path = d / "network_nodes.csv", d / "network_edges.csv"
            break
    if nodes_path is None:
        pytest.skip("network_nodes.csv or network_edges.csv not present")

    graph, _ = load_graph(nodes_path, edges_path)
    sample_nodes = list(graph.node_ids[:6])
    pairs = [(sample_nodes[i], sample_nodes[(i + 1) % len(sample_nodes)]) for i in range(len(sample_nodes))]

    b_seq = bfs_sequential(graph, sample_nodes)
    b_mp = bfs_multiprocessing(graph, sample_nodes, num_processes=2)
    assert b_seq.distances_by_source == b_mp.distances_by_source

    s_seq = shortest_path_sequential(graph, pairs)
    s_mp = shortest_path_multiprocessing(graph, pairs, num_processes=2)
    assert s_seq.paths == s_mp.paths
    assert s_seq.distances == s_mp.distances


def test_performance_adapter_integration(shared_dask_client):
    g = generate_graph(30, density=0.2, seed=42)
    sources = list(range(1, 11))

    r_seq = bfs_sequential(g, sources)
    r_mp = bfs_multiprocessing(g, sources, num_processes=2)
    r_dask = bfs_dask(g, sources, client=shared_dask_client)

    records = [
        record_from_graph_result(r_seq, data_size=g.num_nodes, engine="graph_traversal"),
        record_from_graph_result(r_mp, data_size=g.num_nodes, engine="graph_traversal"),
        record_from_graph_result(r_dask, data_size=g.num_nodes, engine="graph_traversal"),
    ]
    df = analysis.build_comparison(records)
    assert len(df) == 3
    assert set(df["mode"]) == {"sequential", "multiprocessing", "distributed"}


def test_experiment_manager_graph_traversal_integration(tmp_path):
    manager = ExperimentManager(str(tmp_path / "results"))
    for algorithm in ("bfs", "shortest_path"):
        for mode in ("sequential", "multiprocessing", "distributed"):
            exp = manager.run(
                ExperimentConfig(
                    engine="graph",
                    algorithm=algorithm,
                    mode=mode,
                    n_workers=1 if mode == "sequential" else 2,
                    data_size=80,
                    seed=42,
                    params={"n_sources": 10, "n_pairs": 10},
                )
            )
            assert exp["status"] == "completed"
            rec = exp["records"][0]
            assert rec["engine"] == f"graph_{algorithm}"
            assert rec["mode"] == mode
            assert rec["execution_time"] >= 0.0
