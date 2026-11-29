"""
Focused correctness tests for the Dask implementations of Degree Centrality and
PageRank (``graph_analytics/dask_analytics.py``).

Run from the project root::

    python -m pytest graph_analytics/tests/test_dask.py -v

Requirements: Dask + Member 5's ``distributed_infrastructure`` package (project
root). If either is missing, the tests that need a cluster are SKIPPED with an
explanatory message (never faked). Input-validation and empty-graph tests need
no cluster and always run.

One small local cluster (2 workers) is shared by all tests in this module -
starting worker processes is slow - and is created/closed with Member 5's
``create_cluster`` / ``close_cluster``.

The Dask results are compared with the existing Sequential implementation (the
reference) and, on the real dataset, also with Multiprocessing. PageRank uses the
same numeric kernel in every mode, so scores are expected to match to ~1e-12.
"""

import os
from pathlib import Path

import pytest

from graph_analytics import (
    build_graph_from_edges,
    degree_centrality_dask,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
    load_graph,
    pagerank_dask,
    pagerank_multiprocessing,
    pagerank_sequential,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("GRAPH_DATASET_DIR", PROJECT_ROOT / "data" / "financial_analytics_dataset"))
NODES_CSV = DATASET_DIR / "network_nodes.csv"
EDGES_CSV = DATASET_DIR / "network_edges.csv"

PR_TOL = 1e-12   # max |dask - sequential| allowed for PageRank scores
DC_TOL = 1e-12


# --------------------------------------------------------------------------- #
# Graphs
# --------------------------------------------------------------------------- #

def _graph(node_ids, pairs):
    return build_graph_from_edges(node_ids, [(u, v, 1.0) for u, v in pairs])


GRAPHS = {
    # path 1-2-3-4-5
    "path": _graph([1, 2, 3, 4, 5], [(1, 2), (2, 3), (3, 4), (4, 5)]),
    # hub 0 connected to 1..6
    "star": _graph(list(range(7)), [(0, i) for i in range(1, 7)]),
    # two components + two isolated (dangling) nodes
    "disconnected_with_isolated": _graph(
        list(range(10)), [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3), (3, 5)]),
    # a ring with a chord, string node ids
    "string_ids": _graph(["a", "b", "c", "d", "e", "f"],
                         [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f"), ("f", "a"), ("a", "d")]),
}


def _pseudo_random_graph(n=60, edges=150, seed=7):
    import random
    rng = random.Random(seed)
    pairs = set()
    while len(pairs) < edges:
        u, v = rng.sample(range(n), 2)
        pairs.add((min(u, v), max(u, v)))
    return _graph(list(range(n)), sorted(pairs))


GRAPHS["random_60"] = _pseudo_random_graph()


# --------------------------------------------------------------------------- #
# Fixtures (cluster is created with Member 5's utilities)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def dask_client():
    pytest.importorskip("dask.distributed", reason="Dask is not installed (pip install -r requirements.txt)")
    pytest.importorskip("psutil", reason="psutil is required by Member 5's infrastructure")
    infra = pytest.importorskip("distributed_infrastructure",
                                reason="Member 5's distributed_infrastructure package is not importable")
    cluster, client = infra.create_cluster(n_workers=2)
    try:
        yield client
    finally:
        infra.close_cluster(cluster, client)


@pytest.fixture(scope="module")
def real_graph():
    if not (NODES_CSV.is_file() and EDGES_CSV.is_file()):
        pytest.skip(f"real dataset not found in {DATASET_DIR}")
    graph, _ = load_graph(str(NODES_CSV), str(EDGES_CSV))
    return graph


def _max_diff(a, b):
    assert a.keys() == b.keys()
    return max((abs(a[k] - b[k]) for k in a), default=0.0)


# --------------------------------------------------------------------------- #
# Degree Centrality
# --------------------------------------------------------------------------- #

class TestDegreeCentralityDask:
    @pytest.mark.parametrize("name", sorted(GRAPHS))
    def test_matches_sequential(self, dask_client, name):
        g = GRAPHS[name]
        seq = degree_centrality_sequential(g)
        dsk = degree_centrality_dask(g, client=dask_client)
        assert dsk.degree == seq.degree                      # exact integer degrees
        assert _max_diff(dsk.centrality, seq.centrality) <= DC_TOL
        assert list(dsk.degree) == list(g.node_ids)          # node order preserved
        assert dsk.num_nodes == g.num_nodes
        assert dsk.mode == "dask"
        assert dsk.num_processes == 2                        # workers of the shared cluster

    def test_known_values(self, dask_client):
        r = degree_centrality_dask(GRAPHS["star"], client=dask_client)
        assert r.degree[0] == 6 and r.centrality[0] == pytest.approx(1.0)
        assert all(r.centrality[i] == pytest.approx(1 / 6) for i in range(1, 7))
        iso = degree_centrality_dask(GRAPHS["disconnected_with_isolated"], client=dask_client)
        assert iso.degree[7] == 0 and iso.centrality[7] == 0.0   # isolated node

    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 1000])
    def test_result_independent_of_chunking(self, dask_client, chunk_size):
        g = GRAPHS["random_60"]
        r = degree_centrality_dask(g, client=dask_client, chunk_size=chunk_size)
        assert r.degree == degree_centrality_sequential(g).degree
        assert r.num_chunks == -(-g.num_nodes // min(chunk_size, g.num_nodes))

    def test_overhead_report(self, dask_client):
        r = degree_centrality_dask(GRAPHS["random_60"], client=dask_client, measure_overhead=True)
        m = r.overhead["measured"]
        assert m["dispatch_wall_seconds"] >= 0 and m["worker_compute_seconds_sum"] >= 0
        assert m["task_payload_bytes_total"] > 0
        assert "cluster_create_seconds" not in m             # the caller's cluster, not ours

    def test_creates_and_closes_own_cluster(self):
        pytest.importorskip("dask.distributed", reason="Dask is not installed")
        pytest.importorskip("distributed_infrastructure", reason="Member 5's infrastructure not importable")
        g = GRAPHS["path"]
        r = degree_centrality_dask(g, n_workers=2)           # client=None -> Member 5's create_cluster
        assert r.degree == degree_centrality_sequential(g).degree
        assert r.num_processes == 2
        assert r.overhead["measured"]["cluster_create_seconds"] > 0
        assert "cluster_close_seconds" in r.overhead["measured"]

    def test_real_dataset_matches_sequential_and_multiprocessing(self, dask_client, real_graph):
        seq = degree_centrality_sequential(real_graph)
        dsk = degree_centrality_dask(real_graph, client=dask_client)
        mp = degree_centrality_multiprocessing(real_graph, num_processes=2)
        assert dsk.degree == seq.degree == mp.degree
        assert _max_diff(dsk.centrality, seq.centrality) <= DC_TOL


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #

class TestPageRankDask:
    @pytest.mark.parametrize("name", sorted(GRAPHS))
    def test_matches_sequential(self, dask_client, name):
        g = GRAPHS[name]
        seq = pagerank_sequential(g)
        dsk = pagerank_dask(g, client=dask_client)
        assert _max_diff(dsk.scores, seq.scores) <= PR_TOL
        assert dsk.iterations_run == seq.iterations_run
        assert dsk.converged == seq.converged
        assert dsk.mode == "dask"
        assert list(dsk.scores) == list(g.node_ids)
        assert dsk.validate() == {"finite_and_nonnegative": True, "sums_to_approximately_one": True}

    def test_dangling_nodes_keep_total_mass(self, dask_client):
        r = pagerank_dask(GRAPHS["disconnected_with_isolated"], client=dask_client)
        assert r.scores_sum == pytest.approx(1.0, abs=1e-9)
        assert r.scores[7] > 0 and r.scores[8] > 0           # isolated nodes still get teleport mass

    def test_star_hub_ranks_first(self, dask_client):
        r = pagerank_dask(GRAPHS["star"], client=dask_client)
        assert r.top(1)[0][0] == 0

    @pytest.mark.parametrize("damping, tolerance, max_iterations", [(0.5, 1e-10, 200), (0.85, 1e-3, 100), (0.0, 1e-6, 10)])
    def test_parameters_match_sequential(self, dask_client, damping, tolerance, max_iterations):
        g = GRAPHS["random_60"]
        kw = dict(damping=damping, tolerance=tolerance, max_iterations=max_iterations)
        seq, dsk = pagerank_sequential(g, **kw), pagerank_dask(g, client=dask_client, **kw)
        assert _max_diff(dsk.scores, seq.scores) <= PR_TOL
        assert dsk.iterations_run == seq.iterations_run

    def test_max_iterations_cap(self, dask_client):
        g = GRAPHS["random_60"]
        seq = pagerank_sequential(g, tolerance=1e-15, max_iterations=3)
        dsk = pagerank_dask(g, client=dask_client, tolerance=1e-15, max_iterations=3)
        assert dsk.iterations_run == 3 and not dsk.converged
        assert _max_diff(dsk.scores, seq.scores) <= PR_TOL

    @pytest.mark.parametrize("chunk_size", [1, 4, 25, 1000])
    def test_result_independent_of_chunking(self, dask_client, chunk_size):
        g = GRAPHS["random_60"]
        seq = pagerank_sequential(g)
        dsk = pagerank_dask(g, client=dask_client, chunk_size=chunk_size)
        assert _max_diff(dsk.scores, seq.scores) <= PR_TOL
        assert dsk.iterations_run == seq.iterations_run

    def test_overhead_report(self, dask_client):
        r = pagerank_dask(GRAPHS["random_60"], client=dask_client, measure_overhead=True)
        m, e = r.overhead["measured"], r.overhead["estimated"]
        assert m["scatter_graph_seconds"] >= 0 and m["worker_compute_seconds_sum"] >= 0
        assert m["init_payload_bytes"] > 0 and m["contrib_payload_bytes"] > 0
        assert "steady_state_non_compute_seconds" in e

    def test_does_not_mutate_graph(self, dask_client):
        g = _pseudo_random_graph(n=30, edges=60, seed=3)
        before = ({k: list(v) for k, v in g.adjacency.items()}, list(g.node_ids))
        pagerank_dask(g, client=dask_client)
        assert ({k: list(v) for k, v in g.adjacency.items()}, list(g.node_ids)) == before

    def test_creates_and_closes_own_cluster(self):
        pytest.importorskip("dask.distributed", reason="Dask is not installed")
        pytest.importorskip("distributed_infrastructure", reason="Member 5's infrastructure not importable")
        g = GRAPHS["path"]
        r = pagerank_dask(g, n_workers=2)
        assert _max_diff(r.scores, pagerank_sequential(g).scores) <= PR_TOL
        assert r.overhead["measured"]["cluster_create_seconds"] > 0

    def test_real_dataset_matches_sequential_and_multiprocessing(self, dask_client, real_graph):
        seq = pagerank_sequential(real_graph)
        dsk = pagerank_dask(real_graph, client=dask_client)
        mp = pagerank_multiprocessing(real_graph, num_processes=2)
        assert dsk.iterations_run == seq.iterations_run == mp.iterations_run
        assert dsk.converged and dsk.validate() == {"finite_and_nonnegative": True, "sums_to_approximately_one": True}
        assert _max_diff(dsk.scores, seq.scores) <= PR_TOL
        assert _max_diff(dsk.scores, mp.scores) <= PR_TOL
        assert [n for n, _ in dsk.top(10)] == [n for n, _ in seq.top(10)]


# --------------------------------------------------------------------------- #
# Edge cases and validation (no cluster needed -> always run)
# --------------------------------------------------------------------------- #

class TestNoClusterNeeded:
    def test_empty_graph(self):
        g = build_graph_from_edges([], [])
        d, p = degree_centrality_dask(g), pagerank_dask(g)
        assert d.degree == {} and d.centrality == {} and d.num_nodes == 0 and d.mode == "dask"
        assert p.scores == {} and p.converged and p.iterations_run == 0 and p.mode == "dask"

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (-1, ValueError), (2.5, TypeError), (True, TypeError), ("2", TypeError)])
    def test_invalid_n_workers(self, bad, exc):
        g = GRAPHS["path"]
        with pytest.raises(exc):
            degree_centrality_dask(g, n_workers=bad)
        with pytest.raises(exc):
            pagerank_dask(g, n_workers=bad)

    @pytest.mark.parametrize("bad, exc", [(0, ValueError), (-5, ValueError), (1.5, TypeError), (True, TypeError)])
    def test_invalid_chunk_size(self, bad, exc):
        g = GRAPHS["path"]
        with pytest.raises(exc):
            degree_centrality_dask(g, chunk_size=bad)
        with pytest.raises(exc):
            pagerank_dask(g, chunk_size=bad)

    @pytest.mark.parametrize("kwargs, exc", [
        ({"damping": 1.0}, ValueError), ({"damping": -0.1}, ValueError), ({"damping": "x"}, TypeError),
        ({"max_iterations": 0}, ValueError), ({"max_iterations": 1.5}, TypeError),
        ({"tolerance": 0.0}, ValueError), ({"tolerance": float("nan")}, ValueError),
    ])
    def test_invalid_pagerank_parameters(self, kwargs, exc):
        with pytest.raises(exc):
            pagerank_dask(GRAPHS["path"], **kwargs)

    def test_missing_infrastructure_gives_clear_error(self, monkeypatch):
        import builtins
        import sys

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "distributed_infrastructure":
                raise ImportError("simulated: not installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.delitem(sys.modules, "distributed_infrastructure", raising=False)
        monkeypatch.setattr(builtins, "__import__", fake_import)
        with pytest.raises(ImportError, match="distributed_infrastructure"):
            degree_centrality_dask(GRAPHS["path"])
