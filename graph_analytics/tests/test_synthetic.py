"""
Deterministic synthetic tests (no real dataset needed).

Run from the project root:

    python -m pytest graph_analytics/tests/test_synthetic.py -v

Expected values are either computed by hand (Degree Centrality), derived from
closed-form solutions (PageRank on two nodes / ring / star / isolated node) or
cross-checked against a tiny independent dict-based reference implementation.
"""

import hashlib
import math
import random

import pytest

from graph_analytics import (
    GraphDataError,
    GraphLoadReport,
    build_graph_from_edges,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
    load_graph,
    pagerank_multiprocessing,
    pagerank_sequential,
)
from graph_analytics._parallel_utils import make_ranges

TOL = 1e-12


# --------------------------------------------------------------------------- #
# Graph factories (all deterministic)
# --------------------------------------------------------------------------- #

def empty_graph():
    return build_graph_from_edges([], [])


def single_node():
    return build_graph_from_edges([1], [])


def two_nodes():
    return build_graph_from_edges([1, 2], [(1, 2, 0.5)])


def small_graph():
    # Triangle 1-2-3 plus pendant 4 on node 1. Degrees: 1:3, 2:2, 3:2, 4:1
    return build_graph_from_edges([1, 2, 3, 4], [(1, 2, .5), (2, 3, .5), (1, 3, .5), (1, 4, .5)])


def star(k=5):
    return build_graph_from_edges(list(range(k + 1)), [(0, i, 1.0) for i in range(1, k + 1)])


def ring(n=8):
    return build_graph_from_edges(list(range(n)), [(i, (i + 1) % n, 1.0) for i in range(n)])


def disconnected():
    # two triangles {1,2,3}, {4,5,6}; a pair {7,8}; isolated 9 and 10
    edges = [(1, 2, 1), (2, 3, 1), (1, 3, 1), (4, 5, 1), (5, 6, 1), (4, 6, 1), (7, 8, 1)]
    return build_graph_from_edges(list(range(1, 11)), edges)


def isolated_nodes():
    return build_graph_from_edges([1, 2, 3, 4, 5], [(1, 2, 1.0)])  # 3,4,5 isolated


def all_isolated():
    return build_graph_from_edges([1, 2, 3, 4], [])


def ring_with_chords():
    nodes = list(range(1, 13))
    edges = [(i, i + 1, .3) for i in range(1, 12)] + [(12, 1, .3), (1, 7, .9), (2, 8, .4), (3, 10, .6)]
    return build_graph_from_edges(nodes, edges)


def random_graph(n=60, m=150, seed=7):
    rng = random.Random(seed)
    edges = [(rng.randrange(n), rng.randrange(n), rng.random()) for _ in range(m)]  # may contain loops/dups
    return build_graph_from_edges(list(range(n)), edges)


ALL_GRAPHS = {
    "empty": empty_graph, "single": single_node, "two": two_nodes, "small": small_graph,
    "star": star, "ring": ring, "disconnected": disconnected, "isolated": isolated_nodes,
    "all_isolated": all_isolated, "chords": ring_with_chords, "random": random_graph,
}


def reference_pagerank(graph, d=0.85, iters=500, tol=1e-14):
    """Independent, deliberately naive dict-based PageRank used only as a test oracle."""
    nodes = graph.node_ids
    n = len(nodes)
    if n == 0:
        return {}
    pr = {v: 1.0 / n for v in nodes}
    for _ in range(iters):
        dangling = sum(pr[v] for v in nodes if not graph.adjacency[v])
        new = {}
        for v in nodes:
            s = sum(pr[u] / len(graph.adjacency[u]) for u in graph.adjacency[v])
            new[v] = (1 - d) / n + d * (s + dangling / n)
        diff = sum(abs(new[v] - pr[v]) for v in nodes)
        pr = new
        if diff < tol:
            break
    return pr


# --------------------------------------------------------------------------- #
# Graph construction policy
# --------------------------------------------------------------------------- #

class TestGraphConstruction:
    def test_edges_are_stored_in_both_directions(self):
        g = small_graph()
        for u in g.node_ids:
            for v in g.adjacency[u]:
                assert u in g.adjacency[v]
        assert g.num_edges == 4
        assert sum(len(a) for a in g.adjacency.values()) == 2 * g.num_edges
        assert g.is_directed is False

    def test_isolated_nodes_exist_in_graph(self):
        g = isolated_nodes()
        assert g.num_nodes == 5
        assert all(n in g.adjacency and g.adjacency[n] == [] for n in (3, 4, 5))

    def test_duplicate_edges_including_reversed_are_rejected_and_reported(self):
        rep = GraphLoadReport()
        g = build_graph_from_edges([1, 2, 3], [(1, 2, .1), (1, 2, .2), (2, 1, .3), (2, 3, .4)], report=rep)
        assert g.num_edges == 2
        assert g.degree(1) == 1 and g.degree(2) == 2
        assert len(rep.edges_rejected_duplicate) == 2
        assert g.edge_weights[frozenset((1, 2))] == pytest.approx(.1)  # first occurrence wins

    def test_self_loops_are_rejected_and_reported(self):
        rep = GraphLoadReport()
        g = build_graph_from_edges([1, 2], [(1, 1, 1.0), (1, 2, 1.0)], report=rep)
        assert g.degree(1) == 1 and g.num_edges == 1
        assert len(rep.edges_rejected_self_loop) == 1

    def test_unknown_node_ids_are_rejected_and_reported_not_added(self):
        rep = GraphLoadReport()
        g = build_graph_from_edges([1, 2], [(1, 99, 1.0), (1, 2, 1.0)], report=rep)
        assert 99 not in g.adjacency and g.num_nodes == 2 and g.num_edges == 1
        assert len(rep.edges_rejected_unknown_node) == 1

    @pytest.mark.parametrize("edges", [[(1, 1, 1.0)], [(1, 99, 1.0)], [(1, 2, 1.0), (2, 1, 1.0)],
                                       [(1, 2, float("nan"))], [(1, 2, "abc")], [(1, 2, None)]])
    def test_strict_mode_raises_for_every_policy_case(self, edges):
        with pytest.raises(GraphDataError):
            build_graph_from_edges([1, 2], edges, strict=True)

    @pytest.mark.parametrize("bad", [None, "abc", "", float("nan"), float("inf"), float("-inf")])
    def test_invalid_weight_keeps_edge_and_stores_nan(self, bad):
        rep = GraphLoadReport()
        g = build_graph_from_edges([1, 2], [(1, 2, bad)], report=rep)
        assert g.num_edges == 1 and g.degree(1) == 1
        assert math.isnan(g.edge_weights[frozenset((1, 2))])
        assert len(rep.edges_weight_parse_warnings) == 1

    def test_duplicate_node_ids_in_node_list_are_reported(self):
        rep = GraphLoadReport()
        g = build_graph_from_edges([1, 2, 2], [], report=rep)
        assert g.num_nodes == 2 and len(rep.nodes_rejected) == 1

    def test_degree_of_unknown_node_raises(self):
        with pytest.raises(KeyError):
            small_graph().degree(12345)
        with pytest.raises(KeyError):
            small_graph().neighbors(12345)

    def test_csr_view_matches_adjacency(self):
        g = disconnected()
        csr = g.to_csr()
        idx = {n: i for i, n in enumerate(csr.node_ids)}
        for node in g.node_ids:
            i = idx[node]
            assert [csr.node_ids[j] for j in csr.neighbors[csr.offsets[i]:csr.offsets[i + 1]]] == g.adjacency[node]
        assert len(csr.offsets) == g.num_nodes + 1


class TestCsvLoading:
    NODES = "node_id,investor_id,investor_type\n1,1,individual\n2,2,institution\n3,3,individual\n4,4,individual\n"

    def _write(self, tmp_path, nodes, edges):
        n, e = tmp_path / "network_nodes.csv", tmp_path / "network_edges.csv"
        n.write_text(nodes, encoding="utf-8")
        e.write_text(edges, encoding="utf-8")
        return str(n), str(e)

    def test_loads_isolated_nodes_and_keeps_weights_separate(self, tmp_path):
        n, e = self._write(tmp_path, self.NODES, "source,target,relationship_strength\n1,2,0.25\n2,3,0.75\n")
        g, rep = load_graph(n, e)
        assert g.num_nodes == 4 and g.num_edges == 2 and rep.isolated_node_count == 1
        assert g.adjacency[4] == [] and g.adjacency[2] == [1, 3]
        assert g.edge_weights[frozenset((1, 2))] == 0.25
        assert not rep.has_issues

    def test_csv_policy_matches_in_memory_policy(self, tmp_path):
        edges = ("source,target,relationship_strength\n1,2,0.5\n2,1,0.6\n3,3,0.1\n1,99,0.2\n"
                 "3,4,oops\n, ,0.1\n")
        n, e = self._write(tmp_path, self.NODES, edges)
        g, rep = load_graph(n, e)
        assert g.num_edges == 2  # 1-2 and 3-4 (invalid weight keeps the edge)
        assert len(rep.edges_rejected_duplicate) == 1
        assert len(rep.edges_rejected_self_loop) == 1
        assert len(rep.edges_rejected_unknown_node) == 1
        assert len(rep.edges_weight_parse_warnings) == 1
        assert len(rep.edges_rejected_missing_columns) == 1
        assert rep.edges_total_rows == 6
        with pytest.raises(GraphDataError, match="line"):
            load_graph(n, e, strict=True)

    def test_missing_columns_give_meaningful_error(self, tmp_path):
        n, e = self._write(tmp_path, "node_id,investor_id\n1,1\n", "source,target,relationship_strength\n")
        with pytest.raises(GraphDataError, match="investor_type"):
            load_graph(n, e)
        n, e = self._write(tmp_path, self.NODES, "source,target\n1,2\n")
        with pytest.raises(GraphDataError, match="relationship_strength"):
            load_graph(n, e)

    def test_missing_and_empty_files(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="data/financial_analytics_dataset"):
            load_graph(str(tmp_path / "nope.csv"), str(tmp_path / "nope2.csv"))
        n, e = self._write(tmp_path, "", "")
        with pytest.raises(GraphDataError, match="empty|header"):
            load_graph(n, e)

    def test_node_row_problems_and_id_normalisation(self, tmp_path):
        nodes = "\ufeffnode_id,investor_id,investor_type\n 1 ,1,a\n,2,b\n1,3,c\n2,4,d\n"  # BOM, spaces, blank, dup
        n, e = self._write(tmp_path, nodes, "source,target,relationship_strength\n1, 2 ,0.5\n")
        g, rep = load_graph(n, e)
        assert g.node_ids == [1, 2] and g.num_edges == 1
        assert len(rep.nodes_rejected) == 2

    def test_original_files_are_never_modified(self, tmp_path):
        n, e = self._write(tmp_path, self.NODES, "source,target,relationship_strength\n1,2,0.5\n1,1,0.1\n")
        before = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (n, e)]
        load_graph(n, e)
        after = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (n, e)]
        assert before == after


# --------------------------------------------------------------------------- #
# Degree Centrality
# --------------------------------------------------------------------------- #

class TestDegreeCentrality:
    def test_empty_graph(self):
        r = degree_centrality_sequential(empty_graph())
        assert r.degree == {} and r.centrality == {} and r.num_nodes == 0

    def test_single_node_graph(self):
        r = degree_centrality_sequential(single_node())
        assert r.degree == {1: 0} and r.centrality == {1: 0.0}

    def test_two_connected_nodes(self):
        r = degree_centrality_sequential(two_nodes())
        assert r.centrality == {1: 1.0, 2: 1.0}  # degree 1 / (2 - 1)

    def test_small_graph_manual_values(self):
        r = degree_centrality_sequential(small_graph())  # N = 4 -> divide by 3
        assert r.degree == {1: 3, 2: 2, 3: 2, 4: 1}
        assert r.centrality[1] == pytest.approx(3 / 3)
        assert r.centrality[2] == pytest.approx(2 / 3)
        assert r.centrality[4] == pytest.approx(1 / 3)

    def test_star_graph(self):
        r = degree_centrality_sequential(star(5))  # N = 6 -> divide by 5
        assert r.centrality[0] == pytest.approx(1.0)
        assert all(r.centrality[i] == pytest.approx(1 / 5) for i in range(1, 6))

    def test_ring_graph(self):
        r = degree_centrality_sequential(ring(8))
        assert all(c == pytest.approx(2 / 7) for c in r.centrality.values())

    def test_disconnected_graph_and_isolated_nodes(self):
        r = degree_centrality_sequential(disconnected())  # N = 10 -> divide by 9
        assert r.centrality[1] == pytest.approx(2 / 9)
        assert r.centrality[7] == pytest.approx(1 / 9)
        assert r.centrality[9] == 0.0 and r.centrality[10] == 0.0

    @pytest.mark.parametrize("name", ALL_GRAPHS)
    def test_values_between_zero_and_one(self, name):
        r = degree_centrality_sequential(ALL_GRAPHS[name]())
        assert all(0.0 <= c <= 1.0 for c in r.centrality.values())

    def test_top_k(self):
        assert degree_centrality_sequential(star(5)).top(1)[0][0] == 0


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #

class TestPageRank:
    def test_empty_graph(self):
        r = pagerank_sequential(empty_graph())
        assert r.scores == {} and r.converged and r.iterations_run == 0

    def test_single_node_graph(self):
        r = pagerank_sequential(single_node())
        assert r.scores[1] == pytest.approx(1.0, abs=TOL) and r.converged

    def test_two_connected_nodes(self):
        r = pagerank_sequential(two_nodes(), tolerance=1e-14)
        assert r.scores[1] == pytest.approx(0.5, abs=1e-12) and r.scores[2] == pytest.approx(0.5, abs=1e-12)

    @pytest.mark.parametrize("n", [3, 8, 25])
    def test_ring_is_uniform(self, n):
        r = pagerank_sequential(ring(n), tolerance=1e-14)
        assert all(s == pytest.approx(1 / n, abs=1e-12) for s in r.scores.values())

    @pytest.mark.parametrize("k,d", [(5, 0.85), (9, 0.5), (3, 0.99)])
    def test_star_matches_closed_form(self, k, d):
        n = k + 1
        a = (1 - d) / n
        center = a * (1 + d * k) / (1 - d * d)
        leaf = a + d * center / k
        r = pagerank_sequential(star(k), damping=d, max_iterations=5000, tolerance=1e-14)
        assert r.scores[0] == pytest.approx(center, abs=1e-10)
        assert all(r.scores[i] == pytest.approx(leaf, abs=1e-10) for i in range(1, n))
        assert r.scores[0] > r.scores[1]

    def test_isolated_node_closed_form(self):
        # nodes {1,2} connected + 1 isolated node 3: b = (1-d)/(N-d)
        g = build_graph_from_edges([1, 2, 3], [(1, 2, 1)])
        d, n = 0.85, 3
        r = pagerank_sequential(g, damping=d, tolerance=1e-14, max_iterations=1000)
        assert r.scores[3] == pytest.approx((1 - d) / (n - d), abs=1e-10)
        assert r.scores[1] == pytest.approx(r.scores[2], abs=1e-12)

    def test_dangling_mass_is_redistributed_not_lost(self):
        for g in (isolated_nodes(), all_isolated(), disconnected()):
            r = pagerank_sequential(g, tolerance=1e-14, max_iterations=1000)
            assert r.scores_sum == pytest.approx(1.0, abs=1e-9)
            assert all(r.scores[n] > 0 for n in g.node_ids if not g.adjacency[n])  # isolated nodes keep rank
        r = pagerank_sequential(all_isolated())
        assert all(s == pytest.approx(0.25) for s in r.scores.values())

    @pytest.mark.parametrize("name", [k for k in ALL_GRAPHS if k != "empty"])
    def test_normalisation_nonnegative_and_reference(self, name):
        g = ALL_GRAPHS[name]()
        r = pagerank_sequential(g, tolerance=1e-14, max_iterations=2000)
        v = r.validate()
        assert v["finite_and_nonnegative"] and v["sums_to_approximately_one"]
        assert r.scores_sum == pytest.approx(1.0, abs=1e-9)
        ref = reference_pagerank(g)
        assert max(abs(r.scores[n] - ref[n]) for n in g.node_ids) < 1e-10

    def test_disconnected_components_symmetry(self):
        r = pagerank_sequential(disconnected(), tolerance=1e-14, max_iterations=1000)
        assert r.scores[1] == pytest.approx(r.scores[4], abs=1e-12)  # identical triangles
        assert r.scores[9] == pytest.approx(r.scores[10], abs=1e-12)

    def test_damping_zero_gives_uniform(self):
        r = pagerank_sequential(star(4), damping=0.0)
        assert all(s == pytest.approx(0.2) for s in r.scores.values())

    def test_convergence_behaviour(self):
        g = star(5)
        r = pagerank_sequential(g, tolerance=1e-10, max_iterations=1000)
        assert r.converged and r.final_diff < 1e-10 and 1 < r.iterations_run < 1000
        capped = pagerank_sequential(g, tolerance=1e-15, max_iterations=2)
        assert not capped.converged and capped.iterations_run == 2 and capped.final_diff >= 1e-15
        looser = pagerank_sequential(g, tolerance=1e-3, max_iterations=1000)
        assert looser.iterations_run <= r.iterations_run
        # an already-stationary start converges immediately
        assert pagerank_sequential(ring(6)).iterations_run == 1


# --------------------------------------------------------------------------- #
# Parameter validation
# --------------------------------------------------------------------------- #

BAD_PROC = [0, -1, 2.0, "4", None, True, float("nan")]
BAD_CHUNK = [0, -5, 1.5, "10", True]


class TestParameterValidation:
    @pytest.mark.parametrize("d", [-0.1, 1.0, 1.5, float("nan"), float("inf"), "0.85", None, True])
    def test_bad_damping(self, d):
        with pytest.raises((ValueError, TypeError)):
            pagerank_sequential(small_graph(), damping=d)
        with pytest.raises((ValueError, TypeError)):
            pagerank_multiprocessing(small_graph(), damping=d)

    @pytest.mark.parametrize("m", [0, -3, 2.5, "10", None, True])
    def test_bad_max_iterations(self, m):
        with pytest.raises((ValueError, TypeError)):
            pagerank_sequential(small_graph(), max_iterations=m)
        with pytest.raises((ValueError, TypeError)):
            pagerank_multiprocessing(small_graph(), max_iterations=m)

    @pytest.mark.parametrize("t", [0, 0.0, -1e-6, float("nan"), float("inf"), "1e-6", None, True])
    def test_bad_tolerance(self, t):
        with pytest.raises((ValueError, TypeError)):
            pagerank_sequential(small_graph(), tolerance=t)
        with pytest.raises((ValueError, TypeError)):
            pagerank_multiprocessing(small_graph(), tolerance=t)

    @pytest.mark.parametrize("p", BAD_PROC)
    def test_bad_num_processes(self, p):
        with pytest.raises((ValueError, TypeError)):
            pagerank_multiprocessing(small_graph(), num_processes=p)
        with pytest.raises((ValueError, TypeError)):
            degree_centrality_multiprocessing(small_graph(), num_processes=p)

    @pytest.mark.parametrize("c", BAD_CHUNK)
    def test_bad_chunk_size(self, c):
        with pytest.raises((ValueError, TypeError)):
            pagerank_multiprocessing(small_graph(), chunk_size=c)
        with pytest.raises((ValueError, TypeError)):
            degree_centrality_multiprocessing(small_graph(), chunk_size=c)

    def test_validation_happens_even_for_empty_graph(self):
        with pytest.raises(ValueError):
            pagerank_sequential(empty_graph(), damping=1.0)
        with pytest.raises(ValueError):
            pagerank_multiprocessing(empty_graph(), num_processes=0)
        with pytest.raises(ValueError):
            degree_centrality_multiprocessing(empty_graph(), chunk_size=0)

    def test_make_ranges_cover_everything_exactly_once(self):
        for n in (1, 2, 7, 20, 101):
            for p in (1, 3, 8):
                for c in (None, 1, 4, 1000):
                    ranges = make_ranges(n, p, c)
                    covered = [i for s, e in ranges for i in range(s, e)]
                    assert covered == list(range(n))
        assert make_ranges(0, 4, None) == []


# --------------------------------------------------------------------------- #
# Sequential vs Multiprocessing equivalence (spawns real worker processes)
# --------------------------------------------------------------------------- #

class TestMultiprocessingEquivalence:
    @pytest.mark.parametrize("name", ["empty", "single", "two", "star", "ring", "disconnected",
                                      "isolated", "all_isolated", "chords", "random"])
    def test_degree_centrality_equivalent(self, name):
        g = ALL_GRAPHS[name]()
        seq = degree_centrality_sequential(g)
        par = degree_centrality_multiprocessing(g, num_processes=2)
        assert par.degree == seq.degree and par.centrality == seq.centrality
        assert list(par.degree) == list(seq.degree)  # same node order
        assert par.mode == "multiprocessing"

    @pytest.mark.parametrize("name", ["empty", "single", "two", "star", "ring", "disconnected",
                                      "isolated", "all_isolated", "chords", "random"])
    def test_pagerank_equivalent(self, name):
        g = ALL_GRAPHS[name]()
        seq = pagerank_sequential(g, tolerance=1e-12, max_iterations=500)
        par = pagerank_multiprocessing(g, tolerance=1e-12, max_iterations=500, num_processes=2)
        assert par.iterations_run == seq.iterations_run and par.converged == seq.converged
        assert max((abs(seq.scores[n] - par.scores[n]) for n in g.node_ids), default=0.0) < 1e-12
        assert par.validate()["sums_to_approximately_one"]

    @pytest.mark.parametrize("p,c", [(1, None), (3, None), (4, 7), (2, 1), (8, None), (2, 1000)])
    def test_process_count_and_chunk_size_do_not_change_results(self, p, c):
        g = random_graph()
        seq_pr = pagerank_sequential(g)
        par_pr = pagerank_multiprocessing(g, num_processes=p, chunk_size=c)
        assert par_pr.scores == seq_pr.scores  # bit-identical: same kernel, same summation order
        seq_dc = degree_centrality_sequential(g)
        par_dc = degree_centrality_multiprocessing(g, num_processes=p, chunk_size=c)
        assert par_dc.centrality == seq_dc.centrality

    def test_effective_chunk_metadata_and_overhead_report(self):
        g = random_graph(n=60)
        r = pagerank_multiprocessing(g, num_processes=3, chunk_size=25, measure_overhead=True)
        assert r.chunk_size == 25 and r.num_chunks == 3 and r.num_processes == 3
        assert {"measured", "estimated"} <= set(r.overhead)
        assert r.overhead["measured"]["task_payload_bytes"] > 0
        assert r.overhead["measured"]["pool_create_seconds"] >= 0
        d = degree_centrality_multiprocessing(g, num_processes=3, measure_overhead=True)
        assert d.num_chunks == 3 and d.overhead["measured"]["task_payload_bytes_total"] > 0

    def test_string_node_ids_are_supported(self):
        g = build_graph_from_edges(["a", "b", "c", "d"], [("a", "b", 1), ("b", "c", 1)])
        seq, par = pagerank_sequential(g), pagerank_multiprocessing(g, num_processes=2)
        assert seq.scores == par.scores and set(par.scores) == {"a", "b", "c", "d"}
