"""
PageRank tests (Sequential / Multiprocessing / Dask, NumPy and pure-Python kernels).

Run from the project root::

    python -m pytest graph_analytics/tests/test_pagerank.py -v

Independent oracle
------------------
``exact_pagerank`` solves the PageRank equation *directly* with dense linear algebra::

    (I - d * P) x = (1 - d)/N * 1,     P = M + (1/N) * 1 * dangling^T

(``M`` = column-stochastic transition matrix, dangling columns = 0, plus uniform teleport of dangling
mass). It involves no iteration, no convergence threshold and none of the code under test, so agreement to
~1e-12 shows the implementation reaches the true fixed point - including with dangling nodes.

Equivalence tests compare modes at *every* iteration count (``max_iterations`` = 1, 2, 3, ...), not just at
convergence: if workers ever used stale scores or a chunk boundary dropped/duplicated a node, the
intermediate vectors would differ even where the final fixed point might hide it.
"""

import math
from array import array

import pytest

from graph_analytics import (
    build_graph_from_edges,
    generate_synthetic_graph,
    pagerank_dask,
    pagerank_multiprocessing,
    pagerank_sequential,
)
from graph_analytics import pagerank as pr_module
from graph_analytics._parallel_utils import make_ranges
from graph_analytics.graph_builder import (
    complete_graph,
    isolated_graph,
    path_graph,
    ring_graph,
    star_graph,
)

np = pytest.importorskip("numpy", reason="the exact oracle uses NumPy")

# 1e-14 is at the double-precision noise floor of the L1 change (it can plateau just above it and never
# "converge"), so "tight" means 1e-13. Distance to the true fixed point is <= d/(1-d) * tolerance.
TIGHT = dict(tolerance=1e-13, max_iterations=20000)


def exact_pagerank(graph, damping=0.85):
    n = graph.num_nodes
    idx = {v: i for i, v in enumerate(graph.node_ids)}
    a = np.zeros((n, n))
    for u in graph.node_ids:
        for v in graph.adjacency[u]:
            a[idx[v], idx[u]] = 1.0                      # column u: edges leaving u
    deg = a.sum(axis=0)
    m = np.divide(a, deg, out=np.zeros_like(a), where=deg > 0)
    p = m + np.outer(np.ones(n) / n, (deg == 0).astype(float))
    x = np.linalg.solve(np.eye(n) - damping * p, np.full(n, (1 - damping) / n))
    return {v: float(x[idx[v]]) for v in graph.node_ids}


def max_diff(a, b):
    assert list(a) == list(b), "different node sets / order"
    return max((abs(a[k] - b[k]) for k in a), default=0.0)


GRAPHS = {
    "path": lambda: path_graph(9),
    "ring": lambda: ring_graph(8),
    "star": lambda: star_graph(7),
    "complete": lambda: complete_graph(6),
    "two_components": lambda: build_graph_from_edges(list(range(7)), [(0, 1, 1), (1, 2, 1), (3, 4, 1), (4, 5, 1), (3, 5, 1)]),
    "with_isolated": lambda: generate_synthetic_graph(40, 55, seed=1, isolated_fraction=0.25),
    "random": lambda: generate_synthetic_graph(60, 150, seed=2),
    "power_law": lambda: generate_synthetic_graph(60, 130, seed=3, structure="power_law", isolated_fraction=0.1),
    "community": lambda: generate_synthetic_graph(60, 150, seed=4, structure="community", num_communities=4),
}


# --------------------------------------------------------------------------- #
# Mathematical correctness
# --------------------------------------------------------------------------- #

class TestCorrectness:
    @pytest.mark.parametrize("name", list(GRAPHS))
    @pytest.mark.parametrize("damping", [0.5, 0.85, 0.99])
    def test_matches_exact_linear_solve(self, name, damping):
        g = GRAPHS[name]()
        r = pagerank_sequential(g, damping=damping, **TIGHT)
        assert r.converged
        assert max_diff(r.scores, exact_pagerank(g, damping)) < damping / (1 - damping) * 1e-13 + 1e-13

    @pytest.mark.parametrize("name", list(GRAPHS))
    def test_scores_are_normalised_and_nonnegative(self, name):
        r = pagerank_sequential(GRAPHS[name]())
        assert r.scores_sum == pytest.approx(1.0, abs=1e-12)
        assert all(s >= 0.0 and math.isfinite(s) for s in r.scores.values())
        assert all(r.validate().values())

    def test_normalisation_holds_at_every_iteration_not_only_at_the_end(self):
        g = GRAPHS["with_isolated"]()
        for k in range(1, 8):
            assert pagerank_sequential(g, max_iterations=k).scores_sum == pytest.approx(1.0, abs=1e-12)

    def test_ring_and_complete_are_uniform(self):
        for g in (ring_graph(10), complete_graph(5)):
            r = pagerank_sequential(g)
            assert all(s == pytest.approx(1 / g.num_nodes, abs=1e-12) for s in r.scores.values())

    def test_star_closed_form(self):
        # Fixed point of  hub = (1-d)/n + d*k*leaf   and   leaf = (1-d)/n + d*hub/k   (n = k + 1 nodes):
        #   hub = (1 + d*k) / (n * (1 + d)),   leaf = (1-d)/n + d*hub/k,   and  hub + k*leaf == 1.
        k, d = 6, 0.85
        n = k + 1
        hub = (1 + d * k) / (n * (1 + d))
        leaf = (1 - d) / n + d * hub / k
        assert hub + k * leaf == pytest.approx(1.0, abs=1e-15)
        r = pagerank_sequential(star_graph(k), damping=d, **TIGHT)
        assert r.scores[0] == pytest.approx(hub, abs=1e-11)
        assert all(r.scores[i] == pytest.approx(leaf, abs=1e-11) for i in range(1, n))

    def test_hub_outranks_leaves_and_degree_orders_a_path(self):
        r = pagerank_sequential(star_graph(5))
        assert r.top(1)[0][0] == 0
        p = pagerank_sequential(path_graph(7)).scores
        # Exact PageRank of the undirected 7-node path (d=0.85), obtained by solving
        # (I - d*M) p = (1-d)/N directly - NOT the "centre > inner > end" ordering one might guess.
        # An end node (degree 1) passes ALL its score to its single neighbour, so node 1 receives more than
        # the centre node 3, whose two neighbours each split theirs: p1 > p2 > p3 > p0.
        expected = [0.093016, 0.168441, 0.159880, 0.157326, 0.159880, 0.168441, 0.093016]
        for node, value in enumerate(expected):
            assert p[node] == pytest.approx(value, abs=1e-6)
        assert p[1] > p[2] > p[3] > p[0]
        assert all(p[i] == pytest.approx(p[6 - i], abs=1e-12) for i in range(3))   # symmetric path

    def test_damping_zero_is_uniform(self):
        r = pagerank_sequential(GRAPHS["random"](), damping=0.0)
        assert all(s == pytest.approx(1 / 60) for s in r.scores.values())


# --------------------------------------------------------------------------- #
# Dangling nodes / empty / single / disconnected
# --------------------------------------------------------------------------- #

class TestDanglingAndEdgeCases:
    def test_all_nodes_dangling_is_uniform(self):
        r = pagerank_sequential(isolated_graph(8))
        assert all(s == pytest.approx(1 / 8) for s in r.scores.values()) and r.scores_sum == pytest.approx(1.0)

    def test_isolated_node_closed_form(self):
        # 2-node edge + 1 isolated node: by symmetry the two connected nodes are equal; total is 1.
        g = build_graph_from_edges([1, 2, 3], [(1, 2, 1)])
        r = pagerank_sequential(g, damping=0.85, **TIGHT)
        assert r.scores[1] == pytest.approx(r.scores[2], abs=1e-15)
        assert max_diff(r.scores, exact_pagerank(g)) < 1e-11
        assert r.scores[3] > 0                       # dangling node still receives teleport mass

    @pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
    def test_mass_is_conserved_with_many_dangling_nodes(self, fraction):
        g = generate_synthetic_graph(200, 150, seed=5, isolated_fraction=fraction)
        dangling = sum(1 for v in g.adjacency.values() if not v)
        assert dangling >= int(200 * fraction)
        r = pagerank_sequential(g, **TIGHT)
        assert r.scores_sum == pytest.approx(1.0, abs=1e-12)
        assert max_diff(r.scores, exact_pagerank(g)) < 1e-11

    def test_empty_graph(self):
        r = pagerank_sequential(build_graph_from_edges([], []))
        assert r.scores == {} and r.num_nodes == 0 and r.converged and r.iterations_run == 0

    def test_single_node(self):
        r = pagerank_sequential(build_graph_from_edges([7], []))
        assert r.scores == {7: pytest.approx(1.0)}

    def test_disconnected_components_are_symmetric_and_coupled_by_teleport(self):
        # two identical triangles -> identical scores, and each triangle holds half the total mass
        g = build_graph_from_edges(list(range(6)), [(0, 1, 1), (1, 2, 1), (0, 2, 1), (3, 4, 1), (4, 5, 1), (3, 5, 1)])
        s = pagerank_sequential(g).scores
        assert all(s[i] == pytest.approx(1 / 6, abs=1e-12) for i in range(6))
        assert sum(s[i] for i in range(3)) == pytest.approx(0.5, abs=1e-12)

    def test_unequal_components_share_mass_via_teleport(self):
        g = build_graph_from_edges(list(range(5)), [(0, 1, 1), (1, 2, 1), (2, 0, 1), (3, 4, 1)])
        assert max_diff(pagerank_sequential(g, **TIGHT).scores, exact_pagerank(g)) < 1e-11


# --------------------------------------------------------------------------- #
# Convergence behaviour
# --------------------------------------------------------------------------- #

class TestConvergence:
    def test_converged_flag_and_final_diff(self):
        g = GRAPHS["random"]()
        r = pagerank_sequential(g, tolerance=1e-8, max_iterations=500)
        assert r.converged and r.final_diff < 1e-8 and r.iterations_run < 500

    def test_not_converged_when_iteration_cap_is_hit(self):
        r = pagerank_sequential(GRAPHS["random"](), tolerance=1e-15, max_iterations=2)
        assert not r.converged and r.iterations_run == 2 and r.final_diff >= 1e-15

    def test_looser_tolerance_needs_no_more_iterations(self):
        g = GRAPHS["random"]()
        iters = [pagerank_sequential(g, tolerance=t, max_iterations=1000).iterations_run for t in (1e-3, 1e-6, 1e-9, 1e-12)]
        assert iters == sorted(iters) and iters[0] < iters[-1]

    def test_l1_change_contracts_by_at_least_the_damping_factor(self):
        # Power iteration with damping d is a contraction in L1: diff_{t+1} <= d * diff_t.
        g, d = GRAPHS["power_law"](), 0.85
        diffs = [pagerank_sequential(g, damping=d, max_iterations=k, tolerance=1e-300).final_diff for k in range(1, 15)]
        assert all(b <= d * a + 1e-15 for a, b in zip(diffs, diffs[1:]))

    def test_result_converges_towards_exact_solution_as_tolerance_shrinks(self):
        g = GRAPHS["community"]()
        exact = exact_pagerank(g)
        errs = [max_diff(pagerank_sequential(g, tolerance=t, max_iterations=2000).scores, exact) for t in (1e-3, 1e-6, 1e-10)]
        assert errs[0] > errs[1] > errs[2]

    def test_reported_metadata(self):
        r = pagerank_sequential(GRAPHS["ring"](), damping=0.7, max_iterations=33, tolerance=1e-5)
        assert (r.damping, r.max_iterations, r.tolerance, r.mode, r.num_processes) == (0.7, 33, 1e-5, "sequential", 1)


# --------------------------------------------------------------------------- #
# Numeric kernels: optimised NumPy path vs the original pure-Python path
# --------------------------------------------------------------------------- #

class TestKernels:
    def _inputs(self, g):
        csr, inv, dangling = pr_module._setup(g)
        n = csr.num_nodes
        scores = array("d", [(i % 7 + 1.0) / (7.0 * n) for i in range(n)])
        contrib, base = pr_module._prepare_iteration_python(scores, inv, dangling, n, 0.85)
        return csr, inv, dangling, scores, contrib, base, n

    @pytest.mark.parametrize("name", ["random", "with_isolated", "power_law", "two_components"])
    def test_rank_range_numpy_equals_python_on_arbitrary_ranges(self, name, restore_kernel):
        restore_kernel.set_kernel("numpy")
        g = GRAPHS[name]()
        csr, _, _, _, contrib, base, n = self._inputs(g)
        starts_ends = [(0, n), (0, 0), (n, n), (0, 1), (n - 1, n), (1, n - 1), (n // 3, 2 * n // 3)] + \
                      [(s, min(s + 7, n)) for s in range(0, n, 7)]
        for s, e in starts_ends:
            py = restore_kernel._rank_range_python(s, e, csr.offsets, csr.neighbors, contrib, base, 0.85)
            nu = restore_kernel._rank_range_numpy(s, e, csr.offsets, csr.neighbors, contrib, base, 0.85)
            assert len(py) == len(nu) == e - s
            assert max((abs(a - b) for a, b in zip(py, nu)), default=0.0) < 1e-15, (name, s, e)

    def test_isolated_nodes_at_range_edges_do_not_corrupt_neighbours(self, restore_kernel):
        # reduceat misbehaves for empty segments; isolated nodes at the start / end / middle of a range probe that.
        restore_kernel.set_kernel("numpy")
        g = build_graph_from_edges(list(range(8)), [(2, 3, 1), (3, 4, 1), (4, 2, 1)])   # 0,1,5,6,7 isolated
        csr, _, _, _, contrib, base, n = self._inputs(g)
        for s in range(n):
            for e in range(s, n + 1):
                py = restore_kernel._rank_range_python(s, e, csr.offsets, csr.neighbors, contrib, base, 0.85)
                nu = restore_kernel._rank_range_numpy(s, e, csr.offsets, csr.neighbors, contrib, base, 0.85)
                assert list(py) == pytest.approx(list(nu), abs=1e-15), (s, e)

    @pytest.mark.parametrize("chunk", [1, 2, 3, 7, 59, 60, 61, 1000])
    def test_any_partition_gives_the_same_vector_as_one_call(self, chunk, restore_kernel):
        restore_kernel.set_kernel("numpy")
        g = GRAPHS["power_law"]()
        csr, _, _, _, contrib, base, n = self._inputs(g)
        whole = restore_kernel._rank_range(0, n, csr.offsets, csr.neighbors, contrib, base, 0.85)
        parts = array("d")
        for s, e in make_ranges(n, 1, chunk):
            parts.extend(restore_kernel._rank_range(s, e, csr.offsets, csr.neighbors, contrib, base, 0.85))
        assert list(parts) == list(whole)                 # bit-identical: chunking never changes a node's sum

    @pytest.mark.parametrize("name", ["random", "with_isolated", "power_law"])
    def test_prepare_iteration_and_l1_diff_match_python(self, name, restore_kernel):
        restore_kernel.set_kernel("numpy")
        g = GRAPHS[name]()
        csr, inv, dangling, scores, _, _, n = self._inputs(g)
        c_py, b_py = restore_kernel._prepare_iteration_python(scores, inv, dangling, n, 0.85)
        c_np, b_np = restore_kernel._prepare_iteration_numpy(scores, inv, dangling, n, 0.85)
        assert b_np == pytest.approx(b_py, abs=1e-16) and list(c_np) == pytest.approx(list(c_py), abs=1e-18)
        other = array("d", reversed(scores))
        assert restore_kernel._l1_diff(scores, other) == pytest.approx(
            sum(abs(a - b) for a, b in zip(scores, other)), rel=1e-12)

    @pytest.mark.parametrize("name", list(GRAPHS))
    def test_full_run_numpy_vs_python_vs_exact(self, name, restore_kernel):
        g = GRAPHS[name]()
        restore_kernel.set_kernel("python")
        py = pagerank_sequential(g, **TIGHT)
        restore_kernel.set_kernel("numpy")
        nu = pagerank_sequential(g, **TIGHT)
        assert max_diff(py.scores, nu.scores) < 1e-13
        assert abs(py.iterations_run - nu.iterations_run) <= 1
        assert max_diff(nu.scores, exact_pagerank(g)) < 1e-11

    def test_to_csr_numpy_and_python_builders_are_identical(self):
        for g in (GRAPHS["random"](), GRAPHS["with_isolated"](),
                  build_graph_from_edges([5, 1, 9, 3], [(5, 1, 1), (9, 3, 1)]),    # unsorted sparse int ids
                  build_graph_from_edges(["a", "b", "c"], [("a", "b", 1)])):         # string ids -> fallback
            a, b = g.to_csr(use_numpy=True), g.to_csr(use_numpy=False)
            assert (a.node_ids, a.offsets, a.neighbors) == (b.node_ids, b.offsets, b.neighbors)

    def test_set_kernel_validation_and_effect(self, restore_kernel):
        assert restore_kernel.set_kernel("python") == "python" and restore_kernel.get_kernel() == "python"
        assert restore_kernel.set_kernel("numpy") == "numpy"
        assert restore_kernel.set_kernel("auto") in ("numpy", "python")
        for bad in ("fast", "", None, 1):
            with pytest.raises(ValueError, match="kernel"):
                restore_kernel.set_kernel(bad)


# --------------------------------------------------------------------------- #
# Sequential == Multiprocessing == Dask  (every iteration, every chunking)
# --------------------------------------------------------------------------- #

def assert_same_run(a, b, tol=1e-12):
    assert max_diff(a.scores, b.scores) <= tol
    assert a.iterations_run == b.iterations_run and a.converged == b.converged
    assert a.final_diff == pytest.approx(b.final_diff, abs=1e-12)


class TestMultiprocessingEquivalence:
    @pytest.mark.parametrize("iters", [1, 2, 3, 5])
    def test_every_iteration_matches_not_only_the_fixed_point(self, iters):
        g = GRAPHS["power_law"]()
        kw = dict(max_iterations=iters, tolerance=1e-300)
        assert_same_run(pagerank_sequential(g, **kw), pagerank_multiprocessing(g, num_processes=2, **kw))

    @pytest.mark.parametrize("name", ["empty", "single", "isolated", "with_isolated", "random", "power_law", "two_components"])
    def test_graph_cases(self, name):
        graphs = {**GRAPHS, "empty": lambda: build_graph_from_edges([], []), "single": lambda: build_graph_from_edges([1], []),
                  "isolated": lambda: isolated_graph(9)}
        g = graphs[name]()
        assert_same_run(pagerank_sequential(g), pagerank_multiprocessing(g, num_processes=2))

    @pytest.mark.parametrize("chunk", [1, 7, 59, 60, 61, 1000, None])
    def test_chunk_sizes_around_the_node_count(self, chunk):
        g = GRAPHS["random"]()                              # 60 nodes
        r = pagerank_multiprocessing(g, num_processes=2, chunk_size=chunk)
        assert_same_run(pagerank_sequential(g), r)
        assert r.num_chunks == len(make_ranges(60, 2, chunk))

    @pytest.mark.parametrize("processes", [1, 2, 3, 4])
    def test_worker_counts(self, processes):
        g = GRAPHS["community"]()
        r = pagerank_multiprocessing(g, num_processes=processes)
        assert_same_run(pagerank_sequential(g), r)
        assert r.num_processes == processes

    @pytest.mark.parametrize("density", [0.02, 0.2, 0.7])
    def test_graph_densities(self, density):
        g = generate_synthetic_graph(80, density=density, seed=8)
        assert_same_run(pagerank_sequential(g), pagerank_multiprocessing(g, num_processes=3, chunk_size=13))

    def test_python_kernel_gives_the_same_answer_in_workers(self, restore_kernel):
        # workers inherit GRAPH_ANALYTICS_KERNEL: force the original kernel in parent AND workers.
        g = GRAPHS["with_isolated"]()
        restore_kernel.set_kernel("python")
        seq = pagerank_sequential(g)
        assert_same_run(seq, pagerank_multiprocessing(g, num_processes=2, chunk_size=9), tol=0.0)  # bit-identical


class TestDaskEquivalence:
    @pytest.mark.parametrize("iters", [1, 2, 3, 5])
    def test_every_iteration_matches_not_only_the_fixed_point(self, shared_dask_client, iters):
        g = GRAPHS["power_law"]()
        kw = dict(max_iterations=iters, tolerance=1e-300)
        assert_same_run(pagerank_sequential(g, **kw), pagerank_dask(g, client=shared_dask_client, **kw))

    @pytest.mark.parametrize("name", list(GRAPHS))
    def test_graph_cases(self, shared_dask_client, name):
        g = GRAPHS[name]()
        assert_same_run(pagerank_sequential(g), pagerank_dask(g, client=shared_dask_client))

    @pytest.mark.parametrize("chunk", [1, 7, 59, 60, 61, 1000, None])
    def test_chunk_sizes_around_the_node_count(self, shared_dask_client, chunk):
        g = GRAPHS["random"]()
        r = pagerank_dask(g, client=shared_dask_client, chunk_size=chunk)
        assert_same_run(pagerank_sequential(g), r)
        assert r.mode == "dask" and r.num_chunks == len(make_ranges(60, 1, chunk or -(-60 // 2)))

    def test_empty_single_and_isolated(self, shared_dask_client):
        for g in (build_graph_from_edges([], []), build_graph_from_edges([1], []), isolated_graph(9)):
            assert_same_run(pagerank_sequential(g), pagerank_dask(g, client=shared_dask_client))

    def test_all_three_modes_agree_and_match_the_exact_solution(self, shared_dask_client):
        g = generate_synthetic_graph(120, 300, seed=21, structure="power_law", isolated_fraction=0.1)
        seq = pagerank_sequential(g, **TIGHT)
        assert_same_run(seq, pagerank_multiprocessing(g, num_processes=2, chunk_size=25, **TIGHT))
        assert_same_run(seq, pagerank_dask(g, client=shared_dask_client, chunk_size=25, **TIGHT))
        assert max_diff(seq.scores, exact_pagerank(g)) < 1e-11


# --------------------------------------------------------------------------- #
# Invalid input -> meaningful errors
# --------------------------------------------------------------------------- #

BAD_DAMPING = [-0.1, 1.0, 1.5, float("nan"), float("inf"), "0.85", None, True]
BAD_ITERS = [0, -1, 2.5, True, "10", None]
BAD_TOL = [0, -1e-6, float("nan"), float("inf"), "1e-6", None]


class TestInvalidInput:
    @pytest.mark.parametrize("fn", [
        pagerank_sequential,
        lambda g, **k: pagerank_multiprocessing(g, num_processes=2, **k),
        pagerank_dask,
    ], ids=["sequential", "multiprocessing", "dask"])
    class TestEveryMode:
        @pytest.mark.parametrize("bad", [None, 5, "graph", {1: [2]}])
        def test_graph_must_be_graphdata(self, fn, bad):
            with pytest.raises(TypeError, match="GraphData"):
                fn(bad)

        @pytest.mark.parametrize("bad", BAD_DAMPING)
        def test_bad_damping(self, fn, bad):
            with pytest.raises((ValueError, TypeError), match="damping"):
                fn(isolated_graph(3), damping=bad)

        @pytest.mark.parametrize("bad", BAD_ITERS)
        def test_bad_max_iterations(self, fn, bad):
            with pytest.raises((ValueError, TypeError), match="max_iterations"):
                fn(isolated_graph(3), max_iterations=bad)

        @pytest.mark.parametrize("bad", BAD_TOL)
        def test_bad_tolerance(self, fn, bad):
            with pytest.raises((ValueError, TypeError), match="tolerance"):
                fn(isolated_graph(3), tolerance=bad)

        def test_validation_runs_even_for_empty_graph(self, fn):
            with pytest.raises(ValueError, match="damping"):
                fn(build_graph_from_edges([], []), damping=2.0)

    @pytest.mark.parametrize("bad", [0, -2, 1.5, True, "2", None])
    def test_bad_process_count(self, bad):
        with pytest.raises((ValueError, TypeError), match="num_processes"):
            pagerank_multiprocessing(isolated_graph(3), num_processes=bad)

    @pytest.mark.parametrize("bad", [0, -1, 2.5, True])
    def test_bad_chunk_size(self, bad):
        with pytest.raises((ValueError, TypeError), match="chunk_size"):
            pagerank_multiprocessing(isolated_graph(3), num_processes=2, chunk_size=bad)
        with pytest.raises((ValueError, TypeError), match="chunk_size"):
            pagerank_dask(isolated_graph(3), chunk_size=bad)

    @pytest.mark.parametrize("bad", [0, -1, 2.0, True])
    def test_bad_dask_worker_count(self, bad):
        with pytest.raises((ValueError, TypeError), match="n_workers"):
            pagerank_dask(isolated_graph(3), n_workers=bad)