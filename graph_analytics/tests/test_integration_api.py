"""
Integration / API-consistency tests (fast, almost entirely in-process).

Run from the project root::

    python -m pytest graph_analytics/tests/test_integration_api.py -v

What they protect against
-------------------------
* the ``ImportError: cannot import name 'require_graph'`` class of break: every name the package,
  the tests and the benchmark import must exist (``TestPublicApi``);
* ``require_graph`` semantics (``TestRequireGraph``);
* the two compatibility modules (``parallel.py``, ``data_loader.py``) staying thin aliases of the
  canonical implementations instead of drifting into second copies (``TestCompatibilityModules``);
* reproducible synthetic graph generation, which the benchmark's "identical input for every mode"
  claim depends on (``TestSyntheticGenerator``);
* the scaling benchmark's safety features and a tiny real run (``TestScalingBenchmarkCli``; the
  only test that starts worker processes, 2 of them, on a 300-node graph; no Dask cluster).
"""

import importlib
import sys
import warnings

import pytest

import graph_analytics
from graph_analytics import (
    GraphData,
    GraphDataError,
    build_graph_from_edges,
    generate_synthetic_graph,
)
from graph_analytics import _parallel_utils as pu
from graph_analytics.graph_builder import edge_list, graph_fingerprint, isolated_graph, star_graph


# --------------------------------------------------------------------------- #
# Public API / imports
# --------------------------------------------------------------------------- #

class TestPublicApi:
    def test_every_name_in_all_is_importable(self):
        for name in graph_analytics.__all__:
            assert hasattr(graph_analytics, name), f"graph_analytics.__all__ lists missing name {name!r}"

    def test_generate_synthetic_graph_is_exported(self):
        assert "generate_synthetic_graph" in graph_analytics.__all__

    @pytest.mark.parametrize("name", [
        "require_graph", "require_positive_int", "require_finite_number", "validate_parallel_params",
        "make_ranges", "managed_pool", "pickle_cost", "noop",
    ])
    def test_parallel_utils_exports_what_the_project_imports(self, name):
        assert callable(getattr(pu, name))

    def test_algorithm_modules_import_cleanly(self):
        for module in ("graph_analytics.degree_centrality", "graph_analytics.pagerank",
                       "graph_analytics.dask_analytics", "graph_analytics.benchmarks.benchmark",
                       "graph_analytics.benchmarks.scaling_benchmark"):
            importlib.import_module(module)


# --------------------------------------------------------------------------- #
# require_graph
# --------------------------------------------------------------------------- #

class TestRequireGraph:
    def test_returns_the_same_object_for_graphdata(self):
        g = isolated_graph(3)
        assert pu.require_graph(g) is g

    def test_accepts_empty_graph(self):
        g = build_graph_from_edges([], [])
        assert pu.require_graph(g) is g

    @pytest.mark.parametrize("bad", [None, 5, 2.5, "graph", {1: [2]}, [1, 2], (1, 2), object()])
    def test_rejects_everything_else_with_a_clear_type_error(self, bad):
        with pytest.raises(TypeError, match="GraphData") as info:
            pu.require_graph(bad)
        assert type(bad).__name__ in str(info.value)


# --------------------------------------------------------------------------- #
# Compatibility modules
# --------------------------------------------------------------------------- #

class TestCompatibilityModules:
    def test_parallel_module_reexports_the_canonical_helpers(self):
        from graph_analytics import parallel
        for name in ("make_ranges", "managed_pool", "pickle_cost", "require_graph",
                     "require_positive_int", "require_finite_number", "validate_parallel_params"):
            assert getattr(parallel, name) is getattr(pu, name), f"parallel.{name} is a second copy"

    def test_parallel_make_chunks_matches_make_ranges(self):
        from graph_analytics.parallel import make_chunks
        items = list(range(11))
        for processes, chunk in [(1, None), (3, None), (4, 2), (2, 100), (8, None)]:
            ranges = pu.make_ranges(len(items), processes, chunk)
            assert make_chunks(items, processes, chunk) == [items[s:e] for s, e in ranges]
        assert make_chunks([], 4) == []

    def test_parallel_validate_returns_validated_values(self):
        from graph_analytics.parallel import validate_parallel_params
        assert validate_parallel_params(4, None) == (4, None)
        assert validate_parallel_params(2, 10) == (2, 10)
        with pytest.raises(TypeError):
            validate_parallel_params(True, None)
        with pytest.raises(ValueError):
            validate_parallel_params(0, None)

    def test_data_loader_is_a_deprecated_alias_of_data_loading(self):
        sys.modules.pop("graph_analytics.data_loader", None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            legacy = importlib.import_module("graph_analytics.data_loader")
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)
        canonical = importlib.import_module("graph_analytics.data_loading")
        for name in ("GraphData", "GraphDataError", "GraphLoadReport", "CSRGraph", "build_graph_from_edges",
                     "load_graph", "REQUIRED_NODE_COLUMNS", "REQUIRED_EDGE_COLUMNS"):
            assert getattr(legacy, name) is getattr(canonical, name), f"data_loader.{name} is a second copy"

    def test_package_uses_the_canonical_loader(self):
        from graph_analytics import data_loading
        assert graph_analytics.load_graph is data_loading.load_graph
        assert graph_analytics.GraphData is data_loading.GraphData


# --------------------------------------------------------------------------- #
# Synthetic graph generation (the benchmark's input)
# --------------------------------------------------------------------------- #

class TestSyntheticGenerator:
    def test_same_arguments_give_the_identical_graph(self):
        a = generate_synthetic_graph(500, avg_degree=6, seed=7)
        b = generate_synthetic_graph(500, avg_degree=6, seed=7)
        assert graph_fingerprint(a) == graph_fingerprint(b)
        # compare endpoints only: unweighted edges carry nan weights and nan != nan
        assert [(u, v) for u, v, _ in edge_list(a)] == [(u, v) for u, v, _ in edge_list(b)]

    def test_different_seed_gives_a_different_graph(self):
        a = generate_synthetic_graph(500, avg_degree=6, seed=7)
        b = generate_synthetic_graph(500, avg_degree=6, seed=8)
        assert graph_fingerprint(a) != graph_fingerprint(b)

    @pytest.mark.parametrize("structure", ["random", "power_law", "community"])
    def test_graph_is_simple_and_symmetric(self, structure):
        g = generate_synthetic_graph(300, avg_degree=6, structure=structure, seed=5)
        assert g.num_nodes == 300
        for u in g.node_ids:
            neighbours = g.adjacency[u]
            assert u not in neighbours                       # no self-loops
            assert len(set(neighbours)) == len(neighbours)   # no duplicate edges
            for v in neighbours:
                assert u in g.adjacency[v]                   # undirected
        assert sum(len(g.adjacency[u]) for u in g.node_ids) == 2 * g.num_edges

    def test_exact_edge_count_and_average_degree(self):
        assert generate_synthetic_graph(100, num_edges=300, seed=1).num_edges == 300
        g = generate_synthetic_graph(1000, avg_degree=10, seed=1)
        assert g.num_edges == 5000

    def test_isolated_fraction_creates_dangling_nodes(self):
        g = generate_synthetic_graph(200, avg_degree=6, isolated_fraction=0.25, seed=3)
        assert sum(1 for v in g.node_ids if not g.adjacency[v]) >= 50

    @pytest.mark.parametrize("n, edges", [(0, 0), (1, 0), (2, 1)])
    def test_tiny_sizes(self, n, edges):
        g = generate_synthetic_graph(n, **({} if n < 2 else {"num_edges": 1}))
        assert (g.num_nodes, g.num_edges) == (n, edges)

    @pytest.mark.parametrize("kwargs, exc", [
        ({"num_nodes": -1}, ValueError),
        ({"num_nodes": 1.5}, TypeError),
        ({"num_nodes": 10, "structure": "nope"}, ValueError),
        ({"num_nodes": 10, "num_edges": 3, "density": 0.5}, ValueError),
        ({"num_nodes": 10, "num_edges": 10 ** 6}, GraphDataError),
    ])
    def test_invalid_arguments_raise(self, kwargs, exc):
        with pytest.raises(exc):
            generate_synthetic_graph(**kwargs)

    def test_fingerprint_depends_on_structure(self):
        assert graph_fingerprint(star_graph(5)) != graph_fingerprint(isolated_graph(6))


# --------------------------------------------------------------------------- #
# Scaling benchmark: safety features and one tiny real run
# --------------------------------------------------------------------------- #

class TestScalingBenchmarkCli:
    @pytest.fixture
    def sb(self):
        return importlib.import_module("graph_analytics.benchmarks.scaling_benchmark")

    def test_dry_run_writes_nothing_and_returns_zero(self, sb, tmp_path, capsys):
        code = sb.main(["--sizes", "20000", "1000000", "--workers", "2", "--allow-saturation",
                        "--dry-run", "--output-dir", str(tmp_path)])
        assert code == 0
        assert "nothing generated or executed" in capsys.readouterr().out
        assert not list(tmp_path.iterdir())

    def test_memory_estimate_grows_with_size_and_workers(self, sb):
        small = sb.estimate_peak_gb(20_000, 10, 2)
        assert sb.estimate_peak_gb(1_000_000, 10, 2) > sb.estimate_peak_gb(100_000, 10, 2) > small
        assert sb.estimate_peak_gb(100_000, 10, 6) > sb.estimate_peak_gb(100_000, 10, 2)

    def test_worker_count_at_physical_cores_needs_explicit_flag(self, sb, capsys):
        physical = sb.system_info().get("physical_cpus") or 1
        assert sb.main(["--workers", str(physical), "--dry-run"]) == 2
        assert "allow-saturation" in capsys.readouterr().out

    def test_existing_results_are_never_overwritten(self, sb, tmp_path, capsys):
        existing = tmp_path / "keep.csv"
        existing.write_text("precious")
        code = sb.main(["--sizes", "100", "--workers", "1", "--allow-saturation", "--output", str(tmp_path / "keep")])
        assert code == 2
        assert existing.read_text() == "precious"

    def test_tiny_sequential_vs_multiprocessing_run(self, sb, tmp_path):
        import csv
        code = sb.main(["--sizes", "300", "--workers", "2", "--repeats", "1", "--modes", "multiprocessing",
                        "--allow-saturation", "--output-dir", str(tmp_path)])
        assert code == 0
        (run_dir,) = list(tmp_path.glob("scaling_*"))                # one fresh folder per run
        rows = list(csv.DictReader(open(run_dir / "scaling_results.csv", encoding="utf-8")))
        assert {(r["algorithm"], r["mode"]) for r in rows} == {
            ("degree", "sequential"), ("degree", "multiprocessing"),
            ("pagerank", "sequential"), ("pagerank", "multiprocessing")}
        assert all(r["correct"] == "PASS" for r in rows)
        assert len({r["fingerprint"] for r in rows}) == 1           # identical input for every mode
        assert list(rows[0]) == sb.COLUMNS
        mp = [r for r in rows if r["mode"] == "multiprocessing"]
        for r in mp:   # cold total covers start-up + algorithm + shutdown, so it is at least the algorithm time
            assert float(r["cold_total_s"]) >= float(r["cold_exec_s"]) > 0
        assert (run_dir / "scaling_metadata.json").exists()
