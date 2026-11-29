"""
Tests on the REAL shared dataset (network_nodes.csv / network_edges.csv).

Run from the project root:

    python -m pytest graph_analytics/tests/test_real_dataset.py -v

Dataset location: ``data/financial_analytics_dataset/`` (override with the
``GRAPH_DATASET_DIR`` environment variable). If the files are missing, every
test here is SKIPPED (never faked) with an explanatory message.
"""

import csv
import math
import os
from collections import Counter
from pathlib import Path

import pytest

from graph_analytics import (
    build_graph_from_edges,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
    load_graph,
    pagerank_multiprocessing,
    pagerank_sequential,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("GRAPH_DATASET_DIR", PROJECT_ROOT / "data" / "financial_analytics_dataset"))
NODES_CSV = DATASET_DIR / "network_nodes.csv"
EDGES_CSV = DATASET_DIR / "network_edges.csv"

# Documented in the dataset's README.txt / VALIDATION.txt
EXPECTED_NODES = 20_000
EXPECTED_EDGES = 100_000

pytestmark = pytest.mark.skipif(
    not (NODES_CSV.is_file() and EDGES_CSV.is_file()),
    reason=f"Real dataset not found in {DATASET_DIR}. Place network_nodes.csv and "
           f"network_edges.csv in data/financial_analytics_dataset/ (or set GRAPH_DATASET_DIR).",
)


# --------------------------------------------------------------------------- #
# Fixtures (module scoped: the graph and the results are computed once)
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def loaded():
    return load_graph(str(NODES_CSV), str(EDGES_CSV))


@pytest.fixture(scope="module")
def graph(loaded):
    return loaded[0]


@pytest.fixture(scope="module")
def report(loaded):
    return loaded[1]


@pytest.fixture(scope="module")
def raw_edges():
    """Edge rows read independently of the loader (plain csv module)."""
    with open(EDGES_CSV, newline="", encoding="utf-8") as f:
        return [(int(r["source"]), int(r["target"]), float(r["relationship_strength"]))
                for r in csv.DictReader(f)]


@pytest.fixture(scope="module")
def dc_seq(graph):
    return degree_centrality_sequential(graph)


@pytest.fixture(scope="module")
def pr_seq(graph):
    return pagerank_sequential(graph, damping=0.85, max_iterations=100, tolerance=1e-6)


# --------------------------------------------------------------------------- #
# Dataset format and loading
# --------------------------------------------------------------------------- #

def test_expected_columns():
    with open(NODES_CSV, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["node_id", "investor_id", "investor_type"]
    with open(EDGES_CSV, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["source", "target", "relationship_strength"]


def test_node_and_edge_counts(graph, report):
    assert graph.num_nodes == EXPECTED_NODES
    assert graph.num_edges == EXPECTED_EDGES
    assert report.nodes_total_rows == EXPECTED_NODES and report.edges_total_rows == EXPECTED_EDGES
    assert graph.is_directed is False


def test_clean_load_no_rejections(report):
    assert not report.has_issues, report.summary()
    assert report.edges_loaded == EXPECTED_EDGES and report.nodes_loaded == EXPECTED_NODES


def test_no_unknown_endpoints(graph, raw_edges):
    nodes = set(graph.node_ids)
    assert all(s in nodes and t in nodes for s, t, _ in raw_edges)


def test_undirected_adjacency_representation(graph):
    assert all(len(set(nbrs)) == len(nbrs) for nbrs in graph.adjacency.values())   # no duplicate neighbours
    assert all(v not in nbrs for v, nbrs in graph.adjacency.items())              # no self-loops
    assert sum(len(a) for a in graph.adjacency.values()) == 2 * graph.num_edges   # each edge stored twice
    adjacency_sets = {v: set(n) for v, n in graph.adjacency.items()}
    assert all(v in adjacency_sets[u] for u, nbrs in adjacency_sets.items() for v in nbrs)  # symmetric


def test_every_csv_edge_present_in_both_directions(graph, raw_edges):
    adjacency_sets = {v: set(n) for v, n in graph.adjacency.items()}
    assert all(t in adjacency_sets[s] and s in adjacency_sets[t] for s, t, _ in raw_edges)


def test_relationship_strength_preserved_separately(graph, raw_edges):
    assert len(graph.edge_weights) == EXPECTED_EDGES
    assert all(graph.edge_weights[frozenset((s, t))] == w for s, t, w in raw_edges)
    assert all(math.isfinite(w) for w in graph.edge_weights.values())


def test_all_nodes_from_nodes_file_exist(graph):
    assert set(graph.adjacency) == set(graph.node_ids) == set(range(1, EXPECTED_NODES + 1))


# --------------------------------------------------------------------------- #
# Degree Centrality
# --------------------------------------------------------------------------- #

def test_degree_centrality_matches_independent_count(dc_seq, raw_edges, graph):
    counts = Counter()
    for s, t, _ in raw_edges:                       # unweighted, independent of the loader
        counts[s] += 1
        counts[t] += 1
    assert all(dc_seq.degree[n] == counts.get(n, 0) for n in graph.node_ids)
    n = graph.num_nodes
    assert all(dc_seq.centrality[v] == pytest.approx(dc_seq.degree[v] / (n - 1)) for v in graph.node_ids)
    assert sum(dc_seq.degree.values()) == 2 * graph.num_edges


def test_degree_centrality_output_valid(dc_seq, graph):
    assert len(dc_seq.centrality) == graph.num_nodes
    assert all(0.0 <= c <= 1.0 for c in dc_seq.centrality.values())
    assert len(dc_seq.top(5)) == 5


@pytest.mark.parametrize("processes,chunk", [(2, None), (4, None), (3, 1500)])
def test_degree_centrality_sequential_equals_multiprocessing(graph, dc_seq, processes, chunk):
    par = degree_centrality_multiprocessing(graph, num_processes=processes, chunk_size=chunk)
    assert par.degree == dc_seq.degree
    assert max(abs(par.centrality[v] - dc_seq.centrality[v]) for v in graph.node_ids) < 1e-12


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #

def test_pagerank_output_valid(pr_seq, graph):
    assert len(pr_seq.scores) == graph.num_nodes
    v = pr_seq.validate()
    assert v["finite_and_nonnegative"] and v["sums_to_approximately_one"]
    assert pr_seq.scores_sum == pytest.approx(1.0, abs=1e-9)
    assert pr_seq.converged and pr_seq.final_diff < 1e-6 and pr_seq.iterations_run <= 100


def test_pagerank_matches_independent_reference(pr_seq, graph):
    """Naive dict-based power iteration, written independently of the package kernel."""
    d, n = 0.85, graph.num_nodes
    pr = {v: 1.0 / n for v in graph.node_ids}
    for _ in range(pr_seq.iterations_run):          # same number of iterations -> same iterate
        new = {v: (1 - d) / n + d * sum(pr[u] / len(graph.adjacency[u]) for u in graph.adjacency[v])
               for v in graph.node_ids}
        pr = new
    assert max(abs(pr[v] - pr_seq.scores[v]) for v in graph.node_ids) < 1e-12


def test_pagerank_ignores_relationship_strength(graph, pr_seq):
    """Baseline PageRank is unweighted: replacing every weight must not change the result."""
    edges = [tuple(sorted(k)) + (1.0,) for k in graph.edge_weights]
    g2 = build_graph_from_edges(graph.node_ids, edges)
    r2 = pagerank_sequential(g2)
    # adjacency order differs, so allow float-rounding level differences only
    assert max(abs(r2.scores[v] - pr_seq.scores[v]) for v in graph.node_ids) < 1e-12


@pytest.mark.parametrize("processes,chunk", [(2, None), (4, None), (3, 1500)])
def test_pagerank_sequential_equals_multiprocessing(graph, pr_seq, processes, chunk):
    par = pagerank_multiprocessing(graph, damping=0.85, max_iterations=100, tolerance=1e-6,
                                   num_processes=processes, chunk_size=chunk)
    assert par.iterations_run == pr_seq.iterations_run and par.converged
    assert max(abs(par.scores[v] - pr_seq.scores[v]) for v in graph.node_ids) < 1e-12
    assert par.validate()["sums_to_approximately_one"]
