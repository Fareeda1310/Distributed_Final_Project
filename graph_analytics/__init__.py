"""
graph_analytics
===============

Graph Analytics & Traversal Engine (Members 2 & 3):
- Member 3: Degree Centrality + PageRank (Sequential, Multiprocessing, and Dask modes)
- Member 2: BFS + Shortest Path (Sequential, Multiprocessing, and Dask/distributed modes)

The Sequential and Multiprocessing modes use the standard library only. The
Dask modes (``dask_analytics`` and ``traversal``) use Member 5's
``distributed_infrastructure`` package, imported lazily on first use so
``import graph_analytics`` works without Dask installed.

Public API
----------
- load_graph(nodes_path, edges_path, strict=False) -> (GraphData, GraphLoadReport)
- build_graph_from_edges(node_ids, edges, strict=False, report=None) -> GraphData
- generate_synthetic_graph(num_nodes, ...) -> GraphData   (reproducible, seeded; see graph_builder)
- generate_graph(num_nodes, density=0.2, seed=None) -> GraphData
- degree_centrality_sequential(graph)
- degree_centrality_multiprocessing(graph, num_processes, chunk_size)
- pagerank_sequential(graph, damping, max_iterations, tolerance)
- pagerank_multiprocessing(graph, damping, max_iterations, tolerance, num_processes, chunk_size)
- degree_centrality_dask(graph, client, n_workers, chunk_size)
- pagerank_dask(graph, damping, max_iterations, tolerance, client, n_workers, chunk_size)
- bfs_single_source(graph, source)
- shortest_path_single_pair(graph, source, target)
- bfs_sequential(graph, sources=None)
- bfs_multiprocessing(graph, sources=None, num_processes=4, chunk_size=None, measure_overhead=False, pool=None)
- bfs_dask(graph, sources=None, client=None, n_workers=2, chunk_size=None, measure_overhead=False)
- shortest_path_sequential(graph, pairs)
- shortest_path_multiprocessing(graph, pairs, num_processes=4, chunk_size=None, measure_overhead=False, pool=None)
- shortest_path_dask(graph, pairs, client=None, n_workers=2, chunk_size=None, measure_overhead=False)
"""

from .dask_analytics import degree_centrality_dask, pagerank_dask
from .data_loading import (
    GraphData,
    GraphDataError,
    GraphLoadReport,
    build_graph_from_edges,
    load_graph,
)
from .graph_builder import generate_synthetic_graph
from .degree_centrality import (
    DegreeCentralityResult,
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
)
from .pagerank import (
    PageRankResult,
    pagerank_multiprocessing,
    pagerank_sequential,
)



from .graph_builder import generate_graph
from .traversal import (
    BFSResult,
    ShortestPathResult,
    bfs_single_source,
    shortest_path_single_pair,
    bfs_sequential,
    bfs_multiprocessing,
    bfs_dask,
    shortest_path_sequential,
    shortest_path_multiprocessing,
    shortest_path_dask,
)
__all__ = [
    "GraphData",
    "GraphDataError",
    "GraphLoadReport",
    "build_graph_from_edges",
    "load_graph",
    "generate_synthetic_graph",
    "DegreeCentralityResult",
    "degree_centrality_sequential",
    "degree_centrality_multiprocessing",
    "PageRankResult",
    "pagerank_sequential",
    "pagerank_multiprocessing",
    "degree_centrality_dask",
    "pagerank_dask",
    "generate_graph",
    "BFSResult",
    "ShortestPathResult",
    "bfs_single_source",
    "shortest_path_single_pair",
    "bfs_sequential",
    "bfs_multiprocessing",
    "bfs_dask",
    "shortest_path_sequential",
    "shortest_path_multiprocessing",
    "shortest_path_dask"
]
