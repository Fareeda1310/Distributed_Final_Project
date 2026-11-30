"""
graph_analytics
===============

Member 3's independent deliverable: the Graph Analytics Engine
(Degree Centrality + PageRank; Sequential, Multiprocessing and Dask modes).

The Sequential and Multiprocessing modes use the standard library only. The
Dask mode (``dask_analytics``) uses Member 5's ``distributed_infrastructure``
package, but it is imported lazily on first use, so ``import graph_analytics``
works without Dask installed.

Public API
----------
- load_graph(nodes_path, edges_path, strict=False) -> (GraphData, GraphLoadReport)
- build_graph_from_edges(node_ids, edges, strict=False, report=None) -> GraphData
- generate_synthetic_graph(num_nodes, ...) -> GraphData   (reproducible, seeded; see graph_builder)
- degree_centrality_sequential(graph)
- degree_centrality_multiprocessing(graph, num_processes, chunk_size)
- pagerank_sequential(graph, damping, max_iterations, tolerance)
- pagerank_multiprocessing(graph, damping, max_iterations, tolerance, num_processes, chunk_size)
- degree_centrality_dask(graph, client, n_workers, chunk_size)
- pagerank_dask(graph, damping, max_iterations, tolerance, client, n_workers, chunk_size)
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
