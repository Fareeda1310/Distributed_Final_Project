import time
from ._parallel_utils import make_ranges, managed_pool, validate_parallel_params
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from .data_loading import GraphData

    
@dataclass
class BFSResult:
    distances_by_source: Dict[Any, Dict[Any, int]]
    visited_counts: Dict[Any, int]
    num_nodes: int
    num_sources: int
    mode: str  # "sequential" | "multiprocessing" | "distributed"
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None
    num_chunks: int = 1
    overhead: Dict[str, Any] = field(default_factory=dict)
	
@dataclass
class ShortestPathResult:
    paths: Dict[Tuple[Any, Any], List[Any]]
    distances: Dict[Tuple[Any, Any], int]
    num_nodes: int
    num_pairs: int
    mode: str
    num_processes: int = 1
    execution_time_seconds: float = 0.0
    chunk_size: Optional[int] = None
    num_chunks: int = 1
    overhead: Dict[str, Any] = field(default_factory=dict)

	
def bfs_single_source(graph, source):
	if not graph.has_node(source): raise KeyError("Add a Source")
	distances = {source:0}
	queue = deque([source])
	while queue:
		current = queue.popleft()
		for neighbour in graph.adjacency[current]:
			if neighbour in distances:
				continue
			else :
				distances[neighbour] = distances[current] + 1
				queue.append(neighbour)
	return distances


def shortest_path_single_pair(graph, source, target):
    if not graph.has_node(source) or not graph.has_node(target):
        raise KeyError("Unknown source or target node")
    if source == target:
        return [source]
    parent = {source: None}
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for neighbor in graph.adjacency[current]:
            if neighbor not in parent:
                parent[neighbor] = current
                if neighbor == target:
                    queue.clear()
                    break
                queue.append(neighbor)
    if target not in parent:
        return []
    path = []
    curr = target
    while curr is not None:
        path.append(curr)
        curr = parent[curr]
    path.reverse()
    return path


def shortest_path_sequential(graph: GraphData, pairs: List[Tuple[Any, Any]]) -> ShortestPathResult:
    pairs = list(pairs)
    start = time.perf_counter()
    paths = {}
    distances = {}
    for src, dst in pairs:
        path = shortest_path_single_pair(graph, src, dst)
        paths[(src, dst)] = path
        distances[(src, dst)] = len(path) - 1 if path else -1
    elapsed = time.perf_counter() - start
    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=len(pairs),
        mode="sequential",
        num_processes=1,
        execution_time_seconds=elapsed,
    )
    
    
    
    
    
def bfs_sequential(graph, sources=None):
  if sources is None:
    sources = list(graph.node_ids)
  sources = list(sources)
  start = time.perf_counter()
  distances_by_source = {}
  visited_counts = {}
  for src in sources:
    dist = bfs_single_source(graph, src)
    distances_by_source[src] = dist
    visited_counts[src] = len(dist)
  elapsed = time.perf_counter() - start
  return BFSResult(distances_by_source,visited_counts,
                  num_nodes = graph.num_nodes ,
									num_sources=len(sources) ,
									mode="sequential" ,
									num_processes=1  ,
									execution_time_seconds = elapsed )
  
  
  
  
  
  
_WORKER_GRAPH = None

def _init_worker(graph: GraphData) -> None:
    global _WORKER_GRAPH
    _WORKER_GRAPH = graph

def _bfs_chunk_task(chunk_sources: List[Any]):
    t = time.perf_counter()
    out_dist = {}
    out_counts = {}
    for src in chunk_sources:
        dist = bfs_single_source(_WORKER_GRAPH, src)
        out_dist[src] = dist
        out_counts[src] = len(dist)
    return out_dist, out_counts, time.perf_counter() - t

def _sp_chunk_task(chunk_pairs: List[Tuple[Any, Any]]):
    t = time.perf_counter()
    out_paths = {}
    out_dists = {}
    for src, dst in chunk_pairs:
        path = shortest_path_single_pair(_WORKER_GRAPH, src, dst)
        out_paths[(src, dst)] = path
        out_dists[(src, dst)] = len(path) - 1 if path else -1
    return out_paths, out_dists, time.perf_counter() - t

def bfs_multiprocessing(
    graph: GraphData,
    sources: Optional[List[Any]] = None,
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
) -> BFSResult:
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)
    if sources is None:
        sources = list(graph.node_ids)
    else:
        sources = list(sources)

    start = time.perf_counter()
    n_sources = len(sources)
    ranges = make_ranges(n_sources, num_processes, chunk_size)
    if not ranges:
        return BFSResult(
            distances_by_source={}, visited_counts={}, num_nodes=graph.num_nodes,
            num_sources=0, mode="multiprocessing", num_processes=num_processes,
            execution_time_seconds=time.perf_counter() - start, chunk_size=chunk_size, num_chunks=0,
        )

    chunks = [sources[s:e] for s, e in ranges]
    workers = min(num_processes, len(chunks))
    measured: Dict[str, float] = {}

    with managed_pool(workers, initializer=_init_worker, initargs=(graph,), stats=measured) as pool:
        t = time.perf_counter()
        results = pool.map(_bfs_chunk_task, chunks, chunksize=1)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

    distances_by_source = {}
    visited_counts = {}
    for chunk_dist, chunk_counts, _ in results:
        distances_by_source.update(chunk_dist)
        visited_counts.update(chunk_counts)

    elapsed = time.perf_counter() - start
    return BFSResult(
        distances_by_source=distances_by_source,
        visited_counts=visited_counts,
        num_nodes=graph.num_nodes,
        num_sources=n_sources,
        mode="multiprocessing",
        num_processes=num_processes,
        execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else (ranges[0][1] - ranges[0][0]),
        num_chunks=len(ranges),
        overhead={"measured": measured},
    )
    
def shortest_path_multiprocessing(
    graph: GraphData,
    pairs: List[Tuple[Any, Any]],
    num_processes: int = 4,
    chunk_size: Optional[int] = None,
) -> ShortestPathResult:
    num_processes, chunk_size = validate_parallel_params(num_processes, chunk_size)
    pairs = list(pairs)

    start = time.perf_counter()
    n_pairs = len(pairs)
    ranges = make_ranges(n_pairs, num_processes, chunk_size)
    if not ranges:
        return ShortestPathResult(
            paths={}, distances={}, num_nodes=graph.num_nodes,
            num_pairs=0, mode="multiprocessing", num_processes=num_processes,
            execution_time_seconds=time.perf_counter() - start, chunk_size=chunk_size, num_chunks=0,
        )

    chunks = [pairs[s:e] for s, e in ranges]
    workers = min(num_processes, len(chunks))
    measured: Dict[str, float] = {}

    with managed_pool(workers, initializer=_init_worker, initargs=(graph,), stats=measured) as pool:
        t = time.perf_counter()
        results = pool.map(_sp_chunk_task, chunks, chunksize=1)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t

    paths = {}
    distances = {}
    for chunk_paths, chunk_dists, _ in results:
        paths.update(chunk_paths)
        distances.update(chunk_dists)

    elapsed = time.perf_counter() - start
    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=n_pairs,
        mode="multiprocessing",
        num_processes=num_processes,
        execution_time_seconds=elapsed,
        chunk_size=chunk_size if chunk_size is not None else (ranges[0][1] - ranges[0][0]),
        num_chunks=len(ranges),
        overhead={"measured": measured},
    )


from .dask_analytics import (
    _chunk_ranges,
    _client_scope,
    _count_workers,
    _validate_dask_params,
    load_infrastructure,
)

def _dask_bfs_chunk(graph: GraphData, chunk_sources: List[Any]):
    t = time.perf_counter()
    out_dist = {}
    out_counts = {}
    for src in chunk_sources:
        dist = bfs_single_source(graph, src)
        out_dist[src] = dist
        out_counts[src] = len(dist)
    return out_dist, out_counts, time.perf_counter() - t


def _dask_sp_chunk(graph: GraphData, chunk_pairs: List[Tuple[Any, Any]]):
    t = time.perf_counter()
    out_paths = {}
    out_dists = {}
    for src, dst in chunk_pairs:
        path = shortest_path_single_pair(graph, src, dst)
        out_paths[(src, dst)] = path
        out_dists[(src, dst)] = len(path) - 1 if path else -1
    return out_paths, out_dists, time.perf_counter() - t


def bfs_dask(
    graph: GraphData,
    sources: Optional[List[Any]] = None,
    client=None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
) -> BFSResult:
    _validate_dask_params(n_workers, chunk_size)
    if sources is None:
        sources = list(graph.node_ids)
    else:
        sources = list(sources)

    n_sources = len(sources)
    if n_sources == 0:
        return BFSResult(
            distances_by_source={}, visited_counts={}, num_nodes=graph.num_nodes,
            num_sources=0, mode="distributed", num_processes=n_workers,
            execution_time_seconds=0.0, chunk_size=chunk_size, num_chunks=0,
        )

    infra = load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        ranges = _chunk_ranges(infra, n_sources, workers, chunk_size)
        chunks = [sources[s:e] for s, e in ranges]

        t = time.perf_counter()
        (graph_f,) = active.scatter([graph], broadcast=True, hash=False)
        measured["scatter_graph_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        futures = [
            infra.submit_task(active, _dask_bfs_chunk, graph_f, chunk)
            for chunk in chunks
        ]
        results = infra.gather_results(active, futures)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t
        del futures, graph_f

        distances_by_source = {}
        visited_counts = {}
        for chunk_dist, chunk_counts, _ in results:
            distances_by_source.update(chunk_dist)
            visited_counts.update(chunk_counts)

        elapsed = time.perf_counter() - start

    return BFSResult(
        distances_by_source=distances_by_source,
        visited_counts=visited_counts,
        num_nodes=graph.num_nodes,
        num_sources=n_sources,
        mode="distributed",
        num_processes=workers,
        execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges),
        overhead={"measured": measured},
    )

def shortest_path_dask(
    graph: GraphData,
    pairs: List[Tuple[Any, Any]],
    client=None,
    n_workers: int = 2,
    chunk_size: Optional[int] = None,
) -> ShortestPathResult:
    _validate_dask_params(n_workers, chunk_size)
    pairs = list(pairs)
    n_pairs = len(pairs)
    if n_pairs == 0:
        return ShortestPathResult(
            paths={}, distances={}, num_nodes=graph.num_nodes,
            num_pairs=0, mode="distributed", num_processes=n_workers,
            execution_time_seconds=0.0, chunk_size=chunk_size, num_chunks=0,
        )

    infra = load_infrastructure()
    measured: Dict[str, float] = {}
    with _client_scope(infra, client, n_workers, measured) as active:
        workers = _count_workers(infra, active)
        start = time.perf_counter()

        ranges = _chunk_ranges(infra, n_pairs, workers, chunk_size)
        chunks = [pairs[s:e] for s, e in ranges]

        t = time.perf_counter()
        (graph_f,) = active.scatter([graph], broadcast=True, hash=False)
        measured["scatter_graph_seconds"] = time.perf_counter() - t

        t = time.perf_counter()
        futures = [
            infra.submit_task(active, _dask_sp_chunk, graph_f, chunk)
            for chunk in chunks
        ]
        results = infra.gather_results(active, futures)
        measured["dispatch_wall_seconds"] = time.perf_counter() - t
        del futures, graph_f

        paths = {}
        distances = {}
        for chunk_paths, chunk_dists, _ in results:
            paths.update(chunk_paths)
            distances.update(chunk_dists)

        elapsed = time.perf_counter() - start

    return ShortestPathResult(
        paths=paths,
        distances=distances,
        num_nodes=graph.num_nodes,
        num_pairs=n_pairs,
        mode="distributed",
        num_processes=workers,
        execution_time_seconds=elapsed,
        chunk_size=ranges[0][1] - ranges[0][0],
        num_chunks=len(ranges),
        overhead={"measured": measured},
    )