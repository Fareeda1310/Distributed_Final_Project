"""Distributed graph algorithms on the FaultTolerantRunner (kill worker, retry, Stop, progress)."""
import os
import time


def chunk_task(task):
    """Returns ((worker pid, start, end), value) so the worker timeline can be drawn."""
    start = time.time()
    value = _compute(task)
    return (os.getpid(), start, time.time()), value


def _compute(task):
    kind, data, delay = task
    if delay:
        time.sleep(delay)                      # demo only: gives time to kill a worker
    if kind == "pagerank":                     # contrib (from the latest ranks) is SENT every iteration
        from graph_analytics.pagerank import _rank_range
        return list(_rank_range(*data))
    if kind == "degree":
        return [len(a) for a in data]
    from graph_analytics import bfs_single_source
    graph, sources = data
    return {s: bfs_single_source(graph, s) for s in sources}


def run(cfg, graph, sources, progress_cb=None, stop_event=None, on_timed_start=None, on_timed_end=None):
    """``on_timed_start`` / ``on_timed_end`` (optional) bracket the timed phase (after the cluster is up, before it is
    closed) so a monitor can measure CPU / memory of the computation only."""
    import graph_analytics as ga
    from graph_analytics import pagerank as pr
    from distributed_infrastructure import close_cluster, create_cluster
    from fault_tolerance import FaultTolerantRunner

    algo, p = cfg.algorithm or "pagerank", cfg.params
    kill_after, delay = p.get("kill_worker_after"), p.get("task_delay", 0.0)
    nodes, n = list(graph.node_ids), graph.num_nodes
    size = cfg.chunk_size or max(1, (len(sources) if algo == "bfs" else n) // (cfg.n_workers * 4))
    events, reports, killed = [], [], False
    count = len(range(0, n, size))
    bounds = [(s, min(s + size, n)) for s in range(0, n, size)]
    if p.get("balance_edges") and count > 1:         # equal (degree + 1) per chunk
        work, total_work, acc, cuts = [len(graph.adjacency[v]) + 1 for v in nodes], 0, 0, [0]
        total_work = sum(work)
        for i, w in enumerate(work, 1):
            acc += w
            if acc >= total_work * len(cuts) / count:
                cuts.append(i)
        bounds = [(a, b) for a, b in zip(cuts, cuts[1:] + [n]) if b > a]

    cluster, client = create_cluster(n_workers=cfg.n_workers)
    if on_timed_start:
        on_timed_start()
    t0 = time.perf_counter()
    try:
        runner = FaultTolerantRunner(client, max_retries=3, timeout=300)

        def step(tasks):
            nonlocal killed
            offset = time.perf_counter() - t0
            kill = None if kill_after is None or killed else max(0.0, kill_after - offset)
            rep = runner.run(chunk_task, tasks, scheduling=cfg.scheduling, kill_worker_after=kill,
                             progress_cb=progress_cb, stop_event=stop_event)
            killed = killed or any(e.get("event") == "worker_killed" for e in rep["events"])
            events.extend(rep["events"])
            reports.append(rep)
            return [v for _, v in rep["results"]] if rep["status"] == "completed" else None

        value, iterations = None, 0
        if algo == "pagerank":
            csr, inv, dangling = pr._setup(graph)
            scores = pr.array("d", [1.0 / n]) * n
            for iterations in range(1, 101):
                contrib, base = pr._prepare_iteration(scores, inv, dangling, n, 0.85)
                out = step([("pagerank", (s, e, csr.offsets, csr.neighbors,
                                          contrib, base, 0.85), delay) for s, e in bounds])
                if out is None:
                    break
                new = pr.array("d", [x for part in out for x in part])
                diff, scores = pr._l1_diff(new, scores), new
                if diff < 1e-6:
                    value = dict(zip(csr.node_ids, scores))
                    break
            else:
                value = dict(zip(csr.node_ids, scores))
        elif algo == "degree":
            out = step([("degree", [graph.adjacency[v] for v in nodes[s:e]], delay) for s, e in bounds])
            if out is not None:
                value = dict(zip(nodes, (d for part in out for d in part)))
        else:
            out = step([("bfs", (graph, sources[s:s + size]), delay)
                        for s in range(0, len(sources), size)])
            if out is not None:
                value = {k: v for part in out for k, v in part.items()}
        elapsed = time.perf_counter() - t0
        if on_timed_end:
            on_timed_end()
    finally:
        close_cluster(cluster, client)

    status = reports[-1]["status"]
    matches = None
    if value is not None:                      # compare with the sequential reference (outside timing)
        if algo == "pagerank":
            ref = ga.pagerank_sequential(graph).scores
            matches = max(abs(value[k] - ref[k]) for k in ref) < 1e-6
        elif algo == "degree":
            matches = value == ga.degree_centrality_sequential(graph).degree
        else:
            matches = value == ga.bfs_sequential(graph, sources).distances_by_source

    def total(key):
        return sum(r[key] for r in reports)

    return reports, events, status, elapsed, {
        "algorithm": algo, "num_nodes": n, "iterations_run": iterations or None,
        "chunk_size": size, "num_chunks": len(bounds) if algo != "bfs" else len(range(0, len(sources), size)),
        "matches_sequential": matches, "worker_killed": killed,
        "worker_failures": total("worker_failures"), "retried_tasks": total("retried_tasks")}, total
