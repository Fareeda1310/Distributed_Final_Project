# Graph Analytics Engine — Member 3

Degree Centrality and PageRank, each in **Sequential**, **Python
Multiprocessing** and **Dask** mode, implemented manually (no NetworkX). The
Sequential and Multiprocessing modes use the standard library only and import
nothing from other team members' code. The **Dask** mode (§19) is built on
Member 5's shared `distributed_infrastructure` package (cluster, scheduling,
chunking and aggregation utilities, used unchanged) and is imported lazily, so
`import graph_analytics` still works on a machine without Dask.

---

## 1. Purpose

Member 3's part of the distributed-computing project: compute node importance
on the shared financial-network graph, compare execution modes, and expose a
small API that the GUI / orchestration layer can call.

| Algorithm | Sequential | Multiprocessing | Dask |
|---|---|---|---|
| Degree Centrality | ✅ | ✅ | ✅ (`degree_centrality_dask`) |
| PageRank | ✅ | ✅ | ✅ (`pagerank_dask`) |

## 2. Folder structure

```
Your_Project/
├── graph_analytics/
│   ├── __init__.py            public API (incl. generate_synthetic_graph)
│   ├── data_loading.py        CANONICAL loader: CSV loading, validation, GraphData (adjacency lists), CSR view
│   ├── data_loader.py         deprecated alias: re-exports data_loading (no logic of its own)
│   ├── graph_builder.py       synthetic/in-memory graph builders, generate_synthetic_graph, graph_fingerprint
│   ├── degree_centrality.py   sequential + multiprocessing
│   ├── pagerank.py            sequential + multiprocessing
│   ├── dask_analytics.py      Dask mode: degree_centrality_dask, pagerank_dask (uses Member 5's package)
│   ├── _parallel_utils.py     CANONICAL helpers: require_graph, parameter validation, make_ranges, pool lifecycle, pickle timing
│   ├── parallel.py            compatibility shim: re-exports _parallel_utils (+ list-based make_chunks)
│   ├── tests/
│   │   ├── test_degree.py         Degree Centrality: formulas, edge cases, invalid input, 3-mode equivalence
│   │   ├── test_pagerank.py       PageRank: correctness, convergence, dangling nodes, kernels, 3-mode equivalence
│   │   ├── test_synthetic.py      graph construction, CSV loading, parameter validation (no dataset needed)
│   │   ├── test_real_dataset.py   tests on the real dataset (skipped if it is missing)
│   │   ├── test_dask.py           Dask correctness tests (cluster tests skipped if Dask is missing)
│   │   └── test_integration_api.py  API/import consistency, compat modules, generator reproducibility, benchmark CLI
│   ├── benchmarks/
│   │   ├── benchmark.py           real-dataset benchmark: sequential vs multiprocessing vs Dask + overhead study
│   │   ├── scaling_benchmark.py   synthetic-graph scalability benchmark (cold / warm timing)
│   │   ├── scaling_report.py      writes the per-run scaling_summary.md / scaling_comparison.md
│   │   └── results/
│   │       ├── BENCHMARK_REPORT.md    analysis of the retained runs
│   │       ├── summary.csv            all retained runs in one table (run_id, role = primary / earlier)
│   │       └── new/scaling_<timestamp>/   one folder per run: scaling_results.csv, scaling_metadata.json,
│   │                                      scaling_summary.md, scaling_comparison.md
│   ├── Graph_Demo.ipynb       demo notebook (section 10 = Dask, section 12 = scalability on synthetic graphs)
│   └── README.md              this file
├── distributed_infrastructure/    Member 5's cluster / scheduler / chunk / aggregation utilities (NOT modified)
├── test_cluster.py            Member 5's tests (NOT modified)
├── conftest.py                shared `client` fixture (built with Member 5's create_cluster/close_cluster)
├── data/
│   └── financial_analytics_dataset/   shared dataset (kept OUTSIDE the package, never modified)
└── requirements.txt           Member 5's pinned requirements (dask[distributed], numpy, pandas, psutil, matplotlib, pytest)
```

## 3. Dataset format

Only two files are used (the rest of the dataset belongs to other members):

* `network_nodes.csv` — `node_id, investor_id, investor_type` (20,000 rows)
* `network_edges.csv` — `source, target, relationship_strength` (100,000 rows)

## 4. Why the graph is undirected

The dataset documentation (`README.txt`, `DATA_DICTIONARY.txt`) states that
`network_edges.csv` holds *undirected* edges, each stored **once**. The fact
that `(2, 1)` is not repeated next to `(1, 2)` therefore does not make the
graph directed; it is just a compact storage format. The loader reconstructs
the missing direction.

## 5. Graph representation (adjacency lists)

```python
GraphData.node_ids        # [1, 2, ..., 20000]   (every node of network_nodes.csv, incl. isolated ones)
GraphData.adjacency       # {1: [2, 4898, ...], 2: [1, ...], ...}   both directions of every edge
GraphData.edge_weights    # {frozenset({1, 2}): 0.2534, ...}        relationship_strength, kept SEPARATE
GraphData.node_attributes # {1: {"investor_id": "1", "investor_type": "individual"}, ...}
```

* Each accepted edge `(u, v)` is inserted twice: `v` into `adjacency[u]` and
  `u` into `adjacency[v]`. Memory is O(N + E), neighbour lookup O(1) + O(degree).
* `relationship_strength` is preserved in `edge_weights` and is **never used**
  by the baseline algorithms (a test proves PageRank is unchanged if every
  weight is replaced by 1.0).
* **Data-quality policy** (one implementation shared by `load_graph` and
  `build_graph_from_edges`, so they cannot disagree). Nothing is dropped
  silently; everything is listed in the returned `GraphLoadReport`:

| Situation | Behaviour |
|---|---|
| Missing required column / empty file | `GraphDataError` naming the missing column(s) |
| Missing file | `FileNotFoundError` explaining where to put the dataset |
| Edge with unknown node id | edge rejected + reported (node is **not** created) |
| Self-loop | rejected + reported |
| Duplicate edge (`(u,v)` or `(v,u)`) | first kept, later ones rejected + reported |
| Invalid `relationship_strength` (empty, text, nan, inf) | edge **kept** (weights are not used), weight stored as `nan`, warning reported |
| Node row without id / duplicate node id | rejected + reported |
| Isolated node (listed in nodes file, no edges) | kept, with an empty adjacency list |

`load_graph(nodes, edges, strict=True)` raises `GraphDataError` (with file and
line number) on the first rejected row instead of recording it. The CSV files
are only ever opened for reading.

`GraphData.degree()/neighbors()` raise `KeyError` for unknown nodes rather
than silently returning 0.

## 6. Degree Centrality

```
DC(v) = degree(v) / (N − 1)
```

The fraction of the other N−1 nodes that `v` is directly connected to; always
in [0, 1] for a simple graph. Isolated nodes → 0. Empty graph → empty result.
Single-node graph → `N−1 = 0`, so the value is defined as 0.0 (no division by
zero). Unweighted.

## 7. PageRank

Each undirected edge is two reciprocal transitions; a node at `u` passes
`PR(u)/degree(u)` to each neighbour.

```
PR_new(v) = (1 − d)/N  +  d · ( D/N  +  Σ_{u ∈ neighbours(v)} PR_old(u) / degree(u) )
```

`d` = damping (default 0.85), `D` = total score of dangling nodes. Scores start
at 1/N. Iteration stops when the L1 change `Σ|PR_new − PR_old| < tolerance`
(`converged=True`) or after `max_iterations` (`converged=False`). Unweighted.

Validated parameters (invalid values raise `ValueError`/`TypeError`, nothing is
silently corrected): `0 ≤ damping < 1`, `max_iterations` positive int,
`tolerance` finite and > 0, `num_processes` positive int, `chunk_size` positive
int or `None`. `bool`, floats such as `2.0`, strings and `None` are rejected for
integer parameters. Validation also runs for empty graphs.

## 8. Dangling nodes

A dangling node has no outgoing edge. In an undirected graph out-degree equals
degree, so **dangling = isolated (degree 0)**. Its score would leak out of the
system, so every iteration the total dangling mass `D` is redistributed
uniformly over all N nodes (the `D/N` term). The total therefore stays 1 (up to
float rounding), and isolated nodes still receive a non-zero score. Tests check
this against closed-form solutions.

## 9. Sequential implementation

`degree_centrality_sequential`, `pagerank_sequential`. PageRank converts the
graph once into a compact index-based CSR view (`GraphData.to_csr()`: an
`offsets` array and a `neighbors` array) and runs the shared numeric kernel
`_rank_range(0, N, ...)` once per iteration.

## 10. Multiprocessing implementation

`degree_centrality_multiprocessing`, `pagerank_multiprocessing`. Both use an
explicit `multiprocessing.get_context("spawn")` pool, so behaviour is identical
on Windows, Linux and macOS. Workers are plain module-level functions; no
lambdas or closures are sent. The pool is closed and joined on success and
terminated and joined on error (no orphan workers). Work is split into
contiguous node-index ranges (`chunk_size` nodes each, default: one near-equal
chunk per process).

**Degree Centrality.** Each task carries only its chunk's adjacency lists (every
adjacency entry is pickled exactly once, rather than the whole graph going to
every worker) and returns the chunk's degrees. The work is O(N) and finishes in
milliseconds, so multiprocessing is expected to be much *slower* here.

**PageRank — what was investigated and changed.** The previous version pickled
the entire `{node: score}` dict into *every* task of *every* iteration. The
current design:

* The graph is sent to each worker **once**, via the pool initializer, as two
  compact `array` buffers (`offsets`, `neighbors`).
* Each iteration the parent computes `contrib[u] = PR_old(u)/degree(u)` and the
  constant `base` term, and sends each task `(start, end, contrib, base, d)`.
  `contrib` is an `array('d')` (raw bytes, 8 bytes per node). Workers return an
  `array('d')` for their own index range only.
* Sequential and multiprocessing run the **same kernel** with the same
  summation order, so results are bit-for-bit identical (not just "close").

*Measured effect on the real graph (20,000 nodes):* the per-task payload dropped
from 239,828 B (dict) to 160,089 B (array), and its pickling CPU time from
≈4.5·10⁻⁴ s to ≈1.0·10⁻⁵ s. The one-time graph payload is **not** smaller
(960 KB CSR vs 837 KB dicts) but pickles ≈30× faster. In absolute terms
pickling was never the dominant cost (see §13).

*Update - shared memory (current default for PageRank).* To avoid pickling the graph
into every worker and the contribution vector into every task, PageRank now keeps the CSR graph, the contribution vector and
the result vector in `multiprocessing.shared_memory` blocks (`_shared.py`): the parent
copies the graph once, writes `contrib` between iterations, and each task carries only
`(token, n, nnz, start, end, base, damping)`; workers write their disjoint slice of the
result in place. The barrier (`pool.map` / `gather`) still separates iterations, so
there is no concurrent write to the same memory and no locks. The Dask mode uses the
same blocks when its cluster is local (it falls back to the scatter design for a remote
cluster, or with `use_shared_memory=False`); the multiprocessing mode falls back to the
pickling design with `use_shared_memory=False` or the pure-Python kernel. Scores are
bit-identical to sequential. Cost: the mode needs all workers on one machine, and block
lifetime/cleanup is handled in `_shared.py` (blocks are always released in a `finally`).
The pickling design described above is kept as the fallback. Chunks
are balanced by node count, not by edge count, so a heavily skewed degree
distribution can cause load imbalance (see §18).

## 11. Worker synchronization

1. The parent holds the only authoritative score vector for iteration *t*.
2. It builds `contrib` and `base` from it, then dispatches all chunks with
   `pool.map(...)`, which **blocks until every chunk of iteration *t* has
   returned** — this is the barrier.
3. Workers only *read* the vector they were sent and return fresh arrays; no
   shared mutable state, so no races or locks.
4. The parent merges the returned ranges by their `start` offset (independent of
   completion order), checks convergence, and only then builds iteration *t+1*.

Therefore every worker in an iteration uses the same previous-iteration scores,
and iteration *t+1* cannot begin before iteration *t* is fully aggregated. A
mutation test (using stale scores in later iterations) makes the equivalence
tests fail, confirming that the tests exercise this property.

## 12. Benchmark metrics

`benchmarks/benchmark.py` reports, per configuration: nodes, edges, processes,
chunk size (effective) and number of chunks, sequential time, multiprocessing
time, **speedup = T_seq / T_mp**, **efficiency = speedup / processes**, max
absolute output difference and a `PASS`/`FAIL` correctness status (Degree
Centrality: identical degrees and diff ≤ 1e-12; PageRank: identical iteration
count and diff ≤ 1e-9). Times are the median of `--repeats` runs, and every
multiprocessing time includes pool start-up and shutdown. A speedup below 1
means multiprocessing was **slower**, and the summary line says so.

Graph sizes and densities come from the real dataset: `--sizes` takes the first
N nodes and the edges among them; `--edge-fractions` keeps a seeded random
fraction of the edges (lower density; may create isolated nodes).

## 13. Communication overhead — what is measured and what is not

Every overhead number carries a tag:

* **[M] measured** — a timer read directly: `pool_create_s`, `pool_shutdown_s`,
  `dispatch_wall_s` (sum of `pool.map` wall times), `worker_compute_sum_s`
  (kernel time measured *inside* workers), `parent_serial_s`, payload sizes and
  `pickle.dumps` times.
* **[E] estimated** — derived with an assumption: `steady_non_compute_s`
  (dispatch wall time minus best-case compute time `max(slowest task, total/workers)`
  for iterations 2..k; contains pickling, pipe transfer, unpickling, scheduling and
  load imbalance, so it is an **upper bound** on communication),
  `first_dispatch_non_compute_s` (the same for iteration 1, which also waits for
  workers to finish booting) and `pickle_total_s` (parent-side pickling
  extrapolated from one sampled payload; a **lower bound**).
* **[D] derived** — `overhead_vs_ideal_s = T_mp − T_seq/P`: everything that keeps
  the run from ideal speedup. It is *not* communication time.

Total wall time is never reported as communication time. The benchmark also
prints a **serialization study** (old dict design vs current arrays) and an
isolated **process start-up cost** measurement (create pool + send graph +
no-op tasks + shutdown).

*Observed mechanism:* under `spawn`, `Pool()` sends each worker its init payload
through a pipe; payloads larger than the OS pipe buffer (≈64 KB) make that write
wait until the child interpreter has booted. Worker boot therefore costs roughly
0.07 s per worker, paid serially (so ≈ linear in P) — this dominates for these
graph sizes.

**Limitations of these numbers.** pickling time excludes pipe transfer and
unpickling; on machines with fewer cores than processes the workers time-slice,
which inflates `worker_compute_sum_s` and makes the `[E]` estimates unreliable.

### Reference measurements (this repository's development sandbox)

**1 CPU core**, Python 3.12, Linux, spawn, real dataset, median of 3 runs.
These are *not* representative of a multi-core machine — rerun the benchmark on
your own computer (§17):

| Algorithm | Processes | Chunk | Seq (s) | MP (s) | Speedup | Efficiency | Max abs diff | Status |
|---|---|---|---|---|---|---|---|---|
| Degree Centrality | 1 | 20000 | 0.0022 | 0.1027 | 0.021 | 0.021 | 0 | PASS |
| Degree Centrality | 2 | 10000 | 0.0022 | 0.1714 | 0.013 | 0.006 | 0 | PASS |
| Degree Centrality | 4 | 5000 | 0.0022 | 0.3268 | 0.007 | 0.002 | 0 | PASS |
| PageRank (16 iter.) | 1 | 20000 | 0.2747 | 0.3669 | 0.749 | 0.749 | 0 | PASS |
| PageRank (16 iter.) | 2 | 10000 | 0.2747 | 0.4391 | 0.626 | 0.313 | 0 | PASS |
| PageRank (16 iter.) | 4 | 5000 | 0.2747 | 0.6118 | 0.449 | 0.112 | 0 | PASS |

Multiprocessing was **slower than sequential in every one of the 32 benchmarked
configurations** here (sizes 5K/10K/20K nodes). That is the expected outcome on a
single core, where parallelism cannot help but the overhead is still paid; it
says nothing about a multi-core machine. For PageRank at 20,000 nodes the
measured one-time costs were pool creation ≈0.06–0.21 s (grows with P) and
shutdown ≈0.01–0.06 s, against ≈0.27 s of sequential computation in total.

## 14. Installation

```bash
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
python -m pip install -r requirements.txt
```

The Sequential and Multiprocessing modes need nothing beyond the standard library
(plus `pytest` to run the tests). The **Dask** mode needs the project-root
`requirements.txt` (Member 5's: `dask[distributed]`, `numpy`, `pandas`, `psutil`):

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

Sequential/Multiprocessing were developed and run on Python 3.12 (Linux). The Dask
mode could **not** be executed in the development sandbox (no Dask, no network) - see §19
for exactly what was and was not verified, and run the Dask tests/benchmark on your
own machine (Windows / Python 3.13).

## 15. Placing the dataset

Copy the dataset folder so that these files exist (names unchanged):

```
data/financial_analytics_dataset/network_nodes.csv
data/financial_analytics_dataset/network_edges.csv
(+ investors.csv, market_daily_returns.csv, market_asset_parameters.csv, README.txt, DATA_DICTIONARY.txt, VALIDATION.txt)
```

To use another location, set the environment variable `GRAPH_DATASET_DIR`
(tests) or pass `--dataset-dir` (benchmark).

## 16. Running the tests (from the project root, e.g. the VS Code terminal)

Run them in this order (fast → slow); stop at the first failure and look at it before continuing.

```bash
# 0. collection only: proves every import resolves (a few seconds, runs nothing)
python -m pytest graph_analytics/tests --collect-only -q

# 1. fast, in-process: API consistency, compat modules, generator, benchmark CLI (~1-5 s)
python -m pytest graph_analytics/tests/test_integration_api.py -v

# 2. the two algorithm suites (start worker pools and a shared 2-worker Dask cluster; a few minutes on Windows)
python -m pytest graph_analytics/tests/test_degree.py graph_analytics/tests/test_pagerank.py -q

# 3. loading / graph construction / real dataset
python -m pytest graph_analytics/tests/test_synthetic.py graph_analytics/tests/test_real_dataset.py -q

# 4. Dask-specific tests
python -m pytest graph_analytics/tests/test_dask.py -v

# 5. everything, including Member 5's test_cluster.py
python -m pytest -q
```

On Windows use `py -m pytest ...` if `python` is not on your PATH. Test files overlap on purpose
(`test_synthetic.py` also exercises both algorithms), so counts in step 5 are larger than the sum of 1-4.

## 17. Running the benchmark

```bash
# defaults: full graph, 2 and 4 processes, 3 repeats
python -m graph_analytics.benchmarks.benchmark

# size / density / process / chunk sweeps
python -m graph_analytics.benchmarks.benchmark --sizes 5000 10000 20000 --processes 1 2 4 --chunk-sizes auto 2500
python -m graph_analytics.benchmarks.benchmark --sizes 20000 --edge-fractions 0.25 0.5 1.0 --processes 2 --skip-overhead

# only one algorithm, save the table
python -m graph_analytics.benchmarks.benchmark --algorithms pagerank --csv results.csv

# Sequential vs Multiprocessing vs Dask (Dask is ON by default; needs Dask installed)
python -m graph_analytics.benchmarks.benchmark --processes 2 4 --csv graph_analytics/benchmarks/results/benchmark_three_way.csv

# skip Dask / choose Dask worker counts independently of --processes
python -m graph_analytics.benchmarks.benchmark --no-dask
python -m graph_analytics.benchmarks.benchmark --processes 2 4 --dask-workers 2 4
```

If Dask or Member 5's package cannot be imported, the benchmark prints a note and
runs Sequential vs Multiprocessing only.

Programmatic use (the `if __name__ == "__main__":` guard is **required on
Windows** whenever the multiprocessing functions are called from a script):

```python
from graph_analytics import (load_graph, degree_centrality_sequential, degree_centrality_multiprocessing,
                             pagerank_sequential, pagerank_multiprocessing)

if __name__ == "__main__":
    graph, report = load_graph("data/financial_analytics_dataset/network_nodes.csv",
                               "data/financial_analytics_dataset/network_edges.csv")
    print(report.summary())
    dc = degree_centrality_multiprocessing(graph, num_processes=4, chunk_size=5000)
    pr = pagerank_multiprocessing(graph, damping=0.85, max_iterations=100, tolerance=1e-6, num_processes=4)
    print(pr.top(5), pr.iterations_run, pr.converged)
```

## 18. Current limitations

* The Dask mode passes its tests on **real Dask** (`dask[distributed]==2026.11.0`, Linux, Python 3.12,
  checked during the integration review - see §19). It has not been re-run on Windows / Python 3.13 by
  the reviewer.
* Three-way timing tables: `comparison.csv` in the project root (real 20K dataset, section 11 of the
  notebook) and the synthetic scaling runs in `benchmarks/results/new/`, analysed in
  `benchmarks/results/BENCHMARK_REPORT.md` and section 12 of the notebook (see §20).
* The scaling benchmarks were executed on the project laptop (Windows 11, Python 3.13, 8 physical / 16
  logical cores, 7.82 GB RAM). The unit-test suite was executed in a Linux / Python 3.12 environment during
  the review; run `python -m pytest` on Windows before submission to confirm there too.
* Multi-core measurements exist only for what is listed in §20: 20K to 500K nodes (random, power_law and
  community graphs) with 2 and 3 workers, and 2 to 6 workers for the 500K community graph. **Not measured:**
  1M nodes, densities other than average degree 10, 8 workers, non-default chunk sizes.
* Speedups are modest. PageRank, 500K nodes, community graph: multiprocessing is 1.4x to 1.7x faster on algorithm
  time but 0.91x to 0.97x end-to-end. End-to-end results differ by structure: at 3 workers multiprocessing is 0.915x
  (random), 1.021x (power_law) and 0.962x (community). power_law is the only measured PageRank configuration above 1,
  by less than the run-to-run spread, so treat it as roughly break-even. Dask is slower than Sequential at every
  measured size; Degree Centrality is slower in parallel at every measured size and worker count.
* Chunks are balanced by node count, not edge count (load imbalance possible on
  heavily skewed graphs).
* The graph, `contrib` vector and results are held in memory in each process;
  very large graphs would need a different partitioning scheme.
* Degree Centrality is far too cheap for multiprocessing to pay off at this
  scale; it is provided because the project requires it.
* PageRank is the standard unweighted version; weighted variants using
  `relationship_strength` are not implemented. Isolated-node and self-loop
  handling follow the policy table in §5.

## 19. Dask mode (built on Member 5's infrastructure)

`graph_analytics/dask_analytics.py` adds `degree_centrality_dask` and
`pagerank_dask`. The Sequential and Multiprocessing code is unchanged, and
Member 5's `distributed_infrastructure/` is used as-is (not modified, not
duplicated):

| Member 5 utility | Used for |
|---|---|
| `create_cluster` / `close_cluster` | only when no `client` is passed in |
| `get_workers_info` | number of workers → default chunking |
| `chunk_ranges` | split node indices into `(start, stop)` chunks |
| `submit_tasks` + `gather_results` | Degree Centrality: one task per chunk |
| `submit_task` + `gather_results` | PageRank: one task per chunk per iteration (Futures as arguments = task dependencies) |
| `aggregate_concat` | ordered merge of the per-chunk arrays |
| `speedup` / `efficiency` | benchmark columns |

### Usage

```python
from graph_analytics import (load_graph, degree_centrality_dask, pagerank_dask)
from distributed_infrastructure import create_cluster, close_cluster

if __name__ == "__main__":                      # required on Windows (worker processes use spawn)
    graph, _ = load_graph("data/financial_analytics_dataset/network_nodes.csv",
                          "data/financial_analytics_dataset/network_edges.csv")

    cluster, client = create_cluster(n_workers=4)    # Member 5's utility; reuse it across calls
    try:
        dc = degree_centrality_dask(graph, client=client)
        pr = pagerank_dask(graph, damping=0.85, max_iterations=100, tolerance=1e-6, client=client)
        print(dc.top(5), pr.top(5), pr.iterations_run, pr.converged)
    finally:
        close_cluster(cluster, client)

    # or let the function create/close a local cluster itself (slower: pays start-up every call)
    pr = pagerank_dask(graph, n_workers=2)
```

Parameters: `client` (active Dask client; `None` → create one with `n_workers`),
`n_workers` (only used when `client` is `None`), `chunk_size` (nodes per task; `None` → one
near-equal chunk per worker), `measure_overhead`. The functions return the same
`DegreeCentralityResult` / `PageRankResult` classes as the other modes, with
`mode == "dask"` and `num_processes` = number of Dask workers.

### Design

* **Degree Centrality**: same decomposition as multiprocessing - each task gets only its
  chunk's adjacency lists and returns that chunk's degrees; chunks are concatenated in
  order. No shared state.
* **PageRank**: the CSR graph is scattered to every worker **once**
  (`client.scatter(..., broadcast=True)`). Each iteration the parent builds the
  contribution vector, scatters it, submits one task per chunk and gathers the results;
  `gather_results` is the per-iteration **barrier** (iteration t+1 is built only after every
  chunk of iteration t is merged), so all workers read the same previous scores and nothing
  mutable is shared. The kernel (`_rank_range`), setup and convergence test are the very
  same functions the sequential mode uses, so scores and iteration counts are expected to
  match the sequential ones to ~1e-12 (typically bit-for-bit).
* **Timing semantics**: `execution_time_seconds` is the computation on an *already running*
  cluster. Cluster start-up/shutdown are not included; if the function created the cluster
  they are reported in `result.overhead["measured"]["cluster_create_seconds" / "cluster_close_seconds"]`.
  (Multiprocessing times, in contrast, include pool start-up.) The benchmark prints the
  cluster start-up cost in its own table so both views are available.

### Tests

`graph_analytics/tests/test_dask.py` (50 test cases): Dask vs Sequential on path / star /
disconnected+isolated / string-id / random graphs; chunking independence; PageRank
parameters, iteration cap, dangling mass; overhead report; function-owned cluster; real dataset
vs Sequential **and** Multiprocessing; plus cluster-free tests for empty graphs, invalid
parameters and the missing-infrastructure error message. Tests that need a cluster are
skipped (never faked) if Dask or Member 5's package is not importable.

### What has and has not been verified

* **Verified on real Dask** (integration review: Linux, Python 3.12, 1 CPU core, `dask[distributed]==2026.11.0`):
  all 202 tests under `graph_analytics/` pass, including the 50 `test_dask.py` cases that start real worker
  processes and compare Dask against Sequential (and, on the real dataset, Multiprocessing), and the 13
  `test_cluster.py` tests of Member 5's infrastructure (`python -m pytest` from the project root).
  `test_cluster.py` needs a `client` fixture, which is provided by `conftest.py` in the project root.
* **Not verified by the reviewer**: Windows / Python 3.13 execution (the demo notebook's original saved outputs
  come from a Windows 11 / Python 3.13 run on the project owner's machine; the provenance of `comparison.csv`
  is not recorded in the file), and any timing on a multi-core machine. Run the benchmark there before quoting speedups.
* **Saved results**: `comparison.csv` (project root, three-way, one configuration per algorithm) and
  `graph_analytics/benchmarks/results/new/` (synthetic scaling runs, one folder per run; see §20).
  Timings depend on the machine; do not quote one machine's numbers as a general result.

## 20. Scalability benchmark on synthetic graphs (`benchmarks/scaling_benchmark.py`)

`benchmark.py` works on the real 20K-node dataset only. `scaling_benchmark.py` generates a
reproducible synthetic graph (`generate_synthetic_graph(n, avg_degree=10, seed=42)`, structure `random`,
`power_law` or `community`) so the three modes can be compared on larger graphs.

### Methodology

* **Identical input**: one graph per size is generated once and given to every mode; the SHA-256
  `graph_fingerprint` is stored in every CSV row. Sequential always runs first (baseline + reference).
* **Two measurements per configuration**, defined the same way for both parallel modes (full definitions in the
  header of `benchmarks/scaling_benchmark.py`):
  * **Cold** - a fresh Pool / Dask cluster is created, used once and closed inside the measurement:
    `cold_startup_s`, `cold_exec_s`, `cold_shutdown_s`, `cold_total_s`. **Use `speedup_cold` for end-to-end,
    like-for-like claims.**
  * **Warm** - the workers already exist before the measured window: `warm_exec_median_s` (min / max also
    stored), `warm_total_s`. `speedup_warm` shows what the parallel mode achieves if start-up were free.
  * Sequential owns no resources, so its start-up / shutdown are blank and one set of repeats serves both.
* Median of `--repeats`, `speedup = T_seq / T_mode` (below 1 = slower than Sequential), `efficiency = speedup / workers`.
* Every row records max |difference| vs sequential (PageRank also requires the same iteration count; Degree
  Centrality also requires identical integer degrees) and `PASS`/`FAIL`.
* Each run writes into its own new folder `results/new/scaling_<timestamp>/`, so nothing is overwritten. Rows are
  written to the CSV as soon as they are measured, so an out-of-memory kill keeps finished work.
* Safety: `--dry-run` prints the plan and a **heuristic** peak-memory estimate (~630 bytes/node for the graph at
  average degree 10); a size whose estimate exceeds ~85 percent of the currently available RAM is skipped unless
  `--force`. Worker counts >= the physical core count need `--allow-saturation`. Dask workers get 1 GB each by
  default (Member 5's setting); change with `--dask-memory-limit`.

### Commands

Run from the project root in a normal terminal (not inside Jupyter). Close browsers/IDEs for the large sizes.
Check a plan first with `--dry-run` (prints the estimate, runs nothing). Results go to
`graph_analytics/benchmarks/results/new/` by default; `--output-dir` changes the base directory.

```powershell
# plan only
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 500000 --workers 2 3 4 5 6 --structure community --repeats 5 --dry-run

# examples (the kinds of runs that were retained)
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 20000 --workers 2 3 --repeats 5
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 250000 --workers 2 3 --structure power_law --repeats 5
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 500000 --workers 2 3 4 5 6 --structure community --repeats 5

# only one parallel mode / one algorithm / chunk-size sweep (Sequential always runs as the baseline)
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 100000 --workers 4 --modes multiprocessing
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 100000 --workers 4 --algorithms pagerank --chunk-sizes auto 5000 25000

# 8 workers = every physical core: only deliberately, nothing else running
python -m graph_analytics.benchmarks.scaling_benchmark --sizes 100000 --workers 8 --allow-saturation
```

Outputs (one folder per run): `scaling_results.csv` (one row per algorithm / mode / workers / chunk; columns in
`scaling_benchmark.COLUMNS`), `scaling_metadata.json` (system info, arguments, graph sizes + fingerprints, Dask
cluster / pool create and close times), and the generated `scaling_summary.md` and `scaling_comparison.md`.

### Retained results (what was actually measured)

13 runs from 2026-12-02, all in `benchmarks/results/new/`:

| Nodes | Structure | Workers | Repeats |
|---|---|---|---|
| 20,000 | random | 2, 3 | 5 (one earlier PageRank run: 1) |
| 50,000 / 100,000 | random | 2, 3 | 5 |
| 250,000 / 500,000 | random, power_law, community | 2, 3 | 5 |
| 500,000 | community | 2, 3, 4, 5, 6 | 5 |

Average degree 10, seed 42, Degree Centrality and PageRank in all three modes; 122 result rows, all `PASS` (max
absolute difference 0.0). **Not measured:** 1,000,000 nodes, densities other than 10, 8 workers, non-default chunk
sizes. `benchmarks/results/summary.csv` combines all runs (`role` = `primary` for the latest run with the most
repeats of each size / structure / algorithm, `earlier` otherwise); `benchmarks/results/BENCHMARK_REPORT.md`
analyses the primary runs, and section 12 of the notebook plots them (`load_new_results()` reads the run folders
directly). Headline (PageRank, 500K nodes, community graph): multiprocessing speedup_warm 1.36 to 1.70 but
speedup_cold 0.91 to 0.97; Dask speedup_warm 0.75 to 0.81 and speedup_cold 0.39 to 0.44 (Dask cluster start-up about 1.3 to 1.6 s).
Other structures at 500K nodes, 3 workers: multiprocessing speedup_cold is 0.915 (random), 1.021 (power_law) and 0.962
(community); power_law is the only measured PageRank configuration above 1 (see the report, section 6).
Degree Centrality: parallel slower in all measured cases.

## 21. Which module is canonical (loader and parallel helpers)

| Purpose | Canonical module | Compatibility module | Relationship |
|---|---|---|---|
| CSV loading, `GraphData`, `load_graph`, CSR view | `data_loading.py` | `data_loader.py` | `data_loader` only re-exports the `data_loading` objects (same classes, same functions) and emits a `DeprecationWarning`. Nothing in the project imports it. |
| validation, partitioning, pool lifecycle, `require_graph` | `_parallel_utils.py` | `parallel.py` | `parallel.py` was an older, weaker copy of `_parallel_utils`; it now re-exports the canonical helpers and keeps `make_chunks`, which has no equivalent. Nothing in the project imports it. |

`require_graph(graph)` is called first by every public entry point (sequential, multiprocessing and Dask, both
algorithms) and raises `TypeError("graph must be a GraphData instance, got ...")`, so a wrong object fails
immediately instead of deep inside a worker. `tests/test_integration_api.py` pins this structure (the aliases must
stay aliases).

### Status of this integration step

* Verified in the review sandbox (Linux, Python 3.12, **1 CPU core**): all 829 tests collect; the new
  `test_integration_api.py` (47 tests) passes; the validation / edge-case classes (`TestInvalidInput`,
  `TestEdgeCases`, `TestDanglingAndEdgeCases`, 132 tests) pass; one tiny smoke run of the scaling benchmark
  (3,000 nodes, 2 workers, 1 repeat, all three modes) produced identical results in all modes.
* The 1-core sandbox timings are not meaningful for speedup; the speedup figures quoted in §20 come from the
  project laptop. Not run anywhere: the configurations listed as "not measured" in §20.

---

## 22. Graph Traversal Engine — Member 2 (BFS & Shortest Path)

Implemented in `graph_analytics/traversal.py` and `graph_analytics/graph_builder.py` (`generate_graph`), integrated into `graph_analytics/__init__.py` and compatible with `performance.adapters.record_from_graph_result`.

| Operation | Sequential | Multiprocessing | Dask |
|---|---|---|---|
| BFS (multi-source) | `bfs_sequential` | `bfs_multiprocessing` | `bfs_dask` |
| Shortest Path (multi-pair) | `shortest_path_sequential` | `shortest_path_multiprocessing` | `shortest_path_dask` |

* **Graph generator (`generate_graph`)**: builds reproducible seeded undirected `GraphData` instances (1-based IDs) for configurable `num_nodes` and `density` in `[0.0, 1.0]`.
* **Parallel & distributed decomposition**: splits deduplicated `sources` / `pairs` into chunks using `make_ranges` / `chunk_ranges`. In `multiprocessing`, the graph is sent once per worker via `_init_worker` (and supports caller-owned warm `pool=...`); in Dask, `traversal.py` lazily loads `distributed_infrastructure` directly (no private imports from `dask_analytics.py`), scatters the graph once via `client.scatter(..., broadcast=True)`, and executes tasks via `submit_task` / `gather_results`.
* **Result objects & overhead**: `BFSResult` and `ShortestPathResult` expose `mode`, `num_processes`, `execution_time_seconds`, `chunk_size`, `num_chunks`, and `overhead` (`measured` worker compute sums, `scatter_graph_seconds`, `pool_create/shutdown`, optional `pickle_cost` payloads; `estimated` `communication_overhead_seconds`, `worker_utilization`, `exec_only_seconds`, `total_wall_seconds`).
* **Tests**: `python -m pytest graph_analytics/tests/test_traversal.py -v` (verifies `generate_graph`, `require_graph`, independent reference BFS/SP oracle, disconnected/unknown-node edge cases, duplicate deduplication, overhead metrics, warm pool reuse, real dataset sample, performance adapter, and `ExperimentManager` integration).

### Reproducible Benchmark (`traversal_benchmark.py`)

Run from the project root:

```powershell
python -m graph_analytics.benchmarks.traversal_benchmark
```

Outputs are saved to `graph_analytics/benchmarks/results/traversal/traversal_results.csv` and `traversal_metadata.json`.
Measured on `Windows-10-10.0.19045-SP0` (Python `3.14.0`, 8 logical CPUs), `seed=42`, `workers=2`. Every graph uses the exact same `graph_fingerprint`:
* `500_d0.05` (500 nodes, 6,237 edges): `89bad376fc3269bf840b123069eb2e074f2aa7dc203a60badbc9b81c9dfaacfd`
* `500_d0.2` (500 nodes, 24,950 edges): `aea3d954c7a6f3e50689085b234b2c82747c49e6bfb3b0de01283195fb834c04`
* `2000_d0.02` (2,000 nodes, 39,980 edges): `438bd0361de2e2804644553c0f9280a5f9890298692bf0bab87c52e57b59188a`

To compare `multiprocessing` and `distributed` (Dask) fairly (like-for-like), the benchmark reports **both** `exec_only` (warm execution excluding process/cluster start-up) and `total_wall` (cold execution including `init` start-up + shutdown; Dask `LocalCluster` lifecycle = `2.655562 + 0.152880 = 2.808442 s`).

#### BFS (100 source nodes)

| Graph | Mode | Workers | Exec Only (s) | Init (s) | Total Wall (s) | Speedup (Exec / Total) | Eff (Exec) | Comm Overhead (s) | Worker Util | Peak RAM (MB) | 3-way match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `500_d0.05` | sequential | 1 | 0.081572 | 0.000000 | 0.081572 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 297.04 | PASS |
| `500_d0.05` | multiprocessing_cold | 2 | 0.057971 | 1.704507 | 1.762478 | 1.407 / 0.046 | 0.704 | 0.005631 | 0.785 | 386.99 | PASS |
| `500_d0.05` | multiprocessing_warm | 2 | 0.044245 | 0.000000 | 0.044245 | 1.844 / 1.844 | 0.922 | 0.006258 | 0.841 | 301.92 | PASS |
| `500_d0.05` | distributed | 2 | 0.438641 | 2.808442 | 3.247083 | 0.186 / 0.025 | 0.093 | 0.396446 | 0.094 | 311.89 | PASS |
| `500_d0.2` | sequential | 1 | 0.368201 | 0.000000 | 0.368201 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 345.83 | PASS |
| `500_d0.2` | multiprocessing_cold | 2 | 0.180474 | 1.620851 | 1.801326 | 2.040 / 0.204 | 1.020 | 0.019982 | 0.841 | 448.32 | PASS |
| `500_d0.2` | multiprocessing_warm | 2 | 0.161728 | 0.000000 | 0.161728 | 2.277 / 2.277 | 1.138 | 0.005080 | 0.915 | 347.84 | PASS |
| `500_d0.2` | distributed | 2 | 0.331749 | 2.808442 | 3.140191 | 1.110 / 0.117 | 0.555 | 0.124731 | 0.618 | 364.41 | PASS |
| `2000_d0.02` | sequential | 1 | 0.836304 | 0.000000 | 0.836304 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 383.79 | PASS |
| `2000_d0.02` | multiprocessing_cold | 2 | 0.349444 | 1.728189 | 2.077633 | 2.393 / 0.403 | 1.197 | 0.028784 | 0.917 | 506.50 | PASS |
| `2000_d0.02` | multiprocessing_warm | 2 | 0.381422 | 0.000000 | 0.381422 | 2.193 / 2.193 | 1.096 | 0.030527 | 0.892 | 400.98 | PASS |
| `2000_d0.02` | distributed | 2 | 0.522097 | 2.808442 | 3.330539 | 1.602 / 0.251 | 0.801 | 0.191080 | 0.628 | 439.50 | PASS |

#### Shortest Path (5,000 unique `(source, target)` pairs)

| Graph | Mode | Workers | Exec Only (s) | Init (s) | Total Wall (s) | Speedup (Exec / Total) | Eff (Exec) | Comm Overhead (s) | Worker Util | Peak RAM (MB) | 3-way match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `500_d0.05` | sequential | 1 | 0.026864 | 0.000000 | 0.026864 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 313.27 | PASS |
| `500_d0.05` | multiprocessing_cold | 2 | 0.044599 | 2.004414 | 2.049013 | 0.602 / 0.013 | 0.301 | 0.027681 | 0.336 | 401.14 | PASS |
| `500_d0.05` | multiprocessing_warm | 2 | 0.025921 | 0.000000 | 0.025921 | 1.036 / 1.036 | 0.518 | 0.007549 | 0.648 | 317.47 | PASS |
| `500_d0.05` | distributed | 2 | 0.146466 | 2.808442 | 2.954908 | 0.183 / 0.009 | 0.092 | 0.121538 | 0.141 | 323.21 | PASS |
| `500_d0.2` | sequential | 1 | 0.091608 | 0.000000 | 0.091608 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 361.27 | PASS |
| `500_d0.2` | multiprocessing_cold | 2 | 0.073302 | 1.923954 | 1.997256 | 1.250 / 0.046 | 0.625 | 0.032399 | 0.518 | 454.88 | PASS |
| `500_d0.2` | multiprocessing_warm | 2 | 0.050823 | 0.000000 | 0.050823 | 1.803 / 1.803 | 0.901 | 0.004852 | 0.812 | 355.17 | PASS |
| `500_d0.2` | distributed | 2 | 0.217868 | 2.808442 | 3.026310 | 0.421 / 0.030 | 0.210 | 0.158473 | 0.265 | 366.98 | PASS |
| `2000_d0.02` | sequential | 1 | 0.055145 | 0.000000 | 0.055145 | 1.000 / 1.000 | 1.000 | 0.000000 | — | 412.46 | PASS |
| `2000_d0.02` | multiprocessing_cold | 2 | 0.033900 | 1.651855 | 1.685755 | 1.627 / 0.033 | 0.813 | 0.013124 | 0.580 | 528.27 | PASS |
| `2000_d0.02` | multiprocessing_warm | 2 | 0.026588 | 0.000000 | 0.026588 | 2.074 / 2.074 | 1.037 | 0.006508 | 0.733 | 413.74 | PASS |
| `2000_d0.02` | distributed | 2 | 0.178633 | 2.808442 | 2.987075 | 0.309 / 0.019 | 0.154 | 0.158298 | 0.106 | 437.52 | PASS |

* **Key observations**:
  * **Like-for-like comparison (`exec_only` vs `total_wall`)**: When process/cluster start-up is separated from computation, `multiprocessing` is faster than Dask in both `exec_only` and `total_wall` across all 6 configurations, because Dask pays per-call `scatter_graph` (`0.030–0.121 s`) and scheduler/RPC communication overhead (`0.122–0.396 s`).
  * **BFS**: On `2000_d0.02`, `exec_only` achieves **2.19x** (`multiprocessing_warm`, 89.2% worker utilization) and **1.60x** (`distributed`, 62.8% worker utilization). Cold end-to-end runs remain slower than sequential (`0.40x` and `0.25x`) because `spawn` pool (`1.73 s`) and Dask cluster (`2.81 s`) startup dominate a sub-second compute phase.
  * **Shortest Path (5,000 pairs)**: Early termination on reaching `target` keeps sequential execution fast (`0.027–0.092 s`). Warm `multiprocessing` speeds up `500_d0.2` (**1.80x**, 81.2% utilization) and `2000_d0.02` (**2.07x**, 73.3% utilization), whereas Dask (`0.146–0.218 s` `exec_only`) remains overhead-bound (`10.6–26.5%` worker utilization). Every configuration passed 3-way output equivalence (`PASS`).
