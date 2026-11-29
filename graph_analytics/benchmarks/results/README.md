# Saved benchmark results

| File | What it is |
|---|---|
| `benchmark_seq_mp_sandbox.txt` / `.csv` | **Sequential vs Multiprocessing**, real dataset (5,000 and 20,000 nodes), 2 and 4 processes, median of 3 runs, `--no-dask`. Measured in the development sandbox: **Linux, Python 3.12, 1 CPU core**. With one core no parallel speed-up is possible, so multiprocessing being slower than sequential in all 8 configurations is expected and says nothing about a multi-core machine. Outputs matched in all 8 (max abs diff 0). |

## Dask results: NOT included (not measured yet)

Dask could not be installed in the sandbox (no network), so **no Dask timing was
measured**. Any Dask number seen elsewhere in this repository that comes from the
sandbox's stand-in is meaningless and must not be quoted. To produce the real
three-way table on your machine (Windows / Python 3.13, from the project root):

```
python -m pip install -r requirements.txt
python -m graph_analytics.benchmarks.benchmark --processes 2 4 --repeats 3 --csv graph_analytics/benchmarks/results/benchmark_three_way.csv > graph_analytics/benchmarks/results/benchmark_three_way.txt
```

(The demo notebook, section 10, runs the same benchmark and writes
`notebook_three_way.csv` here.) Dask times are measured on an already-running
cluster; cluster start-up is reported in its own table.
