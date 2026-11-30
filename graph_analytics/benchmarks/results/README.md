# Saved benchmark results

| File | What it is |
|---|---|
| `scaling_*.csv` / `.json` | Synthetic-graph runs of `benchmarks/scaling_benchmark.py` on the project laptop (Windows 11, Python 3.13, 8 physical / 16 logical cores, 7.82 GB RAM). Files `scaling_100k_run2`, `scaling_500k` and `scaling_1m_w3` were run BEFORE the shared-memory change; the `*_shm` files after it. |
| `scaling_100k.csv`, `scaling_500k_w4/w5/w6.csv`, `scaling_1m_w6.csv` | **Empty** (header only): interrupted / skipped runs. They hold no results; delete them or re-run. |
| `summary.csv` | All non-empty rows in one table, with a `code` column (before / after shared memory). Generated. |
| `BENCHMARK_REPORT.md` | Analysis report. Generated from the CSVs by `python -m graph_analytics.benchmarks.make_report`. |
| `charts/*.png` | Charts used by the report and by section 12 of the notebook. Generated. |
| `benchmark_seq_mp_sandbox.txt` / `.csv` | Sequential vs Multiprocessing on the real dataset (5,000 and 20,000 nodes) measured in a **1-core Linux sandbox**: parallel being slower there is expected and says nothing about a multi-core machine. |

Not measured: synthetic 20K and 250K, other graph densities, 2 / 6 / 8 workers at 1M nodes, repeated runs.
The real three-way table for the 20K dataset is `comparison.csv` in the project root.
