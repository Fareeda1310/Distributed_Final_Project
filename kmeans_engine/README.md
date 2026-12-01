# K-Means Engine

Run all commands from the project root.

    python -m pytest kmeans_engine/tests

Open `kmeans_experiments.ipynb` to run the experiments.

## Results saving and reporting

Benchmark results are stored in `kmeans_engine/benchmarks/results/`:

- `kmeans_results.csv` - append-only record of every benchmark (duplicates are skipped, earlier rows are never rewritten).
- `kmeans_report.md` - regenerated from the CSV after every save.

`benchmark.run_experiment_group("dataset_size", ...)` saves automatically. To register the already-measured 10K / 100K
results and regenerate the report (no experiment is run):

    python -m kmeans_engine.benchmarks.results_store

Tests: `python -m unittest kmeans_engine.tests.test_results_store`
