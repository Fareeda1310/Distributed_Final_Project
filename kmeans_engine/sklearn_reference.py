"""scikit-learn ``KMeans`` as the GROUND TRUTH for the hand-written K-Means engines.

The project statement asks that the K-Means result be validated against an established implementation.
Before this module scikit-learn was only used for ``StandardScaler`` (pre-processing) and
``adjusted_rand_score`` (a metric), never as a reference implementation. This module closes that gap.

Why the comparison is fair (this is what makes a difference meaningful instead of random):

1. SAME START. The engines are seeded with explicit initial centroids, so sklearn gets the very same array
   (``init=<array>``, ``n_init=1``). No random initialisation can make the two differ.
2. SAME ALGORITHM. ``algorithm="lloyd"`` is the classic assign / update iteration the engines implement
   (sklearn's default since 1.1; "elkan" would be a different, if equivalent, algorithm).
3. SAME STOPPING POINT. The two libraries define "converged" differently (sklearn: squared centroid shift
   relative to the data variance; the engines: the largest per-centroid Euclidean shift against an absolute
   tolerance). Comparing runs that stopped at different iterations would measure the stopping rule, not
   the correctness. So the strict comparison runs BOTH to the exact Lloyd fixed point (``tol=0``: sklearn
   stops when no label changes, the engines when no centroid moves). From the same start, the same fixed
   point must be reached.

Known, deliberate difference: when a cluster becomes empty sklearn moves it to a far-away point, while the
engines keep the old centroid (this is tested separately in ``test_kmeans.py``). Reference runs must
therefore be made on data / initialisations that do not produce empty clusters; ``empty_cluster_events``
of the engine run is exposed so a report can tell.

Run it by hand::

    python -m kmeans_engine.sklearn_reference --rows 20000 --clusters 5
"""

import argparse
import time
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from . import kmeans_core, validation

# Strict fixed-point comparison. Both sides use plain float64 arithmetic; the only source of difference is the
# ORDER of floating-point additions (sklearn sums per thread block, the engines per chunk), so the allowed
# difference is tiny but not exactly zero.
STRICT_CENTROID_ATOL = 1e-8
STRICT_INERTIA_RTOL = 1e-9
STRICT_LABEL_AGREEMENT = 1.0


@dataclass
class SklearnReferenceRun:
    """The fields ``validation.compare_runs`` reads, so the existing comparison is reused unchanged."""
    mode: str
    centroids: np.ndarray
    labels: np.ndarray
    inertia: float
    iterations: int
    converged: bool
    execution_time: float
    n_clusters: int
    n_rows: int


def run_sklearn_reference(data, initial_centroids, max_iterations, tol=0.0):
    """Fit scikit-learn ``KMeans`` from ``initial_centroids`` with the classic Lloyd algorithm.

    ``tol=0.0`` (default) runs to the exact fixed point; see point 3 of the module docstring.
    """
    data, initial_centroids = kmeans_core.validate_inputs(data, initial_centroids, max_iterations, 0.0)
    estimator = KMeans(
        n_clusters=initial_centroids.shape[0],
        init=np.ascontiguousarray(initial_centroids, dtype=np.float64),
        n_init=1,
        max_iter=max_iterations,
        tol=tol,
        algorithm="lloyd",
        copy_x=True,
    )
    started = time.perf_counter()
    estimator.fit(data)
    elapsed = time.perf_counter() - started
    iterations = int(estimator.n_iter_)
    return SklearnReferenceRun(
        mode="sklearn",
        centroids=np.asarray(estimator.cluster_centers_, dtype=np.float64),
        labels=np.asarray(estimator.labels_, dtype=np.int64),
        inertia=float(estimator.inertia_),
        iterations=iterations,
        converged=iterations < max_iterations,
        execution_time=elapsed,
        n_clusters=int(initial_centroids.shape[0]),
        n_rows=int(data.shape[0]),
    )


def compare_to_sklearn(run, reference):
    """Compare an engine run with the sklearn reference at the strict thresholds above.

    Returns the dict of ``validation.compare_runs`` (centroid_max_abs_diff, label_agreement,
    inertia_relative_difference, ...) plus ``sklearn_match``: True only if all three strict checks pass.
    Number of iterations is reported but NOT required to match (see point 3 of the module docstring).
    """
    comparison = validation.compare_runs(reference, run)
    comparison["sklearn_match"] = bool(
        comparison["centroid_max_abs_diff"] <= STRICT_CENTROID_ATOL
        and comparison["label_agreement"] >= STRICT_LABEL_AGREEMENT
        and comparison["inertia_relative_difference"] <= STRICT_INERTIA_RTOL
    )
    return comparison


def sklearn_validation_rows(reference, runs):
    """Rows in the same shape as ``validation.build_validation_table`` for the sklearn check of every mode."""
    rows = []
    for mode, run in runs.items():
        if run is None:
            continue
        comparison = compare_to_sklearn(run, reference)
        rows.append({
            "requirement": f"7. Matches scikit-learn KMeans ({mode})",
            "result": (f"centroid max abs diff = {comparison['centroid_max_abs_diff']:.3e}, "
                       f"label agreement = {comparison['label_agreement']:.6f}, "
                       f"inertia rel diff = {comparison['inertia_relative_difference']:.3e}"),
            "passed": comparison["sklearn_match"],
        })
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the K-Means engines against scikit-learn KMeans.")
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--clusters", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-dask", action="store_true", help="skip the Dask mode")
    arguments = parser.parse_args(argv)

    import pandas as pd
    from . import preprocessing, synthetic_data
    from .multiprocessing_engine import run_multiprocessing_kmeans
    from .sequential import run_sequential_kmeans

    prepared = preprocessing.prepare_dataset(synthetic_data.generate_synthetic_investors(arguments.rows, arguments.seed))
    initial = kmeans_core.initialize_centroids(prepared.features, arguments.clusters, arguments.seed)

    # tolerance=0.0: run the engines to the exact fixed point, like sklearn's tol=0 (module docstring, point 3).
    runs = {
        "sequential": run_sequential_kmeans(prepared.features, initial, arguments.max_iterations, 0.0),
        "multiprocessing": run_multiprocessing_kmeans(prepared.features, initial, arguments.workers, None,
                                                       arguments.max_iterations, 0.0),
    }
    if not arguments.no_dask:
        from .dask_engine import DaskClusterRegistry, run_dask_kmeans
        registry = DaskClusterRegistry()
        try:
            runs["dask"] = run_dask_kmeans(prepared.features, initial, arguments.workers, None,
                                           arguments.max_iterations, 0.0, registry=registry)
        finally:
            registry.close_all()

    reference = run_sklearn_reference(prepared.features, initial, arguments.max_iterations)
    table = pd.DataFrame(sklearn_validation_rows(reference, runs))
    pd.set_option("display.width", 200, "display.max_colwidth", 120)
    print(f"rows={arguments.rows:,} clusters={arguments.clusters} seed={arguments.seed} "
          f"sklearn iterations={reference.iterations}")
    print(table.to_string(index=False))
    return 0 if bool(table["passed"].all()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
