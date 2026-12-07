"""K-Means engines validated against scikit-learn ``KMeans`` (ground truth).

Run:  python -m pytest kmeans_engine/tests/test_sklearn_reference.py -v

Structure:
  * positive tests : every mode reaches the same Lloyd fixed point as sklearn from the same start
  * negative controls : the comparison REALLY fails on a wrong result (otherwise "passed" proves nothing)
  * hand-checkable : a tiny data set whose correct answer is known without any library
"""

import dataclasses
import unittest

import numpy as np

from kmeans_engine import kmeans_core, preprocessing, synthetic_data, validation
from kmeans_engine.multiprocessing_engine import run_multiprocessing_kmeans
from kmeans_engine.sequential import run_sequential_kmeans
from kmeans_engine.sklearn_reference import (
    STRICT_CENTROID_ATOL,
    compare_to_sklearn,
    run_sklearn_reference,
    sklearn_validation_rows,
)

try:
    from kmeans_engine.dask_engine import DaskClusterRegistry, load_infrastructure, run_dask_kmeans

    load_infrastructure()
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

MAX_ITERATIONS = 300
EXACT = 0.0         # tolerance 0 = run to the exact fixed point, like sklearn's tol=0 (see sklearn_reference.py)


def prepare(n_rows, seed):
    frame = synthetic_data.generate_synthetic_investors(n_rows, seed)
    return preprocessing.prepare_dataset(frame)


class SklearnGroundTruthTests(unittest.TestCase):
    """Sequential and multiprocessing against sklearn on several sizes, K and seeds."""

    CASES = [(3_000, 3, 1), (5_000, 5, 42), (8_000, 4, 7), (4_000, 6, 123)]

    def test_sequential_matches_sklearn(self):
        for n_rows, n_clusters, seed in self.CASES:
            with self.subTest(rows=n_rows, k=n_clusters, seed=seed):
                prepared = prepare(n_rows, seed)
                initial = kmeans_core.initialize_centroids(prepared.features, n_clusters, seed)
                run = run_sequential_kmeans(prepared.features, initial, MAX_ITERATIONS, EXACT)
                reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
                self.assertEqual(run.empty_cluster_events, 0, "case must not exercise the empty-cluster rule")
                comparison = compare_to_sklearn(run, reference)
                self.assertTrue(comparison["sklearn_match"], comparison)
                self.assertEqual(comparison["label_agreement"], 1.0)

    def test_multiprocessing_uneven_chunks_matches_sklearn(self):
        prepared = prepare(5_000, 42)
        initial = kmeans_core.initialize_centroids(prepared.features, 5, 42)
        reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        # 1_700 does not divide 5_000: chunks are 1700 / 1700 / 1600, so aggregation order really differs.
        run = run_multiprocessing_kmeans(prepared.features, initial, 2, 1_700, MAX_ITERATIONS, EXACT)
        self.assertEqual(run.n_chunks, 3)
        comparison = compare_to_sklearn(run, reference)
        self.assertTrue(comparison["sklearn_match"], comparison)

    def test_default_project_tolerance_agrees_with_sklearn(self):
        """The project's usual tolerance (1e-4) stops earlier than sklearn's fixed point: the partition and the
        inertia must still agree closely even though centroids can differ by about the tolerance."""
        prepared = prepare(5_000, 42)
        initial = kmeans_core.initialize_centroids(prepared.features, 5, 42)
        run = run_sequential_kmeans(prepared.features, initial, MAX_ITERATIONS, 1e-4)
        reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        comparison = validation.compare_runs(reference, run)
        self.assertGreaterEqual(comparison["label_agreement"], 0.999)
        self.assertLessEqual(comparison["inertia_relative_difference"], 1e-4)
        self.assertLessEqual(comparison["centroid_max_abs_diff"], 1e-2)

    def test_reference_is_deterministic(self):
        prepared = prepare(3_000, 1)
        initial = kmeans_core.initialize_centroids(prepared.features, 3, 1)
        first = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        second = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        np.testing.assert_array_equal(first.centroids, second.centroids)
        np.testing.assert_array_equal(first.labels, second.labels)


class NegativeControlTests(unittest.TestCase):
    """The comparison must be able to FAIL. Each test corrupts a correct result in one specific way."""

    @classmethod
    def setUpClass(cls):
        cls.prepared = prepare(4_000, 42)
        cls.initial = kmeans_core.initialize_centroids(cls.prepared.features, 4, 42)
        cls.good = run_sequential_kmeans(cls.prepared.features, cls.initial, MAX_ITERATIONS, EXACT)
        cls.reference = run_sklearn_reference(cls.prepared.features, cls.initial, MAX_ITERATIONS)

    def test_control_is_valid_before_corruption(self):
        self.assertTrue(compare_to_sklearn(self.good, self.reference)["sklearn_match"])

    def test_tiny_centroid_error_is_detected(self):
        bad_centroids = self.good.centroids.copy()
        bad_centroids[0, 0] += 100 * STRICT_CENTROID_ATOL
        bad = dataclasses.replace(self.good, centroids=bad_centroids)
        self.assertFalse(compare_to_sklearn(bad, self.reference)["sklearn_match"])

    def test_one_wrong_label_is_detected(self):
        labels = self.good.labels.copy()
        labels[0] = (labels[0] + 1) % self.good.n_clusters
        bad = dataclasses.replace(self.good, labels=labels)
        self.assertFalse(compare_to_sklearn(bad, self.reference)["sklearn_match"])

    def test_wrong_inertia_is_detected(self):
        bad = dataclasses.replace(self.good, inertia=self.good.inertia * (1 + 1e-6))
        self.assertFalse(compare_to_sklearn(bad, self.reference)["sklearn_match"])

    def test_stopping_too_early_is_detected(self):
        """A run cut after ONE iteration is a legitimate K-Means state but not the fixed point."""
        early = run_sequential_kmeans(self.prepared.features, self.initial, 1, EXACT)
        self.assertFalse(compare_to_sklearn(early, self.reference)["sklearn_match"])


class HandCheckableTests(unittest.TestCase):
    """Correct answer known by arithmetic, independent of sklearn and of the engines."""

    def test_two_obvious_blobs(self):
        points = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [2.0, 2.0],
                           [10.0, 10.0], [10.0, 12.0], [12.0, 10.0], [12.0, 12.0]])
        initial = np.array([[0.0, 0.0], [12.0, 12.0]])
        expected_centroids = np.array([[1.0, 1.0], [11.0, 11.0]])
        expected_inertia = 8 * 2.0                      # every point is sqrt(2) from its centre: 8 * 2

        sequential = run_sequential_kmeans(points, initial, MAX_ITERATIONS, EXACT)
        reference = run_sklearn_reference(points, initial, MAX_ITERATIONS)
        for name, run in (("engine", sequential), ("sklearn", reference)):
            with self.subTest(implementation=name):
                np.testing.assert_allclose(run.centroids, expected_centroids, atol=1e-12)
                self.assertAlmostEqual(run.inertia, expected_inertia, places=10)
                self.assertEqual(run.labels.tolist(), [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertTrue(compare_to_sklearn(sequential, reference)["sklearn_match"])


class ValidationTableIntegrationTests(unittest.TestCase):
    def test_requirement_7_rows_are_added_and_pass(self):
        prepared = prepare(3_000, 1)
        initial = kmeans_core.initialize_centroids(prepared.features, 3, 1)
        runs = {
            "sequential": run_sequential_kmeans(prepared.features, initial, MAX_ITERATIONS, EXACT),
            "multiprocessing": run_multiprocessing_kmeans(prepared.features, initial, 2, None, MAX_ITERATIONS, EXACT),
        }
        reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        table = validation.build_validation_table(runs, parallel_modes=("multiprocessing",), sklearn_reference=reference)
        rows = table[table["requirement"].str.startswith("7.")]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows["passed"].all())

    def test_table_without_reference_is_unchanged(self):
        prepared = prepare(3_000, 1)
        initial = kmeans_core.initialize_centroids(prepared.features, 3, 1)
        runs = {"sequential": run_sequential_kmeans(prepared.features, initial, MAX_ITERATIONS, EXACT)}
        table = validation.build_validation_table(runs, parallel_modes=())
        self.assertFalse(table["requirement"].str.startswith("7.").any())

    def test_a_wrong_run_makes_the_row_fail(self):
        prepared = prepare(3_000, 1)
        initial = kmeans_core.initialize_centroids(prepared.features, 3, 1)
        good = run_sequential_kmeans(prepared.features, initial, MAX_ITERATIONS, EXACT)
        wrong_labels = good.labels.copy()
        wrong_labels[:10] = (wrong_labels[:10] + 1) % 3
        bad = dataclasses.replace(good, labels=wrong_labels)
        reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        rows = sklearn_validation_rows(reference, {"bad": bad})
        self.assertFalse(rows[0]["passed"])


@unittest.skipUnless(DASK_AVAILABLE, "Dask is not installed")
class DaskGroundTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = DaskClusterRegistry()

    @classmethod
    def tearDownClass(cls):
        cls.registry.close_all()

    def test_dask_matches_sklearn(self):
        prepared = prepare(5_000, 42)
        initial = kmeans_core.initialize_centroids(prepared.features, 5, 42)
        reference = run_sklearn_reference(prepared.features, initial, MAX_ITERATIONS)
        run = run_dask_kmeans(prepared.features, initial, 2, 1_700, MAX_ITERATIONS, EXACT, registry=self.registry)
        self.assertEqual(run.n_chunks, 3)
        comparison = compare_to_sklearn(run, reference)
        self.assertTrue(comparison["sklearn_match"], comparison)


if __name__ == "__main__":
    unittest.main()
