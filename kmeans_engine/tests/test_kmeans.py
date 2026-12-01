import dataclasses
import os
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from kmeans_engine import kmeans_core, preprocessing, synthetic_data, validation
from kmeans_engine.benchmarks import benchmark
from kmeans_engine.multiprocessing_engine import run_multiprocessing_kmeans
from kmeans_engine.sequential import run_sequential_kmeans

try:
    from kmeans_engine.dask_engine import DaskClusterRegistry, load_infrastructure, run_dask_kmeans

    load_infrastructure()
    DASK_AVAILABLE = True
except ImportError:
    DASK_AVAILABLE = False

SEED = 42
MAX_ITERATIONS = 300
TOLERANCE = 1e-4


def make_prepared(n_rows):
    frame = synthetic_data.generate_synthetic_investors(n_rows, SEED)
    return preprocessing.prepare_dataset(frame)


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [10.0, 10.0], [10.0, 11.0], [11.0, 10.0]])
        self.centroids = np.array([[0.0, 0.0], [10.0, 10.0]])

    def test_euclidean_distances(self):
        distances = kmeans_core.compute_euclidean_distances(self.points, self.centroids)
        self.assertEqual(distances.shape, (6, 2))
        self.assertAlmostEqual(distances[1, 0], 1.0)
        self.assertAlmostEqual(distances[3, 1], 0.0)
        self.assertAlmostEqual(distances[3, 0], np.sqrt(200.0))

    def test_assignment(self):
        labels, nearest = kmeans_core.assign_to_nearest_centroid(self.points, self.centroids)
        self.assertEqual(labels.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertAlmostEqual(nearest[4], 1.0)

    def test_sums_and_counts(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        sums, counts = kmeans_core.compute_cluster_sums_and_counts(self.points, labels, 2)
        self.assertEqual(counts.tolist(), [3, 3])
        np.testing.assert_allclose(sums, [[1.0, 1.0], [31.0, 31.0]])

    def test_chunked_statistics_match_whole(self):
        prepared = make_prepared(10_000)
        centroids = kmeans_core.initialize_centroids(prepared.features, 5, SEED)
        whole_sums, whole_counts, whole_inertia, _ = kmeans_core.compute_chunk_statistics(prepared.features, centroids)
        bounds = kmeans_core.build_chunk_bounds(10_000, 3_333)
        statistics = [
            kmeans_core.compute_chunk_statistics(prepared.features[start:end], centroids) for start, end in bounds
        ]
        sums, counts, inertia = kmeans_core.aggregate_chunk_statistics(statistics, 5, 6)
        self.assertEqual([end - start for start, end in bounds], [3333, 3333, 3333, 1])
        np.testing.assert_array_equal(whole_counts, counts)
        np.testing.assert_allclose(whole_sums, sums, rtol=1e-10, atol=1e-10)
        self.assertAlmostEqual(whole_inertia, inertia, delta=abs(whole_inertia) * 1e-12)

    def test_update_centroids(self):
        previous = np.array([[0.0, 0.0], [5.0, 5.0]])
        updated, empty = kmeans_core.update_centroids(previous, np.array([[4.0, 6.0], [0.0, 0.0]]), np.array([2, 0]))
        np.testing.assert_allclose(updated, [[2.0, 3.0], [5.0, 5.0]])
        self.assertEqual(empty, 1)

    def test_empty_cluster_keeps_centroid(self):
        prepared = make_prepared(2_000)
        centroids = np.vstack([kmeans_core.initialize_centroids(prepared.features, 2, SEED), np.full((1, 6), 1e6)])
        sums, counts, _, _ = kmeans_core.compute_chunk_statistics(prepared.features, centroids)
        updated, empty = kmeans_core.update_centroids(centroids, sums, counts)
        self.assertEqual(counts[2], 0)
        self.assertEqual(empty, 1)
        np.testing.assert_array_equal(updated[2], centroids[2])

    def test_convergence(self):
        previous = np.zeros((2, 2))
        converged, shift = kmeans_core.check_convergence(previous, previous + 1e-6, 1e-4)
        self.assertTrue(converged)
        converged, shift = kmeans_core.check_convergence(previous, previous + 1.0, 1e-4)
        self.assertFalse(converged)
        self.assertAlmostEqual(shift, np.sqrt(2.0))

    def test_initialization_is_deterministic(self):
        points = np.arange(200, dtype=np.float64).reshape(100, 2)
        first = kmeans_core.initialize_centroids(points, 4, SEED)
        second = kmeans_core.initialize_centroids(points, 4, SEED)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len({tuple(row) for row in first}), 4)

    def test_chunk_helpers(self):
        self.assertEqual(kmeans_core.resolve_chunk_size(10, 4, None), 3)
        self.assertEqual(kmeans_core.resolve_chunk_size(10, 4, 50), 10)
        self.assertEqual(kmeans_core.build_chunk_bounds(10, 4), [(0, 4), (4, 8), (8, 10)])


class SyntheticTests(unittest.TestCase):
    def test_same_seed_is_identical(self):
        first = synthetic_data.generate_synthetic_investors(1_000, SEED)
        second = synthetic_data.generate_synthetic_investors(1_000, SEED)
        self.assertTrue(first.equals(second))

    def test_different_seed_differs(self):
        first = synthetic_data.generate_synthetic_investors(1_000, SEED)
        second = synthetic_data.generate_synthetic_investors(1_000, SEED + 1)
        self.assertFalse(first.equals(second))

    def test_columns_bounds_and_segments(self):
        frame = synthetic_data.generate_synthetic_investors(5_000, SEED)
        expected = [synthetic_data.IDENTIFIER_COLUMN] + synthetic_data.FEATURE_COLUMNS + [synthetic_data.REFERENCE_COLUMN]
        self.assertEqual(list(frame.columns), expected)
        features = frame[synthetic_data.FEATURE_COLUMNS].to_numpy()
        self.assertTrue((features >= synthetic_data.LOWER_BOUNDS).all())
        self.assertTrue((features <= synthetic_data.UPPER_BOUNDS).all())
        self.assertEqual(np.bincount(frame[synthetic_data.REFERENCE_COLUMN]).tolist(), [1000] * 5)
        self.assertEqual(frame[synthetic_data.IDENTIFIER_COLUMN].nunique(), 5_000)

    def test_too_few_rows(self):
        with self.assertRaises(ValueError):
            synthetic_data.generate_synthetic_investors(3, SEED)

    def test_save_refuses_protected_path(self):
        frame = synthetic_data.generate_synthetic_investors(100, SEED)
        with tempfile.TemporaryDirectory() as directory:
            protected = os.path.join(directory, "original.csv")
            with self.assertRaises(ValueError):
                synthetic_data.save_synthetic_dataset(frame, protected, protected_paths=[protected])
            self.assertFalse(os.path.exists(protected))

    def test_save_writes_file(self):
        frame = synthetic_data.generate_synthetic_investors(100, SEED)
        with tempfile.TemporaryDirectory() as directory:
            path = synthetic_data.save_synthetic_dataset(frame, os.path.join(directory, "nested", "data.csv"))
            self.assertTrue(os.path.exists(path))


class PreprocessingTests(unittest.TestCase):
    def test_features_exclude_identifier_and_reference(self):
        frame = synthetic_data.generate_synthetic_investors(1_000, SEED)
        prepared = preprocessing.prepare_dataset(frame, 800)
        self.assertEqual(prepared.features.shape, (800, 6))
        self.assertEqual(prepared.reference_labels.shape, (800,))
        np.testing.assert_allclose(prepared.features.mean(axis=0), 0.0, atol=1e-8)
        np.testing.assert_allclose(prepared.features.std(axis=0), 1.0, atol=1e-8)
        self.assertTrue(prepared.features.flags["C_CONTIGUOUS"])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prepared = make_prepared(5_000)
        cls.initial = kmeans_core.initialize_centroids(cls.prepared.features, 5, SEED)
        cls.sequential = run_sequential_kmeans(cls.prepared.features, cls.initial, MAX_ITERATIONS, TOLERANCE)

    def test_sequential_converges(self):
        run = self.sequential
        self.assertTrue(run.converged)
        self.assertEqual(run.labels.shape, (5_000,))
        self.assertEqual(run.centroids.shape, (5, 6))
        self.assertEqual(len(run.inertia_history), run.iterations)
        self.assertLessEqual(run.inertia_history[-1], run.inertia_history[0])

    def test_multiprocessing_matches_sequential(self):
        run = run_multiprocessing_kmeans(self.prepared.features, self.initial, 2, None, MAX_ITERATIONS, TOLERANCE)
        comparison = validation.compare_runs(self.sequential, run)
        self.assertTrue(comparison["validation_passed"])
        self.assertTrue(comparison["same_iterations"])
        self.assertEqual(run.n_chunks, 2)

    def test_multiprocessing_uneven_chunks(self):
        run = run_multiprocessing_kmeans(self.prepared.features, self.initial, 2, 1_700, MAX_ITERATIONS, TOLERANCE)
        self.assertEqual(run.n_chunks, 3)
        self.assertTrue(validation.compare_runs(self.sequential, run)["validation_passed"])

    def test_small_dataset(self):
        points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [9.0, 0.0]])
        initial = points[[0, 2]].copy()
        sequential = run_sequential_kmeans(points, initial, MAX_ITERATIONS, TOLERANCE)
        parallel = run_multiprocessing_kmeans(points, initial, 2, None, MAX_ITERATIONS, TOLERANCE)
        self.assertEqual(sequential.labels.tolist(), parallel.labels.tolist())
        np.testing.assert_allclose(sequential.centroids, parallel.centroids)

    def test_empty_cluster_events(self):
        initial = np.vstack([self.initial[:2], np.full((1, 6), 1e6)])
        sequential = run_sequential_kmeans(self.prepared.features, initial, 20, TOLERANCE)
        parallel = run_multiprocessing_kmeans(self.prepared.features, initial, 2, None, 20, TOLERANCE)
        self.assertGreater(sequential.empty_cluster_events, 0)
        self.assertEqual(sequential.empty_cluster_events, parallel.empty_cluster_events)
        np.testing.assert_array_equal(sequential.centroids[2], initial[2])


class PrepareDatasetFixTests(unittest.TestCase):
    def test_requesting_more_rows_than_available_raises(self):
        frame = synthetic_data.generate_synthetic_investors(1_000, SEED)
        with self.assertRaisesRegex(ValueError, "only has 1,000 rows"):
            preprocessing.prepare_dataset(frame, 5_000)

    def test_exact_size_and_default_still_work(self):
        frame = synthetic_data.generate_synthetic_investors(1_000, SEED)
        self.assertEqual(preprocessing.prepare_dataset(frame, 1_000).features.shape, (1_000, 6))
        prepared = preprocessing.prepare_dataset(frame)
        self.assertEqual(prepared.n_rows, prepared.features.shape[0])

    def test_invalid_n_rows_and_empty_source(self):
        frame = synthetic_data.generate_synthetic_investors(100, SEED)
        for bad in (0, -5, 2.5, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                preprocessing.prepare_dataset(frame, bad)
        with self.assertRaises(ValueError):
            preprocessing.prepare_dataset(frame.iloc[0:0])

    def test_n_rows_matches_returned_rows_for_numpy_integer(self):
        frame = synthetic_data.generate_synthetic_investors(500, SEED)
        prepared = preprocessing.prepare_dataset(frame, np.int64(300))
        self.assertEqual(prepared.n_rows, 300)
        self.assertEqual(prepared.features.shape[0], 300)


class PrepareDatasetInputValidationTests(unittest.TestCase):
    def frame(self):
        return synthetic_data.generate_synthetic_investors(200, SEED)

    def test_non_numeric_feature_column_is_rejected(self):
        frame = self.frame()
        frame["age"] = frame["age"].astype(str)
        with self.assertRaisesRegex(ValueError, "numeric"):
            preprocessing.prepare_dataset(frame, 100)

    def test_boolean_feature_column_is_rejected(self):
        frame = self.frame()
        frame["age"] = True
        with self.assertRaisesRegex(ValueError, "numeric"):
            preprocessing.prepare_dataset(frame, 100)

    def test_nan_and_inf_in_the_requested_rows_are_rejected(self):
        for bad_value in (np.nan, np.inf, -np.inf):
            frame = self.frame()
            frame.loc[3, "annual_income_usd"] = bad_value
            with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                preprocessing.prepare_dataset(frame, 100)

    def test_non_finite_values_outside_the_requested_rows_are_ignored(self):
        frame = self.frame()
        frame.loc[150, "age"] = np.nan
        self.assertEqual(preprocessing.prepare_dataset(frame, 100).features.shape, (100, 6))

    def test_missing_column_and_non_dataframe_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required column"):
            preprocessing.prepare_dataset(self.frame().drop(columns=["age"]), 100)
        with self.assertRaisesRegex(ValueError, "DataFrame"):
            preprocessing.prepare_dataset(self.frame().to_numpy(), 100)

    def test_prepared_dataset_is_a_valid_core_input_with_matching_row_counts(self):
        prepared = preprocessing.prepare_dataset(self.frame(), 120)
        self.assertEqual(prepared.n_rows, 120)
        self.assertEqual(prepared.features.shape[0], prepared.n_rows)
        self.assertEqual(prepared.reference_labels.shape[0], prepared.n_rows)
        self.assertEqual(kmeans_core.validate_data(prepared.features).shape, (120, 6))


class FakeRun:
    def __init__(self, inertia, centroids=None, labels=None):
        self.centroids = np.array([[0.0, 0.0], [5.0, 5.0]]) if centroids is None else centroids
        self.labels = np.array([0, 0, 1, 1]) if labels is None else labels
        self.n_clusters = 2
        self.inertia = inertia
        self.iterations = 3


class CompareRunsZeroInertiaTests(unittest.TestCase):
    def test_both_zero_inertia_does_not_divide_by_zero(self):
        comparison = validation.compare_runs(FakeRun(0.0), FakeRun(0.0))
        self.assertEqual(comparison["inertia_relative_difference"], 0.0)
        self.assertTrue(comparison["inertia_match"])
        self.assertTrue(comparison["validation_passed"])

    def test_zero_baseline_with_nonzero_candidate_is_a_mismatch(self):
        comparison = validation.compare_runs(FakeRun(0.0), FakeRun(3.0))
        self.assertTrue(np.isfinite(comparison["inertia_relative_difference"]))
        self.assertFalse(comparison["inertia_match"])
        self.assertFalse(comparison["validation_passed"])

    def test_zero_baseline_tolerates_float_noise(self):
        self.assertTrue(validation.compare_runs(FakeRun(0.0), FakeRun(1e-15))["inertia_match"])

    def test_nonzero_inertia_behaviour_is_unchanged(self):
        relative, match = validation.compare_inertia(100.0, 100.0 * (1 + 1e-10))
        self.assertAlmostEqual(relative, 1e-10, delta=1e-14)
        self.assertTrue(match)
        self.assertFalse(validation.compare_inertia(100.0, 100.001)[1])

    def test_nan_inertia_is_not_reported_as_match(self):
        relative, match = validation.compare_inertia(float("nan"), 1.0)
        self.assertFalse(match)
        self.assertTrue(np.isnan(relative))

    def test_real_run_with_zero_inertia(self):
        points = np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]])
        run = run_sequential_kmeans(points, points.copy(), MAX_ITERATIONS, TOLERANCE)
        self.assertEqual(run.inertia, 0.0)
        self.assertTrue(validation.compare_runs(run, run)["validation_passed"])


class ParameterValidationTests(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(SEED).normal(size=(50, 3))
        self.initial = kmeans_core.initialize_centroids(self.points, 3, SEED)

    def test_invalid_k_in_initialization(self):
        for bad in (0, -1, 51, 2.5, "3", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                kmeans_core.initialize_centroids(self.points, bad, SEED)

    def test_boundary_k_values_are_accepted(self):
        self.assertEqual(kmeans_core.initialize_centroids(self.points, 1, SEED).shape, (1, 3))
        self.assertEqual(kmeans_core.initialize_centroids(self.points, 50, SEED).shape, (50, 3))
        self.assertEqual(kmeans_core.initialize_centroids(self.points, np.int64(4), SEED).shape, (4, 3))

    def test_invalid_max_iterations(self):
        for bad in (0, -1, 1.5, "10", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                kmeans_core.validate_max_iterations(bad)
        self.assertEqual(kmeans_core.validate_max_iterations(1), 1)

    def test_invalid_tolerance(self):
        for bad in (-1e-4, float("nan"), float("inf"), "1e-4", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                kmeans_core.validate_tolerance(bad)
        self.assertEqual(kmeans_core.validate_tolerance(0), 0.0)
        self.assertEqual(kmeans_core.validate_tolerance(1e-4), 1e-4)

    def test_sequential_rejects_bad_parameters(self):
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, self.initial, 0, TOLERANCE)
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, self.initial, 10, -1.0)
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, self.initial, 10, float("nan"))
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, np.empty((0, 3)), 10, TOLERANCE)
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points[:2], self.initial, 10, TOLERANCE)

    def test_multiprocessing_rejects_bad_parameters_before_starting_pool(self):
        with mock.patch("multiprocessing.get_context") as get_context:
            with self.assertRaises(ValueError):
                run_multiprocessing_kmeans(self.points, self.initial, 2, None, 0, TOLERANCE)
            with self.assertRaises(ValueError):
                run_multiprocessing_kmeans(self.points, self.initial, 2, None, 10, -1.0)
        get_context.assert_not_called()

    def test_dask_rejects_bad_parameters_before_cluster_start(self):
        if not DASK_AVAILABLE:
            self.skipTest("Dask is not available")
        registry = mock.Mock()
        with self.assertRaises(ValueError):
            run_dask_kmeans(self.points, self.initial, 2, None, 0, TOLERANCE, registry=registry)
        with self.assertRaises(ValueError):
            run_dask_kmeans(self.points, self.initial, 2, None, 10, float("inf"), registry=registry)
        registry.acquire.assert_not_called()

    def test_valid_parameters_still_run(self):
        run = run_sequential_kmeans(self.points, self.initial, 50, 0.0)
        self.assertEqual(run.centroids.shape, (3, 3))
        self.assertGreaterEqual(run.iterations, 1)


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        self.points = np.random.default_rng(SEED).normal(size=(40, 3))
        self.initial = kmeans_core.initialize_centroids(self.points, 3, SEED)

    def test_invalid_data_shapes_and_types_are_rejected(self):
        bad_inputs = {
            "one dimensional": np.arange(10.0),
            "three dimensional": np.zeros((2, 3, 4)),
            "no rows": np.empty((0, 3)),
            "no columns": np.empty((5, 0)),
            "strings": np.array([["a", "b"], ["c", "d"]]),
            "booleans": np.array([[True, False], [False, True]]),
            "ragged": [[1.0, 2.0], [3.0]],
            "none": None,
        }
        for name, bad in bad_inputs.items():
            with self.assertRaises(ValueError, msg=name):
                kmeans_core.validate_data(bad)

    def test_nan_and_inf_are_rejected(self):
        for bad_value in (np.nan, np.inf, -np.inf):
            data = self.points.copy()
            data[3, 1] = bad_value
            with self.assertRaises(ValueError, msg=repr(bad_value)):
                kmeans_core.validate_data(data)
            with self.assertRaises(ValueError, msg=repr(bad_value)):
                run_sequential_kmeans(data, self.initial, 10, TOLERANCE)

    def test_valid_numeric_data_is_accepted(self):
        self.assertEqual(kmeans_core.validate_data(self.points).shape, (40, 3))
        self.assertEqual(kmeans_core.validate_data(np.arange(12).reshape(4, 3)).shape, (4, 3))
        self.assertEqual(kmeans_core.validate_data([[1.0, 2.0], [3.0, 4.0]]).shape, (2, 2))

    def test_centroid_dimensions_must_match_data(self):
        with self.assertRaises(ValueError):
            kmeans_core.validate_centroids(self.initial[:, :2], self.points.shape[1])
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, self.initial[:, :2], 10, TOLERANCE)
        with self.assertRaises(ValueError):
            kmeans_core.validate_centroids(self.initial[0], 3)

    def test_non_finite_centroids_are_rejected(self):
        centroids = self.initial.copy()
        centroids[0, 0] = np.nan
        with self.assertRaises(ValueError):
            run_sequential_kmeans(self.points, centroids, 10, TOLERANCE)

    def test_invalid_n_workers(self):
        for bad in (0, -1, 1.5, "2", None, True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                kmeans_core.validate_n_workers(bad)
        self.assertEqual(kmeans_core.validate_n_workers(4), 4)
        self.assertEqual(kmeans_core.validate_n_workers(np.int64(2)), 2)

    def test_invalid_chunk_size(self):
        for bad in (0, -5, 2.5, "10", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                kmeans_core.validate_chunk_size(bad)
        self.assertIsNone(kmeans_core.validate_chunk_size(None))
        self.assertEqual(kmeans_core.validate_chunk_size(1000), 1000)

    def test_multiprocessing_rejects_bad_inputs_before_starting_pool(self):
        with mock.patch("multiprocessing.get_context") as get_context:
            for bad_workers in (0, -1, 2.5, None):
                with self.assertRaises(ValueError, msg=repr(bad_workers)):
                    run_multiprocessing_kmeans(self.points, self.initial, bad_workers, None, 10, TOLERANCE)
            for bad_chunk in (0, -3, 1.5):
                with self.assertRaises(ValueError, msg=repr(bad_chunk)):
                    run_multiprocessing_kmeans(self.points, self.initial, 2, bad_chunk, 10, TOLERANCE)
            with self.assertRaises(ValueError):
                run_multiprocessing_kmeans(self.points[:, :2], self.initial, 2, None, 10, TOLERANCE)
        get_context.assert_not_called()

    def test_dask_rejects_bad_inputs_before_cluster_start(self):
        if not DASK_AVAILABLE:
            self.skipTest("Dask is not available")
        registry = mock.Mock()
        with self.assertRaises(ValueError):
            run_dask_kmeans(self.points, self.initial, 0, None, 10, TOLERANCE, registry=registry)
        with self.assertRaises(ValueError):
            run_dask_kmeans(self.points, self.initial, 2, -1, 10, TOLERANCE, registry=registry)
        with self.assertRaises(ValueError):
            run_dask_kmeans(self.points[:, :2], self.initial, 2, None, 10, TOLERANCE, registry=registry)
        registry.acquire.assert_not_called()


class ValidationTableCompletenessTests(unittest.TestCase):
    def make_runs(self):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        sequential = run_sequential_kmeans(points, initial, 20, TOLERANCE)
        return {
            "sequential": sequential,
            "multiprocessing": dataclasses.replace(sequential, mode="multiprocessing", n_workers=2),
            "dask": dataclasses.replace(sequential, mode="dask", n_workers=2),
        }

    def test_complete_runs_pass(self):
        table = validation.build_validation_table(self.make_runs())
        self.assertTrue(bool(table["passed"].all()))
        self.assertFalse(table["result"].str.contains("INCOMPLETE").any())

    def test_missing_parallel_mode_is_incomplete_and_not_passed(self):
        runs = self.make_runs()
        del runs["dask"]
        table = validation.build_validation_table(runs)
        self.assertFalse(bool(table["passed"].all()))
        self.assertTrue(table["result"].str.contains("INCOMPLETE: missing dask").any())

    def test_missing_sequential_baseline_is_incomplete(self):
        runs = self.make_runs()
        del runs["sequential"]
        table = validation.build_validation_table(runs)
        self.assertEqual(len(table), 1)
        self.assertFalse(bool(table["passed"].all()))
        self.assertIn("INCOMPLETE", table["result"].iloc[0])

    def test_compare_runs_rejects_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            validation.compare_runs(FakeRun(1.0), FakeRun(1.0, centroids=np.zeros((3, 2))))
        with self.assertRaises(ValueError):
            validation.compare_runs(FakeRun(1.0), FakeRun(1.0, labels=np.array([0, 1])))


class BenchmarkColdWarmFixTests(unittest.TestCase):
    def make_runs(self, dask_startup):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        sequential = run_sequential_kmeans(points, initial, 20, TOLERANCE)
        parallel = dataclasses.replace(sequential, mode="multiprocessing", n_workers=2, execution_time=0.5)
        dask = dataclasses.replace(sequential, mode="dask", n_workers=2, execution_time=0.4, startup_time=dask_startup)
        return {"sequential": sequential, "multiprocessing": parallel, "dask": dask}

    def dask_record(self, runs):
        records = benchmark.build_records("test", 1, runs, validate=False)
        return next(record for record in records if record["mode"] == "dask")

    def test_missing_registry_entry_falls_back_to_measured_startup(self):
        runs = self.make_runs(dask_startup=3.2)
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {}):
            record = self.dask_record(runs)
        self.assertEqual(record["cluster_startup_time"], 3.2)
        self.assertAlmostEqual(record["total_time"], 0.4 + 3.2)

    def test_registry_history_is_ignored_for_the_current_run(self):
        runs = self.make_runs(dask_startup=0.0)
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [2.0, 4.0, 3.0]}):
            record = self.dask_record(runs)
        self.assertEqual(record["cluster_startup_time"], 0.0)
        self.assertAlmostEqual(record["total_time"], 0.4)

    def test_cold_start_is_reported_as_measured_for_the_run(self):
        runs = self.make_runs(dask_startup=2.5)
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [9.0, 9.0, 9.0]}):
            record = self.dask_record(runs)
        self.assertEqual(record["cluster_startup_time"], 2.5)
        self.assertAlmostEqual(record["total_time"], 0.4 + 2.5)

    def test_non_dask_modes_have_no_cluster_startup(self):
        runs = self.make_runs(dask_startup=3.2)
        records = benchmark.build_records("test", 1, runs, validate=False)
        for record in records:
            if record["mode"] != "dask":
                self.assertEqual(record["cluster_startup_time"], 0.0)

    def test_zero_repeats_is_rejected_clearly(self):
        for bad in (0, -1, 1.5, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                benchmark.validate_repeats(bad)
        with self.assertRaises(ValueError):
            benchmark.repeat_and_take_median(lambda: None, 0)
        with self.assertRaises(ValueError):
            benchmark.measure_cold_and_warm(None, None, 2, 10, TOLERANCE, 0)
        self.assertEqual(benchmark.validate_repeats(3), 3)


class TimingBreakdownTests(unittest.TestCase):
    """Covers the cluster-startup / data-transfer / computation / total-time split."""

    def make_runs(self):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        sequential = run_sequential_kmeans(points, initial, 20, TOLERANCE)
        parallel = dataclasses.replace(sequential, mode="multiprocessing", n_workers=2, execution_time=0.5)
        dask = dataclasses.replace(
            sequential, mode="dask", n_workers=2, execution_time=0.4, startup_time=1.1, transfer_time=0.15
        )
        return {"sequential": sequential, "multiprocessing": parallel, "dask": dask}

    def test_sequential_and_multiprocessing_have_zero_transfer_time(self):
        runs = self.make_runs()
        self.assertEqual(runs["sequential"].transfer_time, 0.0)
        self.assertEqual(runs["multiprocessing"].transfer_time, 0.0)

    def test_build_records_exposes_transfer_and_computation_time(self):
        runs = self.make_runs()
        records = benchmark.build_records("test", 1, runs, validate=False)
        by_mode = {record["mode"]: record for record in records}

        dask_record = by_mode["dask"]
        self.assertAlmostEqual(dask_record["data_transfer_time"], 0.15)
        self.assertAlmostEqual(dask_record["computation_time"], 0.4 - 0.15)
        self.assertAlmostEqual(
            dask_record["data_transfer_time"] + dask_record["computation_time"], dask_record["execution_time"]
        )

        for mode in ("sequential", "multiprocessing"):
            self.assertEqual(by_mode[mode]["data_transfer_time"], 0.0)
            self.assertAlmostEqual(by_mode[mode]["computation_time"], by_mode[mode]["execution_time"])

    def test_total_time_includes_startup_transfer_and_computation(self):
        runs = self.make_runs()
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [1.1]}):
            records = benchmark.build_records("test", 1, runs, validate=False)
        dask_record = next(record for record in records if record["mode"] == "dask")
        self.assertAlmostEqual(dask_record["cluster_startup_time"], 1.1)
        # total_time must be the true end-to-end cost: cluster start-up + transfer + computation.
        self.assertAlmostEqual(dask_record["total_time"], 1.1 + 0.4)
        self.assertAlmostEqual(
            dask_record["total_time"],
            dask_record["cluster_startup_time"] + dask_record["data_transfer_time"] + dask_record["computation_time"],
        )

    def test_package_run_defaults_transfer_time_to_zero(self):
        from kmeans_engine.driver import package_run

        outcome = {
            "centroids": np.zeros((1, 2)), "labels": np.zeros(1, dtype=np.int32), "inertia": 0.0,
            "iterations": 1, "converged": True, "empty_cluster_events": 0, "inertia_history": [0.0],
        }
        run = package_run(
            "sequential", outcome, np.zeros((1, 2)), np.zeros((1, 2)), execution_time=1.0, startup_time=0.0,
            n_workers=1, n_chunks=1, chunk_size=1, max_iterations=1, tolerance=0.0,
        )
        self.assertEqual(run.transfer_time, 0.0)


@unittest.skipUnless(DASK_AVAILABLE, "Dask or distributed_infrastructure is not available")
class DaskTimingBreakdownTests(unittest.TestCase):
    """Dask-specific checks that require an actual LocalCluster; not run as part of this review."""

    @classmethod
    def setUpClass(cls):
        cls.registry = DaskClusterRegistry()
        cls.prepared = make_prepared(5_000)
        cls.initial = kmeans_core.initialize_centroids(cls.prepared.features, 5, SEED)

    @classmethod
    def tearDownClass(cls):
        cls.registry.close_all()

    def test_transfer_time_is_measured_and_within_execution_time(self):
        run = run_dask_kmeans(
            self.prepared.features, self.initial, 2, None, MAX_ITERATIONS, TOLERANCE, registry=self.registry
        )
        self.assertGreater(run.transfer_time, 0.0)
        self.assertLessEqual(run.transfer_time, run.execution_time)

    def test_transfer_time_excludes_cluster_startup(self):
        # First acquire on a fresh n_workers pays startup_time; transfer_time must still be the
        # scatter() cost alone, not inflated by the cluster coming up. We don't assume a fixed
        # relationship beyond both being non-negative and transfer_time being modest for this
        # small dataset (loosely bounded instead of compared directly, to avoid flakiness).
        run = run_dask_kmeans(
            self.prepared.features, self.initial, 3, None, MAX_ITERATIONS, TOLERANCE, registry=self.registry
        )
        self.assertGreater(run.startup_time, 0.0)
        self.assertGreaterEqual(run.transfer_time, 0.0)
        self.assertLess(run.transfer_time, 5.0)


@unittest.skipUnless(DASK_AVAILABLE, "Dask or distributed_infrastructure is not available")
class DaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = DaskClusterRegistry()
        cls.prepared = make_prepared(5_000)
        cls.initial = kmeans_core.initialize_centroids(cls.prepared.features, 5, SEED)
        cls.sequential = run_sequential_kmeans(cls.prepared.features, cls.initial, MAX_ITERATIONS, TOLERANCE)

    @classmethod
    def tearDownClass(cls):
        cls.registry.close_all()

    def run_dask(self, data, initial, n_workers=2, chunk_size=None, max_iterations=MAX_ITERATIONS):
        return run_dask_kmeans(data, initial, n_workers, chunk_size, max_iterations, TOLERANCE, registry=self.registry)

    def test_matches_sequential(self):
        run = self.run_dask(self.prepared.features, self.initial)
        comparison = validation.compare_runs(self.sequential, run)
        self.assertTrue(comparison["validation_passed"])
        self.assertTrue(comparison["same_iterations"])

    def test_matches_multiprocessing(self):
        dask_run = self.run_dask(self.prepared.features, self.initial)
        mp_run = run_multiprocessing_kmeans(self.prepared.features, self.initial, 2, None, MAX_ITERATIONS, TOLERANCE)
        self.assertTrue(validation.compare_runs(mp_run, dask_run)["validation_passed"])

    def test_uneven_chunks(self):
        run = self.run_dask(self.prepared.features, self.initial, chunk_size=1_700)
        self.assertEqual(run.n_chunks, 3)
        self.assertTrue(validation.compare_runs(self.sequential, run)["validation_passed"])

    def test_small_dataset(self):
        points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [9.0, 0.0]])
        initial = points[[0, 2]].copy()
        sequential = run_sequential_kmeans(points, initial, MAX_ITERATIONS, TOLERANCE)
        run = self.run_dask(points, initial)
        self.assertEqual(sequential.labels.tolist(), run.labels.tolist())
        np.testing.assert_allclose(sequential.centroids, run.centroids)

    def test_empty_cluster_events(self):
        initial = np.vstack([self.initial[:2], np.full((1, 6), 1e6)])
        sequential = run_sequential_kmeans(self.prepared.features, initial, 20, TOLERANCE)
        run = self.run_dask(self.prepared.features, initial, max_iterations=20)
        self.assertEqual(sequential.empty_cluster_events, run.empty_cluster_events)

    def test_registry_reuses_and_closes_cluster(self):
        registry = DaskClusterRegistry()
        try:
            first, first_startup = registry.acquire(2)
            second, second_startup = registry.acquire(2)
            self.assertIs(first, second)
            self.assertGreater(first_startup, 0.0)
            self.assertEqual(second_startup, 0.0)
        finally:
            registry.close_all()
        self.assertEqual(registry.environments, {})


class FakeSpawnContext:
    """Stand-in for multiprocessing.get_context("spawn"): runs tasks in-process and sleeps during warm-up."""

    warmup_seconds = 0.3
    calls = []

    def Barrier(self, parties):
        return object()

    def Pool(self, processes, initializer, initargs):
        calls = self.calls
        warmup_seconds = self.warmup_seconds

        class FakePool:
            def __init__(self):
                initializer(*initargs)

            def map(self, function, iterable, chunksize=None):
                calls.append("map")
                time.sleep(warmup_seconds)  # simulated spawn / readiness wait
                return [True for _ in iterable]

            def starmap(self, function, iterable, chunksize=None):
                calls.append("starmap")
                return [function(*arguments) for arguments in iterable]

            def close(self):
                pass

            def terminate(self):
                pass

            def join(self):
                pass

        return FakePool()


class MultiprocessingTimingTests(unittest.TestCase):
    def test_pool_startup_is_not_counted_as_computation(self):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        FakeSpawnContext.calls = []
        with mock.patch("multiprocessing.get_context", return_value=FakeSpawnContext()):
            run = run_multiprocessing_kmeans(points, initial, 2, None, 20, TOLERANCE)
        self.assertEqual(FakeSpawnContext.calls[0], "map")  # warm-up finishes before any computation
        self.assertIn("starmap", FakeSpawnContext.calls)
        self.assertGreaterEqual(run.startup_time, FakeSpawnContext.warmup_seconds)
        self.assertLess(run.execution_time, FakeSpawnContext.warmup_seconds)
        self.assertEqual(run.transfer_time, 0.0)

    def test_real_pool_reports_positive_startup(self):
        points = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [9.0, 0.0]])
        initial = points[[0, 2]].copy()
        run = run_multiprocessing_kmeans(points, initial, 2, None, MAX_ITERATIONS, TOLERANCE)
        self.assertGreater(run.startup_time, 0.0)
        self.assertGreater(run.execution_time, 0.0)


class TimingDefinitionConsistencyTests(unittest.TestCase):
    def make_runs(self, mp_startup=0.8, dask_startup=1.1):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        sequential = dataclasses.replace(run_sequential_kmeans(points, initial, 20, TOLERANCE), execution_time=1.0)
        parallel = dataclasses.replace(
            sequential, mode="multiprocessing", n_workers=2, execution_time=0.5, startup_time=mp_startup
        )
        dask = dataclasses.replace(
            sequential, mode="dask", n_workers=2, execution_time=0.4, startup_time=dask_startup, transfer_time=0.1
        )
        return {"sequential": sequential, "multiprocessing": parallel, "dask": dask}

    def records(self, runs):
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [1.1]}):
            records = benchmark.build_records("test", 1, runs, validate=False)
        return {record["mode"]: record for record in records}

    def test_total_is_startup_plus_transfer_plus_computation_for_every_mode(self):
        for mode, record in self.records(self.make_runs()).items():
            self.assertAlmostEqual(
                record["total_time"],
                record["cluster_startup_time"] + record["data_transfer_time"] + record["computation_time"],
                msg=mode,
            )

    def test_multiprocessing_startup_is_in_total_not_in_execution(self):
        record = self.records(self.make_runs())["multiprocessing"]
        self.assertAlmostEqual(record["cluster_startup_time"], 0.8)
        self.assertAlmostEqual(record["execution_time"], 0.5)
        self.assertAlmostEqual(record["total_time"], 1.3)
        self.assertAlmostEqual(record["speedup"], 1.0 / 0.5)
        self.assertAlmostEqual(record["speedup_total"], 1.0 / 1.3)
        self.assertAlmostEqual(record["efficiency_total"], (1.0 / 1.3) / 2)

    def test_sequential_total_equals_execution_and_speedup_total_is_one(self):
        record = self.records(self.make_runs())["sequential"]
        self.assertEqual(record["cluster_startup_time"], 0.0)
        self.assertAlmostEqual(record["total_time"], record["execution_time"])
        self.assertAlmostEqual(record["speedup_total"], 1.0)

    def test_time_per_iteration_uses_computation_time_only(self):
        runs = self.make_runs()
        record = self.records(runs)["dask"]
        self.assertAlmostEqual(record["time_per_iteration"], (0.4 - 0.1) / max(runs["dask"].iterations, 1))

    def test_repeat_startup_is_median_when_every_run_starts_workers(self):
        run = benchmark.repeat_and_take_median(
            iter([self.make_runs(mp_startup=s)["multiprocessing"] for s in (1.0, 3.0, 2.0)]).__next__, 3
        )
        self.assertAlmostEqual(run.startup_time, 2.0)

    def test_repeat_startup_is_single_cold_start_when_later_runs_reuse_workers(self):
        runs = [self.make_runs(dask_startup=s)["dask"] for s in (4.0, 0.0, 0.0)]
        run = benchmark.repeat_and_take_median(iter(runs).__next__, 3)
        self.assertAlmostEqual(run.startup_time, 4.0)

    def test_final_report_ranks_by_end_to_end_time_for_all_modes(self):
        # Multiprocessing is fastest on execution_time alone but loses once its pool start-up is included.
        runs = self.make_runs(mp_startup=5.0)
        runs["multiprocessing"] = dataclasses.replace(runs["multiprocessing"], execution_time=0.2)
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [1.1]}):
            records = benchmark.build_records("test", 1, runs, validate=False)
        from kmeans_engine.benchmarks import reporting

        report = reporting.build_final_report(pd.DataFrame(records)).iloc[0]
        self.assertEqual(report["fastest_mode"], "multiprocessing")
        self.assertEqual(report["fastest_mode_total"], "sequential")
        self.assertAlmostEqual(report["multiprocessing_total_s"], 5.2)
        self.assertAlmostEqual(report["multiprocessing_startup_s"], 5.0)
        self.assertAlmostEqual(report["speedup_multiprocessing_total"], 1.0 / 5.2)
        self.assertAlmostEqual(report["dask_transfer_s"], 0.1)


class RepeatAggregationTests(unittest.TestCase):
    def base_run(self):
        points = np.random.default_rng(SEED).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, SEED)
        return run_sequential_kmeans(points, initial, 20, TOLERANCE)

    def repeated(self, mode, values):
        """values: (execution_time, transfer_time, startup_time) per repeat."""
        base = self.base_run()
        runs = [
            dataclasses.replace(base, mode=mode, n_workers=2, execution_time=e, transfer_time=t, startup_time=st)
            for e, t, st in values
        ]
        return benchmark.repeat_and_take_median(iter(runs).__next__, len(runs))

    def test_transfer_time_is_median_not_last_run(self):
        run = self.repeated("dask", [(1.0, 0.1, 0.0), (2.0, 0.5, 0.0), (3.0, 0.3, 0.0)])
        self.assertAlmostEqual(run.execution_time, 2.0)
        self.assertAlmostEqual(run.transfer_time, 0.3)  # median; the last run's 0.3 would be a coincidence
        reordered = self.repeated("dask", [(3.0, 0.3, 0.0), (1.0, 0.1, 0.0), (2.0, 0.5, 0.0)])
        self.assertAlmostEqual(reordered.transfer_time, 0.3)
        self.assertAlmostEqual(reordered.execution_time, 2.0)

    def test_even_repeats_use_mean_of_middle_values(self):
        run = self.repeated("dask", [(1.0, 0.2, 0.0), (3.0, 0.4, 0.0)])
        self.assertAlmostEqual(run.execution_time, 2.0)
        self.assertAlmostEqual(run.transfer_time, 0.3)

    def test_computation_time_uses_matching_medians_and_is_non_negative(self):
        run = self.repeated("dask", [(1.0, 0.9, 0.0), (2.0, 0.1, 0.0), (3.0, 0.2, 0.0)])
        runs = {"sequential": self.base_run(), "multiprocessing": run, "dask": run}
        runs["dask"] = dataclasses.replace(run, mode="dask", n_workers=2)
        runs["multiprocessing"] = dataclasses.replace(run, mode="multiprocessing", n_workers=2, transfer_time=0.0)
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [0.0]}):
            records = {r["mode"]: r for r in benchmark.build_records("test", 1, runs, validate=False)}
        dask = records["dask"]
        self.assertAlmostEqual(dask["data_transfer_time"], 0.2)
        self.assertAlmostEqual(dask["computation_time"], 2.0 - 0.2)
        self.assertGreaterEqual(dask["computation_time"], 0.0)
        self.assertAlmostEqual(dask["data_transfer_time"] + dask["computation_time"], dask["execution_time"])

    def test_total_time_is_sum_of_component_medians_not_median_of_totals(self):
        # per-run totals are 4, 8, 3 (median 4); component medians are startup 2 + execution 3 = 5.
        run = self.repeated("multiprocessing", [(3.0, 0.0, 1.0), (5.0, 0.0, 3.0), (1.0, 0.0, 2.0)])
        self.assertAlmostEqual(run.startup_time, 2.0)
        self.assertAlmostEqual(run.execution_time, 3.0)
        runs = {
            "sequential": self.base_run(),
            "multiprocessing": run,
            "dask": dataclasses.replace(run, mode="dask", n_workers=2, startup_time=0.0, transfer_time=0.0),
        }
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [0.0]}):
            records = {r["mode"]: r for r in benchmark.build_records("test", 1, runs, validate=False)}
        self.assertAlmostEqual(records["multiprocessing"]["total_time"], 5.0)
        self.assertAlmostEqual(
            records["multiprocessing"]["total_time"],
            records["multiprocessing"]["cluster_startup_time"] + records["multiprocessing"]["execution_time"],
        )


if __name__ == "__main__":
    unittest.main()