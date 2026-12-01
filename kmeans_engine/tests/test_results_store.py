import csv
import dataclasses
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from kmeans_engine import kmeans_core
from kmeans_engine.benchmarks import benchmark, results_store
from kmeans_engine.sequential import run_sequential_kmeans

STAMP = "2026-01-01 10:00:00"


def sample_rows(size=5_000, scale=1.0, stamp=STAMP):
    """Three rows (one per mode) for a hypothetical dataset size. These never touch the real results folder."""
    return [
        results_store.make_row(size, "Sequential", 10, True, 0.1 * scale, 0, 0.1 * scale, 1000.5, 1.0, stamp),
        results_store.make_row(size, "Multiprocessing", 10, True, 0.05 * scale, 2.0, 2.05 * scale, 1000.5, 0.048, stamp),
        results_store.make_row(size, "Dask", 10, True, 0.2 * scale, 1.0, 1.2 * scale, 1000.5, 0.083, stamp),
    ]


def build_record(mode, n_rows=5_000, execution=0.1, startup=0.0, speedup_total=1.0, inertia=1000.5):
    return {
        "n_rows": n_rows, "mode": mode, "iterations": 10, "converged": True, "execution_time": execution,
        "cluster_startup_time": startup, "total_time": startup + execution, "inertia": inertia,
        "speedup_total": speedup_total, "speedup": 99.0,  # deliberately different: must not be the one saved
    }


class ResultsTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = os.path.join(self._tmp.name, "results")  # does not exist yet

    def read_raw(self):
        with open(results_store.csv_path(self.dir), newline="", encoding="utf-8") as handle:
            return list(csv.reader(handle))

    def report_text(self):
        with open(results_store.report_path(self.dir), encoding="utf-8") as handle:
            return handle.read()


class CsvCreationTests(ResultsTestCase):
    def test_creates_folder_and_csv_with_required_columns(self):
        path = results_store.ensure_results_files(self.dir)
        self.assertTrue(os.path.isfile(path))
        self.assertEqual(self.read_raw(), [results_store.CSV_COLUMNS])
        self.assertEqual(results_store.CSV_COLUMNS[:10], [
            "Dataset Size", "Mode", "Iterations", "Converged", "Execution Time", "Startup Time", "Total Time",
            "Inertia", "Speedup", "Experiment Date and Time"])
        for required in ("Number of Workers", "Data Transfer Time", "Computation Time", "Run ID", "Experiment"):
            self.assertIn(required, results_store.CSV_COLUMNS)

    def test_ensure_does_not_overwrite_existing_csv(self):
        results_store.append_results(sample_rows(), self.dir)
        before = self.read_raw()
        results_store.ensure_results_files(self.dir)
        self.assertEqual(self.read_raw(), before)

    def test_unexpected_header_is_refused_and_file_untouched(self):
        os.makedirs(self.dir)
        path = results_store.csv_path(self.dir)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("a,b\n1,2\n")
        with self.assertRaises(ValueError):
            results_store.append_results(sample_rows(), self.dir)
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "a,b\n1,2\n")

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            results_store.make_row(10, "gpu", 1, True, 1, 0, 1, 1, 1)


class SavingTests(ResultsTestCase):
    def test_saves_new_results(self):
        added, skipped = results_store.append_results(sample_rows(), self.dir)
        self.assertEqual((added, skipped), (3, 0))
        rows = results_store.read_results(self.dir)
        self.assertEqual([row["Mode"] for row in rows], ["Sequential", "Multiprocessing", "Dask"])
        self.assertEqual(rows[1]["Dataset Size"], "5000")
        self.assertEqual(rows[1]["Startup Time"], "2.000000")
        self.assertEqual(rows[0]["Startup Time"], "0")
        self.assertEqual(rows[0]["Experiment Date and Time"], STAMP)

    def test_timestamp_is_added_automatically(self):
        row = results_store.make_row(10, "dask", 1, True, 1, 0, 1, 1, 1)
        self.assertEqual(row["Mode"], "Dask")
        self.assertRegex(row["Experiment Date and Time"], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")

    def test_benchmark_record_mapping_keeps_timing_definitions(self):
        row = results_store.record_to_row(build_record("multiprocessing", execution=0.25, startup=3.0, speedup_total=0.07), STAMP)
        self.assertEqual(row["Mode"], "Multiprocessing")
        self.assertEqual(row["Execution Time"], "0.250000")
        self.assertEqual(row["Startup Time"], "3.000000")
        self.assertEqual(row["Total Time"], "3.250000")   # startup + execution, as build_records defines it
        self.assertEqual(row["Speedup"], "0.070000")      # speedup_total, not the execution-only speedup

    def test_save_benchmark_records_writes_csv_and_report(self):
        records = [build_record("sequential"), build_record("multiprocessing", startup=2.0, speedup_total=0.05),
                   build_record("dask", startup=1.0, speedup_total=0.09)]
        self.assertEqual(results_store.save_benchmark_records(records, self.dir, STAMP), (3, 0))
        self.assertEqual(len(results_store.read_results(self.dir)), 3)
        self.assertTrue(os.path.isfile(results_store.report_path(self.dir)))


class AppendAndDuplicateTests(ResultsTestCase):
    def test_append_preserves_previous_records(self):
        results_store.append_results(sample_rows(5_000), self.dir)
        first = self.read_raw()
        results_store.append_results(sample_rows(20_000), self.dir)
        after = self.read_raw()
        self.assertEqual(after[:len(first)], first)       # earlier lines byte-for-byte identical, in place
        self.assertEqual(len(after), len(first) + 3)

    def test_duplicates_are_not_added(self):
        results_store.append_results(sample_rows(), self.dir)
        before = self.read_raw()
        added, skipped = results_store.append_results(sample_rows(stamp="2030-05-05 05:05:05"), self.dir)
        self.assertEqual((added, skipped), (0, 3))        # same measurement, different timestamp: still a duplicate
        self.assertEqual(self.read_raw(), before)

    def test_duplicates_inside_one_batch_are_collapsed(self):
        rows = sample_rows() + sample_rows()
        self.assertEqual(results_store.append_results(rows, self.dir), (3, 3))

    def test_rerun_with_different_timings_is_kept_as_new_record(self):
        results_store.append_results(sample_rows(scale=1.0), self.dir)
        added, _ = results_store.append_results(sample_rows(scale=1.5, stamp="2026-02-02 12:00:00"), self.dir)
        self.assertEqual(added, 3)
        self.assertEqual(len(results_store.read_results(self.dir)), 6)

    def test_missing_trailing_newline_does_not_corrupt_last_row(self):
        results_store.append_results(sample_rows(5_000), self.dir)
        path = results_store.csv_path(self.dir)
        with open(path, "rb") as handle:
            content = handle.read().rstrip(b"\r\n")
        with open(path, "wb") as handle:
            handle.write(content)
        results_store.append_results(sample_rows(6_000), self.dir)
        self.assertEqual(len(results_store.read_results(self.dir)), 6)


class ExistingResultsTests(ResultsTestCase):
    EXPECTED = {
        (10_000, "Sequential"): ("13", "True", "0.017482", "0", "0.017482", "17231.752702", "1.000000"),
        (10_000, "Multiprocessing"): ("13", "True", "0.018927", "3.669301", "3.688229", "17231.752702", "0.004740"),
        (10_000, "Dask"): ("13", "True", "0.512076", "1.383179", "1.895255", "17231.752702", "0.009224"),
        (100_000, "Sequential"): ("15", "True", "0.679215", "0", "0.679215", "172142.895215", "1.000000"),
        (100_000, "Multiprocessing"): ("15", "True", "0.343139", "6.215811", "6.558950", "172142.895215", "0.103555"),
        (100_000, "Dask"): ("15", "True", "1.018589", "2.221481", "3.240070", "172142.895215", "0.209630"),
    }

    def test_supplied_results_recorded_exactly(self):
        results_store.register_existing_results(self.dir, STAMP)
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 6)
        for row in rows:
            expected = self.EXPECTED[(int(row["Dataset Size"]), row["Mode"])]
            actual = (row["Iterations"], row["Converged"], row["Execution Time"], row["Startup Time"],
                      row["Total Time"], row["Inertia"], row["Speedup"])
            self.assertEqual(actual, expected)

    def test_registration_is_idempotent(self):
        results_store.register_existing_results(self.dir, STAMP)
        before = self.read_raw()
        self.assertEqual(results_store.register_existing_results(self.dir, "2031-01-01 00:00:00"), (0, 6))
        self.assertEqual(self.read_raw(), before)

    def test_registration_keeps_other_records(self):
        results_store.append_results(sample_rows(50_000), self.dir)
        results_store.register_existing_results(self.dir, STAMP)
        sizes = {int(row["Dataset Size"]) for row in results_store.read_results(self.dir)}
        self.assertEqual(sizes, {10_000, 50_000, 100_000})

    def test_supplied_total_equals_startup_plus_execution(self):
        for size, mode in self.EXPECTED:
            _, _, execution, startup, total, _, _ = self.EXPECTED[(size, mode)]
            # supplied values are rounded to 6 decimals independently, so allow up to 1.5e-6 of rounding difference
            self.assertLessEqual(abs(float(execution) + float(startup) - float(total)), 1.5e-6)


class ReportTests(ResultsTestCase):
    def test_report_generated_with_required_sections(self):
        results_store.register_existing_results(self.dir, STAMP)
        text = self.report_text()
        for heading in ["Project and experiment overview", "Tested dataset sizes", "Benchmark results per dataset size",
                        "Performance comparison", "Execution time versus startup overhead",
                        "Convergence and inertia consistency checks"]:
            self.assertIn(heading, text)
        self.assertIn("### 10,000 rows", text)
        self.assertIn("### 100,000 rows", text)
        self.assertIn("1,000,000-row experiment was NOT performed", text)
        self.assertIn("172142.895215", text)

    def test_report_consistency_checks_pass_for_supplied_results(self):
        results_store.register_existing_results(self.dir, STAMP)
        section = self.report_text().split("## 6.")[1].split("## 7.")[0]
        self.assertNotIn("FAIL", section)
        self.assertEqual(section.count("PASS"), 6)

    def test_report_flags_inertia_mismatch(self):
        rows = sample_rows()
        rows[2]["Inertia"] = "1234.000000"
        results_store.append_results(rows, self.dir)
        self.assertIn("FAIL", self.report_text().split("## 6.")[1].split("## 7.")[0])

    def test_report_updates_when_results_are_appended(self):
        results_store.register_existing_results(self.dir, STAMP)
        self.assertNotIn("### 20,000 rows", self.report_text())
        results_store.append_results(sample_rows(20_000), self.dir)
        text = self.report_text()
        self.assertIn("### 20,000 rows", text)
        self.assertIn("### 10,000 rows", text)            # earlier sizes survive the update

    def test_report_is_derived_from_csv_only(self):
        results_store.register_existing_results(self.dir, STAMP)
        results_store.generate_report(self.dir)
        first = self.report_text()
        results_store.generate_report(self.dir)
        self.assertEqual(self.report_text(), first)

    def test_report_with_no_results(self):
        results_store.ensure_results_files(self.dir)
        results_store.generate_report(self.dir)
        self.assertIn("No results have been recorded yet", self.report_text())

    def test_one_million_statement_only_when_not_present(self):
        results_store.append_results(sample_rows(1_000_000), self.dir)
        self.assertNotIn("was NOT performed", self.report_text())

    def test_latest_run_shown_but_all_runs_listed(self):
        results_store.append_results(sample_rows(5_000, scale=1.0), self.dir)
        results_store.append_results(sample_rows(5_000, scale=2.0, stamp="2026-02-02 12:00:00"), self.dir)
        text = self.report_text()
        history = text.split("## 8.")[1]
        self.assertIn("2026-01-01 10:00:00", history)
        self.assertIn("2026-02-02 12:00:00", history)
        self.assertEqual(history.count("| Sequential |"), 2)


class MultipleDatasetSizeTests(ResultsTestCase):
    def test_multiple_sizes_kept_separate(self):
        for size in (10_000, 100_000, 250_000):
            results_store.append_results(sample_rows(size, scale=size / 10_000), self.dir)
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 9)
        for size in (10_000, 100_000, 250_000):
            self.assertEqual(sorted(r["Mode"] for r in rows if int(r["Dataset Size"]) == size),
                             ["Dask", "Multiprocessing", "Sequential"])
        text = self.report_text()
        self.assertIn("**10,000** rows, **100,000** rows, **250,000** rows", text)

    def test_same_measurement_at_different_sizes_is_not_a_duplicate(self):
        results_store.append_results(sample_rows(5_000), self.dir)
        self.assertEqual(results_store.append_results(sample_rows(6_000), self.dir), (3, 0))


def detailed_rows(size=5_000, run_id="aaaa1111-dataset_size-1", experiment="dataset_size", modes=None, scale=1.0,
                  stamp=STAMP, workers=2):
    values = {
        "Sequential": (0.1 * scale, 0, 0.1 * scale, 1.0),
        "Multiprocessing": (0.05 * scale, 2.0, 2.05 * scale, 0.048),
        "Dask": (0.2 * scale, 1.0, 1.2 * scale, 0.083),
    }
    rows = []
    for mode in modes or ("Sequential", "Multiprocessing", "Dask"):
        execution, startup, total, speedup = values[mode]
        details = {
            "Experiment": experiment, "Run ID": run_id, "Number of Clusters": 5, "Number of Workers": workers,
            "Number of Chunks": 2, "Chunk Size": 2_500, "Max Iterations": 300, "Tolerance": 1e-4,
            "Data Transfer Time": 0.01, "Computation Time": execution - 0.01, "Timing Repeats": 3,
            "Empty Cluster Events": 0, "Validation Passed": True,
        }
        rows.append(results_store.make_row(size, mode, 10, True, execution, startup, total, 1000.5, speedup, stamp, details))
    return rows


class DetailedRecordTests(ResultsTestCase):
    def test_run_details_are_saved_in_the_csv(self):
        results_store.append_results(detailed_rows(), self.dir)
        row = results_store.read_results(self.dir)[1]
        self.assertEqual(row["Experiment"], "dataset_size")
        self.assertEqual(row["Number of Workers"], "2")
        self.assertEqual(row["Number of Clusters"], "5")
        self.assertEqual(row["Chunk Size"], "2500")
        self.assertEqual(row["Max Iterations"], "300")
        self.assertEqual(row["Tolerance"], "0.0001")
        self.assertEqual(row["Data Transfer Time"], "0.010000")
        self.assertEqual(row["Timing Repeats"], "3")
        self.assertEqual(row["Validation Passed"], "True")
        self.assertEqual(row["Run ID"], "aaaa1111-dataset_size-1")

    def test_same_run_id_and_mode_is_a_duplicate_even_with_different_timings(self):
        results_store.append_results(detailed_rows(scale=1.0), self.dir)
        before = self.read_raw()
        self.assertEqual(results_store.append_results(detailed_rows(scale=1.7), self.dir), (0, 3))
        self.assertEqual(self.read_raw(), before)

    def test_new_run_id_is_a_new_record(self):
        results_store.append_results(detailed_rows(run_id="aaaa1111-dataset_size-1"), self.dir)
        self.assertEqual(results_store.append_results(detailed_rows(run_id="aaaa1111-dataset_size-2"), self.dir), (3, 0))
        self.assertEqual(len(results_store.read_results(self.dir)), 6)

    def test_existing_results_have_empty_detail_columns(self):
        results_store.register_existing_results(self.dir, STAMP)
        for row in results_store.read_results(self.dir):
            for column in results_store.DETAIL_COLUMNS:
                self.assertEqual(row[column], "")

    def test_registering_existing_results_after_new_runs_is_still_idempotent(self):
        results_store.register_existing_results(self.dir, STAMP)
        results_store.append_results(detailed_rows(), self.dir)
        self.assertEqual(results_store.register_existing_results(self.dir, "2031-01-01 00:00:00"), (0, 6))


class LegacyFileMigrationTests(ResultsTestCase):
    LEGACY = (
        "Dataset Size,Mode,Iterations,Converged,Execution Time,Startup Time,Total Time,Inertia,Speedup,"
        "Experiment Date and Time\r\n"
        "10000,Sequential,13,True,0.017482,0,0.017482,17231.752702,1.000000,2026-11-30 16:26:21\r\n"
        "10000,Multiprocessing,13,True,0.018927,3.669301,3.688229,17231.752702,0.004740,2026-11-30 16:26:21\r\n"
        "10000,Dask,13,True,0.512076,1.383179,1.895255,17231.752702,0.009224,2026-11-30 16:26:21\r\n"
    )

    def write_legacy(self):
        os.makedirs(self.dir)
        with open(results_store.csv_path(self.dir), "w", newline="", encoding="utf-8") as handle:
            handle.write(self.LEGACY)

    def test_legacy_file_keeps_every_record_when_new_columns_are_added(self):
        self.write_legacy()
        original = [line.split(",") for line in self.LEGACY.split("\r\n") if line][1:]
        results_store.append_results(detailed_rows(size=20_000), self.dir)
        raw = self.read_raw()
        self.assertEqual(raw[0], results_store.CSV_COLUMNS)
        self.assertEqual([row[:10] for row in raw[1:4]], original)
        for row in raw[1:4]:
            self.assertEqual(len(row), len(results_store.CSV_COLUMNS))
            self.assertEqual(row[10:], [""] * len(results_store.DETAIL_COLUMNS))
        self.assertEqual(len(raw), 7)

    def test_legacy_file_can_be_read_without_being_modified(self):
        self.write_legacy()
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2]["Startup Time"], "1.383179")
        with open(results_store.csv_path(self.dir), newline="", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), self.LEGACY)

    def test_resaving_legacy_results_after_migration_adds_nothing(self):
        self.write_legacy()
        results_store.append_results(detailed_rows(size=20_000), self.dir)
        self.assertEqual(results_store.register_existing_results(self.dir, STAMP), (3, 3))
        self.assertEqual(results_store.register_existing_results(self.dir, STAMP), (0, 6))


class IncompleteReportTests(ResultsTestCase):
    def section(self, number, following):
        return self.report_text().split(f"## {number}.")[1].split(f"## {following}.")[0]

    def test_missing_mode_is_incomplete_never_pass(self):
        results_store.append_results(detailed_rows(modes=("Sequential", "Multiprocessing")), self.dir)
        convergence = self.section(6, 7)
        self.assertIn("INCOMPLETE", convergence)
        self.assertNotIn("PASS", convergence)
        comparison = self.section(4, 5)
        self.assertIn("INCOMPLETE", comparison)
        self.assertIn("INCOMPLETE", self.section(7, 8))

    def test_latest_incomplete_run_is_not_mixed_with_an_older_complete_run(self):
        results_store.append_results(detailed_rows(run_id="aaaa1111-dataset_size-1"), self.dir)
        self.assertNotIn("INCOMPLETE", self.section(6, 7))
        results_store.append_results(
            detailed_rows(run_id="aaaa1111-dataset_size-2", modes=("Sequential", "Multiprocessing"), scale=2.0), self.dir
        )
        convergence = self.section(6, 7)
        self.assertIn("INCOMPLETE", convergence)
        self.assertNotIn("PASS", convergence)

    def test_complete_run_still_passes(self):
        results_store.append_results(detailed_rows(), self.dir)
        convergence = self.section(6, 7)
        self.assertEqual(convergence.count("PASS"), 3)
        self.assertNotIn("INCOMPLETE", convergence)

    def test_other_experiments_are_listed_in_history_but_not_mixed_into_the_size_comparison(self):
        results_store.append_results(detailed_rows(size=5_000), self.dir)
        results_store.append_results(
            detailed_rows(size=5_000, run_id="aaaa1111-workers-2", experiment="workers", workers=4, scale=3.0), self.dir
        )
        text = self.report_text()
        self.assertEqual(text.split("### 5,000 rows")[1].split("## 4.")[0].count("| Sequential |"), 1)
        self.assertIn("| workers | 4 |", text.split("## 8.")[1])
        self.assertIn("0.100000", text.split("### 5,000 rows")[1].split("## 4.")[0])

    def test_experiment_overview_reports_incomplete_complete_and_missing_experiments(self):
        results_store.append_results(
            detailed_rows(experiment="synthetic", run_id="aaaa1111-synthetic-1", modes=("Sequential", "Multiprocessing")),
            self.dir,
        )
        results_store.append_results(
            detailed_rows(experiment="cold_warm_dask_cold", run_id="aaaa1111-cold_warm_dask_cold-2", modes=("Dask",)),
            self.dir,
        )
        overview = self.report_text().split("## 9.")[1]
        self.assertIn("| synthetic | 1 | 2 | INCOMPLETE |", overview)
        self.assertIn("| cold_warm_dask_cold | 1 | 1 | COMPLETE |", overview)
        self.assertIn("| tolerance | 0 | 0 | N/A |", overview)
        self.assertNotIn("PASS", overview)

    def test_supplied_results_note_only_appears_when_such_rows_exist(self):
        results_store.append_results(detailed_rows(), self.dir)
        self.assertNotIn("supplied to the project", self.report_text())
        results_store.register_existing_results(self.dir, STAMP)
        self.assertIn("the 6 row(s) with Experiment N/A", self.report_text())

    def test_report_with_only_other_experiments_does_not_crash(self):
        results_store.append_results(detailed_rows(experiment="workers", run_id="aaaa1111-workers-1"), self.dir)
        text = self.report_text()
        self.assertIn("No dataset-size results", text)
        self.assertIn("## 8.", text)


class PerRunSavingTests(ResultsTestCase):
    def setUp(self):
        super().setUp()
        points = np.random.default_rng(42).normal(size=(200, 2))
        initial = kmeans_core.initialize_centroids(points, 2, 42)
        self.prepared = mock.Mock(features=points, n_rows=200)
        self.initial = initial
        self.sequential = run_sequential_kmeans(points, initial, 20, 1e-4)
        self.parallel = dataclasses.replace(
            self.sequential, mode="multiprocessing", n_workers=2, n_chunks=2, execution_time=0.5, startup_time=1.0
        )
        self.dask = dataclasses.replace(
            self.sequential, mode="dask", n_workers=2, n_chunks=2, execution_time=0.4, startup_time=2.0,
            transfer_time=0.1,
        )
        benchmark.PENDING_RECORDS.clear()
        self.addCleanup(benchmark.PENDING_RECORDS.clear)
        patcher = mock.patch.object(results_store, "RESULTS_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def patched_engines(self, dask_side_effect=None):
        return (
            mock.patch.object(benchmark, "run_sequential_kmeans", side_effect=lambda *a, **k: dataclasses.replace(self.sequential)),
            mock.patch.object(benchmark, "run_multiprocessing_kmeans", side_effect=lambda *a, **k: dataclasses.replace(self.parallel)),
            mock.patch.object(
                benchmark, "run_dask_kmeans",
                side_effect=dask_side_effect or (lambda *a, **k: dataclasses.replace(self.dask)),
            ),
        )

    def run_configuration(self, dask_side_effect=None, configuration_id=1):
        sequential_patch, parallel_patch, dask_patch = self.patched_engines(dask_side_effect)
        with sequential_patch, parallel_patch, dask_patch:
            return benchmark.run_configuration(
                self.prepared, 2, 2, None, 20, 1e-4, 42, 1, experiment_name="workers", configuration_id=configuration_id
            )

    def test_every_run_is_saved_with_its_own_details(self):
        self.run_configuration()
        rows = results_store.read_results(self.dir)
        self.assertEqual([row["Mode"] for row in rows], ["Sequential", "Multiprocessing", "Dask"])
        self.assertEqual({row["Run ID"] for row in rows}, {benchmark.make_run_id("workers", 1)})
        self.assertEqual({row["Experiment"] for row in rows}, {"workers"})
        self.assertEqual([row["Number of Workers"] for row in rows], ["1", "2", "2"])
        self.assertEqual(rows[2]["Startup Time"], "2.000000")
        self.assertEqual(rows[2]["Execution Time"], "0.400000")
        self.assertEqual(rows[2]["Total Time"], "2.400000")
        self.assertEqual(rows[2]["Data Transfer Time"], "0.100000")
        self.assertEqual(rows[2]["Computation Time"], "0.300000")
        self.assertEqual(rows[1]["Startup Time"], "1.000000")
        self.assertEqual(rows[0]["Startup Time"], "0")
        self.assertEqual({row["Validation Passed"] for row in rows}, {"True"})

    def test_results_before_a_failing_run_stay_saved(self):
        def failing(*args, **kwargs):
            raise RuntimeError("dask failed")

        with self.assertRaises(RuntimeError):
            self.run_configuration(dask_side_effect=failing)
        rows = results_store.read_results(self.dir)
        self.assertEqual([row["Mode"] for row in rows], ["Sequential", "Multiprocessing"])

    def test_previous_results_are_kept_when_a_later_run_is_added(self):
        results_store.register_existing_results(self.dir, STAMP)
        self.run_configuration()
        self.run_configuration(configuration_id=2)
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(1 for row in rows if row["Run ID"] == ""), 6)

    def test_saving_the_same_run_twice_does_not_duplicate_it(self):
        runs = self.run_configuration()
        record = benchmark.build_record("workers", 1, "dask", runs["dask"], runs["sequential"])
        self.assertEqual(benchmark.save_records([record]), (0, 1))
        self.assertEqual(len(results_store.read_results(self.dir)), 3)

    def test_dask_startup_is_taken_from_the_current_run_not_from_registry_history(self):
        with mock.patch.object(benchmark.DASK_REGISTRY, "startup_log", {2: [7.0, 8.0, 9.0]}):
            self.run_configuration()
        self.assertEqual(results_store.read_results(self.dir)[2]["Startup Time"], "2.000000")

    def test_reused_dask_cluster_reports_zero_startup(self):
        self.dask = dataclasses.replace(self.dask, startup_time=0.0)
        self.run_configuration()
        row = results_store.read_results(self.dir)[2]
        self.assertEqual(row["Startup Time"], "0")
        self.assertEqual(row["Total Time"], row["Execution Time"])

    def test_failed_save_is_kept_pending_and_written_by_flush(self):
        runs = self.run_configuration()
        records = [benchmark.build_record("demo", 5, mode, runs[mode], runs["sequential"]) for mode in benchmark.MODE_ORDER]
        with mock.patch.object(results_store, "save_benchmark_records", side_effect=OSError("file is locked")):
            self.assertIsNone(benchmark.save_records(records[:1]))
            self.assertIsNone(benchmark.save_records(records[1:2]))
            with self.assertRaises(RuntimeError):
                benchmark.flush_pending_results()
        self.assertEqual(len(benchmark.PENDING_RECORDS), 2)
        benchmark.flush_pending_results()
        self.assertEqual(benchmark.PENDING_RECORDS, [])
        self.assertEqual(sum(1 for row in results_store.read_results(self.dir) if row["Experiment"] == "demo"), 2)

    def test_record_run_saves_a_single_run(self):
        record = benchmark.record_run("demo", 9, self.sequential, self.sequential)
        self.assertEqual(record["mode"], "sequential")
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["Experiment"], "demo")

    def test_experiment_group_saves_every_configuration_and_returns_group_records(self):
        sequential_patch, parallel_patch, dask_patch = self.patched_engines()
        defaults = {"n_rows": 200, "n_clusters": 2, "n_workers": 2, "chunk_size": None, "max_iterations": 20, "tolerance": 1e-4}
        benchmark.EXPERIMENT_RECORDS.clear()
        self.addCleanup(benchmark.EXPERIMENT_RECORDS.clear)
        with sequential_patch, parallel_patch, dask_patch:
            group = benchmark.run_experiment_group(
                "tolerance", [{"tolerance": 1e-2}, {"tolerance": 1e-4}], {200: self.prepared}, defaults, 42, 1
            )
        self.assertEqual(len(group), 6)
        rows = results_store.read_results(self.dir)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({row["Run ID"] for row in rows}), 2)

    def test_three_mode_run_is_saved_per_mode_under_its_experiment(self):
        saved_before_dask = []

        def dask_run(*args, **kwargs):
            saved_before_dask.extend(row["Mode"] for row in results_store.read_results(self.dir))
            return dataclasses.replace(self.dask)

        sequential_patch, parallel_patch, dask_patch = self.patched_engines(dask_run)
        with sequential_patch, parallel_patch, dask_patch:
            runs = benchmark.run_three_modes(self.prepared, 2, 2, None, 20, 1e-4, 42, experiment_name="synthetic")
        self.assertEqual(list(runs), ["sequential", "multiprocessing", "dask"])
        self.assertEqual(saved_before_dask, ["Sequential", "Multiprocessing"])
        rows = results_store.read_results(self.dir)
        self.assertEqual([row["Mode"] for row in rows], ["Sequential", "Multiprocessing", "Dask"])
        self.assertEqual({row["Experiment"] for row in rows}, {"synthetic"})
        self.assertEqual(len({row["Run ID"] for row in rows}), 1)
        self.assertEqual({row["Validation Passed"] for row in rows}, {"True"})

    def test_three_mode_run_without_experiment_name_saves_nothing(self):
        sequential_patch, parallel_patch, dask_patch = self.patched_engines()
        with sequential_patch, parallel_patch, dask_patch:
            benchmark.run_three_modes(self.prepared, 2, 2, None, 20, 1e-4, 42)
        self.assertEqual(results_store.read_results(self.dir), [])

    def test_three_mode_results_before_a_failing_mode_stay_saved(self):
        def failing(*args, **kwargs):
            raise RuntimeError("dask failed")

        sequential_patch, parallel_patch, dask_patch = self.patched_engines(failing)
        with sequential_patch, parallel_patch, dask_patch, self.assertRaises(RuntimeError):
            benchmark.run_three_modes(self.prepared, 2, 2, None, 20, 1e-4, 42, experiment_name="synthetic")
        self.assertEqual([row["Mode"] for row in results_store.read_results(self.dir)], ["Sequential", "Multiprocessing"])

    def test_cold_and_warm_runs_are_saved_as_independent_records(self):
        dask_runs = iter([
            dataclasses.replace(self.dask),
            dataclasses.replace(self.dask, startup_time=0.0, execution_time=0.3),
            dataclasses.replace(self.dask, startup_time=0.0, execution_time=0.5),
        ])
        sequential_patch, parallel_patch, dask_patch = self.patched_engines(lambda *a, **k: next(dask_runs))
        with sequential_patch, parallel_patch, dask_patch:
            table = benchmark.measure_cold_and_warm(self.prepared, self.initial, 2, 20, 1e-4, 2)
        self.assertEqual(len(table), 4)
        rows = results_store.read_results(self.dir)
        self.assertEqual(
            [row["Experiment"] for row in rows],
            ["cold_warm_sequential", "cold_warm_multiprocessing", "cold_warm_dask_cold", "cold_warm_dask_warm"],
        )
        self.assertEqual(len({row["Run ID"] for row in rows}), 4)
        cold, warm = rows[2], rows[3]
        self.assertEqual(cold["Startup Time"], "2.000000")
        self.assertEqual(cold["Timing Repeats"], "1")
        self.assertEqual(warm["Startup Time"], "0")
        self.assertEqual(warm["Execution Time"], "0.400000")
        self.assertEqual(warm["Total Time"], "0.400000")
        self.assertEqual(warm["Timing Repeats"], "2")

    def test_cold_run_is_saved_before_the_warm_runs_start(self):
        saved_at_warm_start = []
        calls = []

        def dask_run(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                saved_at_warm_start.extend(row["Experiment"] for row in results_store.read_results(self.dir))
            return dataclasses.replace(self.dask, startup_time=2.0 if len(calls) == 1 else 0.0)

        sequential_patch, parallel_patch, dask_patch = self.patched_engines(dask_run)
        with sequential_patch, parallel_patch, dask_patch:
            benchmark.measure_cold_and_warm(self.prepared, self.initial, 2, 20, 1e-4, 1)
        self.assertEqual(saved_at_warm_start, ["cold_warm_sequential", "cold_warm_multiprocessing", "cold_warm_dask_cold"])

    def test_cold_and_warm_recording_can_be_disabled(self):
        sequential_patch, parallel_patch, dask_patch = self.patched_engines()
        with sequential_patch, parallel_patch, dask_patch:
            benchmark.measure_cold_and_warm(self.prepared, self.initial, 2, 20, 1e-4, 1, record=False)
        self.assertEqual(results_store.read_results(self.dir), [])


if __name__ == "__main__":
    unittest.main()
