"""
Focused tests for the six fixes of the Member 3 scaling runner (``benchmarks/scaling_benchmark.py``).

 1. ``results/new/`` is an allowed output location (archived folders are still refused).
 2. Only ONE Pool / Dask cluster is alive at any time; clusters are never cached across configurations.
 3. Dask Cold timing contains the whole lifecycle: create + readiness probe + run + close.
 4. A failing configuration is recorded (ERROR / SKIPPED) and the experiment continues.
 5. Memory pre-flight is per configuration, uses the RAM free now, is labelled an estimate, and a
    MemoryError is isolated like any other failure.
 6. Sequential / Multiprocessing are measured by ``timed_runs.run_cold`` / ``run_warm`` themselves; the
    Dask protocol mirrors them; the speedup arithmetic is the documented one.

IMPORTANT - what is and is NOT tested here
------------------------------------------
Dask is NOT exercised for real: the sandbox these tests were written in has neither Dask nor Member 5's
``distributed_infrastructure``. The Dask tests use a FAKE infrastructure object (same ``create_cluster`` /
``close_cluster`` call shape the runner uses) and fake algorithm functions that return the sequential result.
They prove the runner's lifecycle / timing / isolation LOGIC, not that a real LocalCluster behaves. The
multiprocessing tests use real ``spawn`` Pools on a 300-node graph. Nothing large is run; everything is
written under temp directories. ``unittest`` style: runs under pytest and plain ``python -m unittest``.
"""

import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import multiprocessing as mp
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from graph_analytics import pagerank as pagerank_module
from graph_analytics.benchmarks import scaling_benchmark as sb
from graph_analytics.benchmarks.scaling_report import build_comparison_md, build_summary_md
from graph_analytics.degree_centrality import degree_centrality_sequential
from graph_analytics.graph_builder import generate_synthetic_graph
from graph_analytics.pagerank import pagerank_sequential
from graph_analytics.timed_runs import RunTiming

COMMON = ["--sizes", "300", "--repeats", "1", "--allow-saturation"]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_main(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        rc = sb.main(argv)
    return rc, out.getvalue()


def _only_run_dir(base: Path) -> Path:
    runs = [p for p in base.iterdir() if p.is_dir()]
    assert len(runs) == 1, runs
    return runs[0]


def _rows(run_dir: Path):
    with open(run_dir / sb.CSV_NAME, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Fakes (Dask is NOT available where these tests were written)
# --------------------------------------------------------------------------- #

class FakeInfra:
    """Stands in for Member 5's package: records every create / close and how many clusters are open."""

    def __init__(self, create_delay=0.0, close_delay=0.0, fail_close=False):
        self.create_delay, self.close_delay, self.fail_close = create_delay, close_delay, fail_close
        self.open = self.max_open = self.created = self.closed = 0
        self.events = []

    def create_cluster(self, n_workers, memory_limit="1GB"):
        time.sleep(self.create_delay)
        self.open += 1
        self.created += 1
        self.max_open = max(self.max_open, self.open)
        self.events.append(("create", n_workers, memory_limit))
        return ("cluster", n_workers), object()

    def close_cluster(self, cluster, client):
        time.sleep(self.close_delay)
        self.open -= 1
        self.closed += 1
        self.events.append(("close", cluster[1]))
        if self.fail_close:
            raise OSError("cluster close failed")


def fake_dask_functions(fail=None, call_log=None):
    """
    Fake ``degree_centrality_dask`` / ``pagerank_dask``: compute sequentially and label the result as Dask.
    ``fail`` maps (algorithm, n_workers) -> exception instance to raise instead.
    """
    fail = fail or {}

    def _maybe_fail(algorithm, n_workers):
        if call_log is not None:
            call_log.append((algorithm, n_workers))
        if (algorithm, n_workers) in fail:
            raise fail[(algorithm, n_workers)]

    def degree(graph, client=None, n_workers=2, chunk_size=None, **_):
        _maybe_fail("degree", n_workers)
        return dataclasses.replace(degree_centrality_sequential(graph), mode="dask", num_processes=n_workers)

    def pagerank(graph, client=None, n_workers=2, chunk_size=None, **kw):
        _maybe_fail("pagerank", n_workers)
        return dataclasses.replace(pagerank_sequential(graph, **kw), mode="dask", num_processes=n_workers)

    return degree, pagerank


@contextlib.contextmanager
def fake_dask(infra, fail=None, call_log=None):
    deg, pr = fake_dask_functions(fail, call_log)
    with mock.patch.object(sb, "load_infrastructure", lambda: infra), \
            mock.patch.object(sb, "verify_dask_ready", lambda client, expected, timeout=60.0: expected), \
            mock.patch.object(sb, "degree_centrality_dask", deg), \
            mock.patch.object(sb, "pagerank_dask", pr):
        yield infra


# --------------------------------------------------------------------------- #
# Fix 1: output directory
# --------------------------------------------------------------------------- #

class OutputDirectoryAllowed(unittest.TestCase):
    def test_real_default_directory_passes_validation_without_touching_the_disk(self):
        existed = Path(sb.DEFAULT_OUTPUT_DIR).exists()
        sb._reject_archived(sb.DEFAULT_OUTPUT_DIR)                          # must not raise
        sb._reject_archived(Path(sb.DEFAULT_OUTPUT_DIR) / "scaling_20260101_000000")
        self.assertEqual(Path(sb.DEFAULT_OUTPUT_DIR).exists(), existed)     # validation creates nothing

    def test_new_allowed_archived_refused_even_with_other_capitalisation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            with mock.patch.object(sb, "RESULTS_DIR", root):
                for ok in (root / "new", root / "new" / "deeper", root / "old_results_backup", root / "scratch"):
                    sb._reject_archived(ok)
                for bad in (root, root / "old_results", root / "old_results" / "x", root / "new_results",
                            root / "new_results" / "y" / "z", root / "OLD_RESULTS" / "x", root / "New_Results"):
                    with self.assertRaises(ValueError, msg=str(bad)):
                        sb._reject_archived(bad)
                    self.assertFalse(bad.exists(), f"{bad} must not be created by a refusal")

    def test_default_run_writes_into_results_new_and_leaves_archives_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            for name in ("old_results", "new_results"):
                (root / name).mkdir(parents=True)
                (root / name / "keep.csv").write_text("archived\n", encoding="utf-8")
            digests = {n: _digest(root / n / "keep.csv") for n in ("old_results", "new_results")}
            with mock.patch.object(sb, "RESULTS_DIR", root), mock.patch.object(sb, "DEFAULT_OUTPUT_DIR", root / "new"):
                rc, text = _run_main(COMMON + ["--modes", "multiprocessing", "--workers", "2",
                                               "--algorithms", "degree"])            # NO --output-dir
            self.assertEqual(rc, 0, text)
            run = _only_run_dir(root / "new")
            self.assertTrue(run.name.startswith("scaling_"))
            self.assertTrue((run / sb.CSV_NAME).is_file())
            self.assertEqual({n: _digest(root / n / "keep.csv") for n in digests}, digests)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["new", "new_results", "old_results"])

    def test_files_are_created_exclusively_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaling_results.csv"
            path.write_text("earlier\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                sb.CsvSink(path)
            with self.assertRaises(FileExistsError):
                sb._write_new(path, "new")
            self.assertEqual(path.read_text(encoding="utf-8"), "earlier\n")


# --------------------------------------------------------------------------- #
# Fixes 2 + 3: one cluster at a time, full Cold lifecycle (fake infrastructure)
# --------------------------------------------------------------------------- #

class DaskLifecycle(unittest.TestCase):
    def setUp(self):
        self.graph = generate_synthetic_graph(300, avg_degree=6, seed=1)

    def test_cold_dask_contains_create_probe_run_and_close(self):
        infra = FakeInfra(create_delay=0.20, close_delay=0.10)

        def slow_probe(client, expected, timeout=60.0):
            time.sleep(0.10)
            return expected

        deg, _ = fake_dask_functions()
        with mock.patch.object(sb, "verify_dask_ready", slow_probe), mock.patch.object(sb, "degree_centrality_dask", deg):
            run = sb._cold_dask("degree", self.graph, 2, None, {}, infra, "512MB", 5.0)
        t = run.timing
        self.assertEqual((t.run_kind, t.mode), ("cold", "distributed"))
        self.assertGreaterEqual(t.startup_seconds, 0.30)                  # create 0.2 + probe 0.1
        self.assertGreaterEqual(t.shutdown_seconds, 0.10)                 # close
        self.assertGreaterEqual(t.total_seconds, t.startup_seconds + t.execution_seconds + t.shutdown_seconds - 1e-3)
        self.assertLess(t.execution_seconds, t.startup_seconds)           # algorithm time excludes the lifecycle
        self.assertEqual([e[0] for e in infra.events], ["create", "close"])
        self.assertEqual(infra.events[0], ("create", 2, "512MB"))         # --dask-memory-limit is honoured
        self.assertEqual(infra.open, 0)

    def test_cluster_is_closed_when_the_algorithm_fails(self):
        infra = FakeInfra()
        deg, _ = fake_dask_functions(fail={("degree", 2): RuntimeError("algorithm boom")})
        with mock.patch.object(sb, "verify_dask_ready", lambda c, e, timeout=60.0: e), \
                mock.patch.object(sb, "degree_centrality_dask", deg):
            with self.assertRaisesRegex(RuntimeError, "algorithm boom"):
                sb._cold_dask("degree", self.graph, 2, None, {}, infra, "1GB", 5.0)
        self.assertEqual((infra.created, infra.closed, infra.open), (1, 1, 0))

    def test_cluster_is_closed_when_the_readiness_probe_fails(self):
        infra = FakeInfra()
        with mock.patch.object(sb, "verify_dask_ready", side_effect=RuntimeError("probe failed")):
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                sb._cold_dask("degree", self.graph, 2, None, {}, infra, "1GB", 5.0)
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                with sb._warm_session("degree", "dask", 2, sb._Env({}, infra=infra)):
                    self.fail("the body must not run when the probe failed")
        self.assertEqual((infra.created, infra.closed, infra.open), (2, 2, 0))

    def test_close_failure_is_reported_but_never_hides_the_original_error(self):
        deg_ok, _ = fake_dask_functions()
        with mock.patch.object(sb, "verify_dask_ready", lambda c, e, timeout=60.0: e), \
                mock.patch.object(sb, "degree_centrality_dask", deg_ok):
            with self.assertRaisesRegex(OSError, "cluster close failed"):          # nothing else failed
                sb._cold_dask("degree", self.graph, 2, None, {}, FakeInfra(fail_close=True), "1GB", 5.0)
        deg_bad, _ = fake_dask_functions(fail={("degree", 2): RuntimeError("algorithm boom")})
        infra = FakeInfra(fail_close=True)
        with mock.patch.object(sb, "verify_dask_ready", lambda c, e, timeout=60.0: e), \
                mock.patch.object(sb, "degree_centrality_dask", deg_bad):
            with self.assertRaisesRegex(RuntimeError, "algorithm boom") as ctx:     # the original propagates
                sb._cold_dask("degree", self.graph, 2, None, {}, infra, "1GB", 5.0)
        self.assertEqual(infra.closed, 1)
        self.assertTrue(any("cluster close failed" in n for n in getattr(ctx.exception, "__notes__", [])))

    def test_warm_session_excludes_lifecycle_from_the_window_and_always_closes(self):
        infra = FakeInfra(create_delay=0.15, close_delay=0.05)
        env = sb._Env({}, infra=infra)
        deg, _ = fake_dask_functions()
        with mock.patch.object(sb, "verify_dask_ready", lambda c, e, timeout=60.0: e), \
                mock.patch.object(sb, "degree_centrality_dask", deg):
            with sb._warm_session("degree", "dask", 2, env) as session:
                self.assertEqual(infra.open, 1)
                run = sb._warm_dask("degree", self.graph, session["client"], 2, None, {}, 5.0)
            self.assertEqual(infra.open, 0)
            self.assertIsNone(run.timing.startup_seconds)
            self.assertIsNone(run.timing.shutdown_seconds)
            self.assertLess(run.timing.total_seconds, 0.15)               # creation (0.15 s) is outside the window
            self.assertGreaterEqual(env.session_log[0]["create_s"], 0.15)  # ... but still logged
            with self.assertRaisesRegex(KeyError, "body failed"):
                with sb._warm_session("degree", "dask", 2, env):
                    raise KeyError("body failed")
        self.assertEqual((infra.created, infra.closed, infra.open), (2, 2, 0))

    def test_full_run_never_has_two_clusters_open_and_closes_every_one(self):
        with tempfile.TemporaryDirectory() as tmp, fake_dask(FakeInfra(create_delay=0.02, close_delay=0.01)) as infra:
            rc, text = _run_main(COMMON[:2] + ["--repeats", "2", "--allow-saturation", "--modes", "dask",
                                               "--workers", "2", "3", "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            # 2 algorithms x 2 worker counts x (2 cold repeats + 1 warm session) = 12 clusters
            self.assertEqual((infra.created, infra.closed, infra.open), (12, 12, 0))
            self.assertEqual(infra.max_open, 1)
            self.assertEqual([e[0] for e in infra.events], ["create", "close"] * 12)   # strictly alternating
            rows = [r for r in _rows(_only_run_dir(Path(tmp))) if r["mode"] == "dask"]
            self.assertEqual(len(rows), 4)
            for r in rows:
                self.assertEqual(r["correct"], "PASS")
                self.assertGreaterEqual(float(r["cold_startup_s"]), 0.02)       # creation is in Cold
                self.assertGreaterEqual(float(r["cold_shutdown_s"]), 0.01)      # closing is in Cold
                self.assertGreaterEqual(float(r["cold_total_s"]),
                                        float(r["cold_startup_s"]) + float(r["cold_exec_s"]) + float(r["cold_shutdown_s"]) - 1e-3)
                self.assertLess(float(r["warm_exec_median_s"]), float(r["cold_total_s"]))
            meta = json.loads((_only_run_dir(Path(tmp)) / sb.METADATA_NAME).read_text(encoding="utf-8"))
            self.assertEqual(len(meta["warm_sessions"]), 4)                      # one warm session per configuration
            self.assertTrue(all({"create_s", "close_s"} <= set(s) for s in meta["warm_sessions"]))

    def test_no_cluster_is_created_before_the_first_configuration(self):
        seen = []
        real = sb._run_configs
        with tempfile.TemporaryDirectory() as tmp, fake_dask(FakeInfra()) as infra:
            def spy(*args, **kw):
                seen.append(infra.created)          # clusters alive/created when the first configuration starts
                return real(*args, **kw)

            with mock.patch.object(sb, "_run_configs", spy):
                rc, _ = _run_main(COMMON + ["--modes", "dask", "--workers", "2", "--algorithms", "degree",
                                            "--output-dir", tmp])
            self.assertEqual(rc, 0)
        self.assertEqual(seen, [0])


# --------------------------------------------------------------------------- #
# Fix 4: failure isolation
# --------------------------------------------------------------------------- #

class FailureIsolation(unittest.TestCase):
    def test_failing_dask_configurations_are_recorded_and_the_rest_continue(self):
        fail = {("degree", 3): RuntimeError("boom in degree"), ("pagerank", 3): MemoryError("out of memory")}
        with tempfile.TemporaryDirectory() as tmp, fake_dask(FakeInfra(), fail=fail) as infra:
            rc, text = _run_main(COMMON + ["--modes", "dask", "--workers", "2", "3", "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            run = _only_run_dir(Path(tmp))
            rows = _rows(run)
            by = {(r["algorithm"], r["mode"], r["workers"]): r for r in rows}
            self.assertEqual(by[("degree", "dask", "3")]["status"], "ERROR")
            self.assertIn("boom in degree", by[("degree", "dask", "3")]["error"])
            self.assertEqual(by[("pagerank", "dask", "3")]["status"], "ERROR")
            self.assertIn("MemoryError", by[("pagerank", "dask", "3")]["error"])     # isolated like any failure
            for key in (("degree", "dask", "2"), ("pagerank", "dask", "2"),
                        ("degree", "sequential", "1"), ("pagerank", "sequential", "1")):
                self.assertEqual((by[key]["status"], by[key]["correct"]), ("OK", "PASS"), key)
            self.assertEqual(by[("degree", "dask", "3")]["cold_total_s"], "")          # no invented numbers
            self.assertEqual((infra.open, infra.created, infra.closed), (0, infra.created, infra.created))
            comparison = (run / sb.COMPARISON_NAME).read_text(encoding="utf-8")
            self.assertIn("Configurations without a measurement", comparison)
            self.assertIn("boom in degree", comparison)
            summary = (run / sb.SUMMARY_NAME).read_text(encoding="utf-8")
            self.assertIn("Configurations without a measurement", summary)
            meta = json.loads((run / sb.METADATA_NAME).read_text(encoding="utf-8"))
            self.assertEqual(sorted(p["status"] for p in meta["problems"]), ["ERROR", "ERROR"])

    def test_failing_multiprocessing_configuration_leaves_no_pool_behind(self):
        real = pagerank_module.pagerank_multiprocessing

        def flaky(graph, *args, **kwargs):
            if kwargs.get("num_processes") == 3:
                raise ValueError("mp boom")
            return real(graph, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pagerank_module, "pagerank_multiprocessing", flaky):
            rc, text = _run_main(COMMON + ["--modes", "multiprocessing", "--workers", "2", "3",
                                           "--algorithms", "pagerank", "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            by = {r["workers"]: r for r in _rows(_only_run_dir(Path(tmp))) if r["mode"] == "multiprocessing"}
            self.assertEqual(by["3"]["status"], "ERROR")
            self.assertIn("mp boom", by["3"]["error"])
            self.assertEqual((by["2"]["status"], by["2"]["correct"]), ("OK", "PASS"))
            self.assertEqual(mp.active_children(), [])                   # the failed configuration's Pool was closed

    def test_failed_sequential_baseline_skips_dependent_configurations_only(self):
        def broken(graph):
            raise RuntimeError("baseline boom")

        with tempfile.TemporaryDirectory() as tmp, fake_dask(FakeInfra()) as infra, \
                mock.patch("graph_analytics.degree_centrality.degree_centrality_sequential", broken):
            rc, text = _run_main(COMMON + ["--modes", "dask", "--workers", "2", "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            by = {(r["algorithm"], r["mode"]): r for r in _rows(_only_run_dir(Path(tmp)))}
            self.assertEqual(by[("degree", "sequential")]["status"], "ERROR")
            self.assertEqual(by[("degree", "dask")]["status"], "SKIPPED")
            self.assertIn("no Sequential reference", by[("degree", "dask")]["error"])
            self.assertEqual(by[("pagerank", "dask")]["status"], "OK")               # the other algorithm is unaffected
            self.assertEqual(infra.created, 2)                                        # pagerank only: 1 cold + 1 warm
            self.assertEqual(infra.open, 0)

    def test_graph_generation_failure_only_skips_that_size(self):
        real = sb.generate_synthetic_graph

        def flaky(n, **kw):
            if n == 300:
                raise MemoryError("cannot build")
            return real(n, **kw)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sb, "generate_synthetic_graph", flaky):
            rc, text = _run_main(["--sizes", "300", "400", "--repeats", "1", "--allow-saturation", "--modes",
                                  "multiprocessing", "--workers", "2", "--algorithms", "degree", "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            run = _only_run_dir(Path(tmp))
            rows = _rows(run)
            self.assertEqual([(r["nodes"], r["status"]) for r in rows if r["status"] != "OK"], [("300", "ERROR")])
            self.assertEqual(sum(r["nodes"] == "400" and r["correct"] == "PASS" for r in rows), 2)
            self.assertTrue((run / sb.SUMMARY_NAME).is_file())

    def test_reports_cope_with_rows_that_have_no_measurement(self):
        only_problems = [{"algorithm": "degree", "mode": "dask", "nodes": 300, "workers": 2, "chunk_size": "",
                          "status": "ERROR", "correct": "ERROR", "error": "boom"}]
        self.assertIn("boom", build_comparison_md(only_problems))
        self.assertIn("boom", build_summary_md(only_problems))


# --------------------------------------------------------------------------- #
# Fix 5: memory pre-flight
# --------------------------------------------------------------------------- #

class MemoryPreflight(unittest.TestCase):
    def test_plan_says_estimates_not_guarantees(self):
        rc, text = _run_main(["--dry-run", "--sizes", "300", "--workers", "2", "--allow-saturation"])
        self.assertEqual(rc, 0)
        self.assertIn("ESTIMATES", text)
        self.assertIn("not guarantees", text)
        self.assertIn("one pool/cluster is alive at a time", text)
        self.assertIn("ESTIMATE, never a guarantee", sb.__doc__)

    def test_config_estimate_excludes_the_resident_graph_and_grows_with_workers(self):
        peak = sb.estimate_peak_gb(1_000_000, 10, 4)
        cfg = sb.estimate_config_gb(1_000_000, 10, 4)
        self.assertGreater(cfg, 0)
        self.assertLess(cfg, peak)
        self.assertAlmostEqual(peak - cfg, sb._graph_gb(1_000_000, 10), places=6)
        self.assertGreater(sb.estimate_config_gb(1_000_000, 10, 6), sb.estimate_config_gb(1_000_000, 10, 2))

    def test_per_configuration_check_uses_the_ram_free_right_now(self):
        with mock.patch.object(sb, "_available_gb", return_value=64.0):
            self.assertTrue(sb.config_memory_check(100_000, 10, 4, force=False)[0])
        with mock.patch.object(sb, "_available_gb", return_value=0.05):
            ok, est, avail = sb.config_memory_check(100_000, 10, 4, force=False)
            self.assertFalse(ok)
            self.assertGreater(est, 0.85 * avail)
            self.assertTrue(sb.config_memory_check(100_000, 10, 4, force=True)[0])          # --force overrides
        with mock.patch.object(sb, "_available_gb", return_value=None):                     # no psutil: cannot check
            self.assertTrue(sb.config_memory_check(100_000, 10, 4, force=False)[0])

    def test_low_memory_skips_the_configuration_before_any_resource_is_created(self):
        with tempfile.TemporaryDirectory() as tmp, fake_dask(FakeInfra()) as infra, \
                mock.patch.object(sb, "config_memory_check", return_value=(False, 9.9, 0.5)):
            rc, text = _run_main(COMMON + ["--modes", "dask", "--workers", "2", "--algorithms", "degree",
                                           "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            by = {r["mode"]: r for r in _rows(_only_run_dir(Path(tmp)))}
            self.assertEqual(by["sequential"]["status"], "OK")                      # the baseline still runs
            self.assertEqual(by["dask"]["status"], "SKIPPED")
            self.assertIn("estimate", by["dask"]["error"])
            self.assertIn("--force", by["dask"]["error"])
            self.assertEqual(infra.created, 0)                                      # no cluster was started

    def test_csv_records_the_free_ram_next_to_every_measurement(self):
        self.assertIn("ram_available_gb", sb.COLUMNS)
        self.assertIn("parent_rss_mb", sb.COLUMNS)


# --------------------------------------------------------------------------- #
# Fix 6: consistency with timed_runs.py
# --------------------------------------------------------------------------- #

class TimingConsistency(unittest.TestCase):
    def test_sequential_and_multiprocessing_are_measured_by_timed_runs(self):
        calls = {"cold": [], "warm": []}
        real_cold, real_warm = sb.run_cold, sb.run_warm

        def spy_cold(algorithm, mode, graph, workers=2, **kw):
            calls["cold"].append((algorithm, mode, workers))
            return real_cold(algorithm, mode, graph, workers, **kw)

        def spy_warm(algorithm, mode, graph, workers=2, **kw):
            calls["warm"].append((algorithm, mode, workers, kw.get("pool") is not None))
            return real_warm(algorithm, mode, graph, workers, **kw)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sb, "run_cold", spy_cold), \
                mock.patch.object(sb, "run_warm", spy_warm):
            rc, text = _run_main(COMMON + ["--modes", "multiprocessing", "--workers", "2", "--algorithms", "degree",
                                           "--output-dir", tmp])
            self.assertEqual(rc, 0, text)
            by = {r["mode"]: r for r in _rows(_only_run_dir(Path(tmp)))}
        self.assertEqual(calls["cold"], [("degree", "sequential", 1), ("degree", "multiprocessing", 2)])
        self.assertEqual(calls["warm"], [("degree", "multiprocessing", 2, True)])   # warm run reuses a caller-owned pool
        mpr, seq = by["multiprocessing"], by["sequential"]
        self.assertEqual((mpr["correct"], seq["correct"]), ("PASS", "PASS"))
        self.assertGreater(float(mpr["cold_startup_s"]), 0)                         # Pool create + readiness probe
        self.assertGreater(float(mpr["cold_shutdown_s"]), 0)                        # Pool close + join
        self.assertGreaterEqual(float(mpr["cold_total_s"]),
                                float(mpr["cold_startup_s"]) + float(mpr["cold_exec_s"]) + float(mpr["cold_shutdown_s"]) - 1e-3)
        self.assertEqual((seq["cold_startup_s"], seq["cold_shutdown_s"]), ("", ""))   # n/a, never a made-up 0
        self.assertEqual(float(seq["speedup_warm"]), 1.0)
        self.assertEqual(float(seq["speedup_cold"]), 1.0)

    def test_speedup_and_efficiency_arithmetic(self):
        def timing(kind, startup, ex, shutdown, total):
            return RunTiming(run_kind=kind, algorithm="degree", mode="multiprocessing", workers=4,
                             execution_seconds=ex, startup_seconds=startup, shutdown_seconds=shutdown,
                             total_seconds=total, resources_created_here=kind == "cold")

        cold = [timing("cold", 1.0, 2.0, 0.5, 3.5), timing("cold", 1.0, 2.2, 0.5, 3.7), timing("cold", 9.0, 2.1, 0.5, 11.6)]
        warm = [timing("warm", None, 1.0, None, 1.1), timing("warm", None, 1.2, None, 1.3), timing("warm", None, 1.1, None, 1.2)]
        row = {"workers": 4}
        sb._fill_timing(row, cold, warm, base=(4.4, 7.4))      # sequential: warm exec 4.4 s, cold total 7.4 s
        self.assertAlmostEqual(row["cold_total_s"], 3.7)       # medians, not means
        self.assertAlmostEqual(row["cold_startup_s"], 1.0)
        self.assertAlmostEqual(row["warm_exec_median_s"], 1.1)
        self.assertEqual((row["warm_exec_min_s"], row["warm_exec_max_s"]), (1.0, 1.2))
        self.assertAlmostEqual(row["speedup_warm"], 4.4 / 1.1)
        self.assertAlmostEqual(row["speedup_cold"], 7.4 / 3.7)
        self.assertAlmostEqual(row["efficiency_warm"], 4.4 / 1.1 / 4)
        self.assertAlmostEqual(row["efficiency_cold"], 7.4 / 3.7 / 4)

    def test_differences_from_timed_runs_are_documented(self):
        doc = sb.__doc__
        for phrase in ("timed_runs.run_cold", "--dask-memory-limit", "ONE set of repeats", "FRESH Pool",
                       "Exactly ONE Pool / Dask cluster", "Not isolated"):
            self.assertIn(phrase, doc)
        md = build_comparison_md([{"algorithm": "degree", "mode": "sequential", "nodes": 10, "workers": 1,
                                   "chunk_size": "", "cold_startup_s": None, "cold_exec_s": 1.0,
                                   "cold_shutdown_s": None, "cold_total_s": 1.0, "warm_exec_median_s": 1.0,
                                   "warm_total_s": 1.0, "speedup_warm": 1.0, "speedup_cold": 1.0,
                                   "max_abs_diff": 0.0, "correct": "PASS", "status": "OK"}])
        self.assertIn("timed_runs.py", md)
        self.assertIn("--dask-memory-limit", md)


if __name__ == "__main__":
    unittest.main()
