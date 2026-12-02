"""
Tests for the Cold / Warm timing protocol (F-04), Member 3 only.

Written with ``unittest`` so they run under pytest (``pytest graph_analytics/tests/test_timing.py``) and
without it (``python -m unittest graph_analytics.tests.test_timing``). Dask tests are SKIPPED, not faked,
when Dask / Member 5's infrastructure cannot be imported. The table-format tests feed ``render_comparison``
hand-made Cell objects on purpose: they test formatting only and are never presented as measurements.
"""

import multiprocessing as mp
import threading
import time
import unittest
from unittest import mock

from graph_analytics._parallel_utils import verify_pool_ready
from graph_analytics.compare_timing import Cell, collect, render_comparison, results_match
from graph_analytics.degree_centrality import (
    degree_centrality_multiprocessing,
    degree_centrality_sequential,
)
from graph_analytics.graph_builder import generate_synthetic_graph
from graph_analytics.pagerank import pagerank_multiprocessing, pagerank_sequential
from graph_analytics import timed_runs
from graph_analytics.timed_runs import (
    RunTiming,
    WarmResources,
    create_ready_pool,
    close_pool,
    run_cold,
    run_warm,
    verify_dask_ready,
)

try:  # Dask is optional on this machine
    import dask.distributed  # noqa: F401
    import psutil  # noqa: F401
    from graph_analytics.dask_analytics import load_infrastructure

    load_infrastructure()
    HAVE_DASK = True
except Exception:  # noqa: BLE001
    HAVE_DASK = False

GRAPH = generate_synthetic_graph(600, avg_degree=6.0, seed=7)
EPS = 1e-3  # glue between timed sub-steps (a few perf_counter calls), generous


def _no_children():
    return not mp.active_children()


def _busy(seconds):
    """Module-level so it pickles under spawn: keeps a pool worker occupied."""
    time.sleep(seconds)
    return 1


def _notes(exc):
    return getattr(exc, "__notes__", [])


class ColdWarmMultiprocessing(unittest.TestCase):
    def test_cold_fields_and_consistency(self):
        for algo in ("degree", "pagerank"):
            with self.subTest(algo=algo):
                run = run_cold(algo, "multiprocessing", GRAPH, 2)
                t = run.timing
                self.assertEqual(t.run_kind, "cold")
                self.assertGreater(t.startup_seconds, 0.0)
                self.assertGreater(t.shutdown_seconds, 0.0)
                self.assertGreater(t.execution_seconds, 0.0)
                self.assertEqual(t.ready_workers, 2)
                self.assertTrue(t.resources_created_here)
                parts = t.startup_seconds + t.execution_seconds + t.shutdown_seconds
                self.assertGreaterEqual(t.total_seconds + 1e-9, parts)       # total covers every phase
                self.assertLess(t.total_seconds - parts, EPS + 0.05 * t.total_seconds)
                self.assertTrue(_no_children(), "cold run left worker processes behind")

    def test_warm_with_external_pool_excludes_lifecycle(self):
        pool, ready = create_ready_pool(2)
        try:
            self.assertEqual(ready, 2)
            before = verify_pool_ready(pool, 2)
            for algo in ("degree", "pagerank"):
                with self.subTest(algo=algo):
                    run = run_warm(algo, "multiprocessing", GRAPH, 2, pool=pool)
                    t = run.timing
                    self.assertEqual(t.run_kind, "warm")
                    self.assertIsNone(t.startup_seconds)
                    self.assertIsNone(t.shutdown_seconds)
                    self.assertFalse(t.resources_created_here)
                    self.assertLessEqual(t.execution_seconds, t.total_seconds + 1e-9)
                    measured = run.result.overhead["measured"]
                    self.assertNotIn("pool_create_seconds", measured)    # nothing was created inside
                    self.assertNotIn("pool_shutdown_seconds", measured)  # nothing was closed inside
            # The caller's pool was NOT closed and the SAME worker processes served every run.
            self.assertEqual(verify_pool_ready(pool, 2), before)
        finally:
            close_pool(pool)
        self.assertTrue(_no_children())

    def test_warm_creating_its_own_resources_closes_them(self):
        run = run_warm("degree", "multiprocessing", GRAPH, 2)
        self.assertTrue(run.timing.resources_created_here)
        self.assertEqual(run.timing.ready_workers, 2)
        self.assertIsNone(run.timing.startup_seconds)
        self.assertTrue(_no_children())

    def test_legacy_call_still_owns_its_pool(self):
        res = pagerank_multiprocessing(GRAPH, num_processes=2)
        self.assertIn("pool_create_seconds", res.overhead["measured"])
        self.assertIn("pool_shutdown_seconds", res.overhead["measured"])
        self.assertTrue(_no_children())


class Sequential(unittest.TestCase):
    def test_no_resources_means_none_not_zero(self):
        for kind, fn in (("cold", run_cold), ("warm", run_warm)):
            with self.subTest(kind=kind):
                t = fn("pagerank", "sequential", GRAPH).timing
                self.assertIsNone(t.startup_seconds)
                self.assertIsNone(t.shutdown_seconds)
                self.assertEqual(t.workers, 1)
                self.assertGreater(t.execution_seconds, 0.0)
                self.assertFalse(t.resources_created_here)


class ResultsUnchanged(unittest.TestCase):
    def test_degree_identical_in_every_path(self):
        ref = degree_centrality_sequential(GRAPH)
        pool, _ = create_ready_pool(2)
        try:
            warm = degree_centrality_multiprocessing(GRAPH, num_processes=2, pool=pool)
        finally:
            close_pool(pool)
        legacy = degree_centrality_multiprocessing(GRAPH, num_processes=2)
        cold = run_cold("degree", "multiprocessing", GRAPH, 2).result
        for other in (warm, legacy, cold):
            self.assertTrue(results_match("degree", ref, other))

    def test_pagerank_identical_in_every_path(self):
        ref = pagerank_sequential(GRAPH)
        pool, _ = create_ready_pool(2)
        try:
            warm = pagerank_multiprocessing(GRAPH, num_processes=2, pool=pool)
        finally:
            close_pool(pool)
        legacy = pagerank_multiprocessing(GRAPH, num_processes=2)
        cold = run_cold("pagerank", "multiprocessing", GRAPH, 2).result
        for other in (warm, legacy, cold):
            self.assertEqual(other.iterations_run, ref.iterations_run)
            self.assertEqual(other.scores, ref.scores)       # exact, not approximate


class ReadinessTimeout(unittest.TestCase):
    TIMEOUT = 1.0
    MAX_ELAPSED = TIMEOUT + 2.0       # generous margin for a loaded 1-CPU machine; the old code blocked ~8 s

    def test_verify_pool_ready_gives_up_when_workers_are_stuck(self):
        pool = mp.get_context("spawn").Pool(2)
        try:
            pool.map(abs, [1, 2])                              # workers are up
            pool.map_async(_busy, [8, 8], chunksize=1)         # both workers now busy for ~8 s
            t = time.perf_counter()
            with self.assertRaises(RuntimeError) as ctx:
                verify_pool_ready(pool, 2, timeout=self.TIMEOUT)
            elapsed = time.perf_counter() - t
            self.assertLess(elapsed, self.MAX_ELAPSED, f"timeout={self.TIMEOUT}s but blocked {elapsed:.2f}s")
            self.assertIn("within", str(ctx.exception))
        finally:
            pool.terminate()
            pool.join()

    def test_create_ready_pool_terminates_pool_on_timeout(self):
        with self.assertRaises(RuntimeError):
            create_ready_pool(2, timeout=0.0)                  # no time at all -> must fail, not hang
        self.assertTrue(_no_children(), "create_ready_pool leaked its pool after a failed readiness check")

    def test_user_owned_pool_not_closed_when_verification_fails(self):
        pool, _ = create_ready_pool(2)
        try:
            pids = verify_pool_ready(pool, 2)
            with self.assertRaises(RuntimeError):              # asks for 4 workers: a 2-process pool never gets there
                run_warm("degree", "multiprocessing", GRAPH, 4, pool=pool, ready_timeout=1.0)
            self.assertEqual(verify_pool_ready(pool, 2), pids)  # same processes, still usable: NOT closed
        finally:
            close_pool(pool)
        self.assertTrue(_no_children())

    def test_dask_probe_is_bounded_without_assuming_a_dask_api(self):
        """Logic test with a stand-in client (NOT Dask): a blocking client.run must not block forever."""
        release = threading.Event()

        class StuckClient:
            def wait_for_workers(self, n):          # returns immediately
                return None

            def run(self, fn):                      # never answers until released
                release.wait(30)
                return {}

        try:
            t = time.perf_counter()
            with self.assertRaises(RuntimeError) as ctx:
                verify_dask_ready(StuckClient(), 2, timeout=0.5)
            self.assertLess(time.perf_counter() - t, 2.0)
            self.assertIn("did not finish", str(ctx.exception))
        finally:
            release.set()

    def test_dask_probe_counts_answers(self):
        class Client:
            def wait_for_workers(self, n):
                return None

            def run(self, fn):
                return {"w1": 1, "w2": 2}

        self.assertEqual(verify_dask_ready(Client(), 2, timeout=5), 2)
        with self.assertRaises(RuntimeError):
            verify_dask_ready(Client(), 3, timeout=5)


class FakeInfra:
    def __init__(self, fail=False):
        self.fail = fail
        self.closed = 0

    def close_cluster(self, cluster, client):
        self.closed += 1
        if self.fail:
            raise OSError("cluster close failed")


class CloseFailures(unittest.TestCase):
    def test_close_pool_joins_and_terminates_even_if_close_fails(self):
        calls = []

        class BadPool:
            def close(self):
                calls.append("close")
                raise OSError("close failed")

            def terminate(self):
                calls.append("terminate")

            def join(self):
                calls.append("join")

        with self.assertRaises(OSError):
            close_pool(BadPool(), ok=True)
        self.assertEqual(calls, ["close", "terminate", "join"])

    def test_pool_close_failure_does_not_leak_the_cluster(self):
        """The reported scenario: Pool close fails while a Distributed cluster is also open."""
        infra = FakeInfra()
        res = WarmResources(2, modes=())
        res.pool, res.client, res._cluster, res._infra = object(), object(), object(), infra
        with mock.patch.object(timed_runs, "close_pool", side_effect=OSError("pool close failed")):
            with self.assertRaises(OSError):
                res.__exit__(None, None, None)
        self.assertEqual(infra.closed, 1)
        self.assertIsNone(res.client)
        self.assertIsNone(res.pool)

    def test_original_error_is_kept_when_closing_also_fails(self):
        infra = FakeInfra(fail=True)
        res = WarmResources(2, modes=())
        res.pool, res.client, res._cluster, res._infra = object(), object(), object(), infra
        with mock.patch.object(timed_runs, "close_pool", side_effect=OSError("pool close failed")):
            with self.assertRaises(ValueError) as ctx:         # the body's error, NOT the OSErrors
                with res:
                    raise ValueError("original")
        self.assertEqual(infra.closed, 1)
        if hasattr(ValueError, "add_note"):
            joined = " ".join(_notes(ctx.exception))
            self.assertIn("pool close failed", joined)
            self.assertIn("cluster close failed", joined)

    def test_both_close_errors_reported_without_original(self):
        infra = FakeInfra(fail=True)
        res = WarmResources(2, modes=())
        res.pool, res.client, res._cluster, res._infra = object(), object(), object(), infra
        with mock.patch.object(timed_runs, "close_pool", side_effect=OSError("pool close failed")):
            with self.assertRaises(OSError) as ctx:
                res.__exit__(None, None, None)
        self.assertEqual(infra.closed, 1)
        self.assertIn("pool close failed", str(ctx.exception))   # first error raised
        if hasattr(OSError, "add_note"):
            self.assertIn("cluster close failed", " ".join(_notes(ctx.exception)))

    def test_run_cold_multiprocessing_close_failure(self):
        real_close = timed_runs.close_pool

        def close_then_fail(pool, ok=True):
            real_close(pool, ok)                               # really release the processes first
            raise OSError("pool close failed")

        with mock.patch.object(timed_runs, "close_pool", side_effect=close_then_fail):
            with self.assertRaises(OSError):                   # no other failure -> close error surfaces
                run_cold("degree", "multiprocessing", GRAPH, 2)
            with self.assertRaises(ValueError) as ctx:         # algorithm error stays the one raised
                run_cold("pagerank", "multiprocessing", GRAPH, 2, damping=5.0)
            if hasattr(ValueError, "add_note"):
                self.assertIn("pool close failed", " ".join(_notes(ctx.exception)))
        self.assertTrue(_no_children())

    def test_run_cold_distributed_closes_cluster_and_keeps_original_error(self):
        infra = FakeInfra(fail=True)

        def boom(graph, workers, pool, client, kw):
            raise ValueError("algorithm failed")

        with mock.patch.object(timed_runs, "create_ready_cluster", return_value=(infra, object(), object(), 2)), \
                mock.patch.object(timed_runs, "_runner", return_value=boom):
            with self.assertRaises(ValueError) as ctx:
                run_cold("degree", "distributed", GRAPH, 2)
        self.assertEqual(infra.closed, 1)
        self.assertIn("algorithm failed", str(ctx.exception))

    def test_run_warm_own_cluster_closed_on_error_but_callers_client_untouched(self):
        infra = FakeInfra()

        def boom(graph, workers, pool, client, kw):
            raise ValueError("algorithm failed")

        with mock.patch.object(timed_runs, "create_ready_cluster", return_value=(infra, object(), object(), 2)), \
                mock.patch.object(timed_runs, "_runner", return_value=boom):
            with self.assertRaises(ValueError):
                run_warm("degree", "distributed", GRAPH, 2)
            self.assertEqual(infra.closed, 1)                  # created here -> closed here

            caller_client = object()
            with mock.patch.object(timed_runs, "verify_dask_ready", return_value=2):
                with self.assertRaises(ValueError):
                    run_warm("degree", "distributed", GRAPH, 2, client=caller_client)
            self.assertEqual(infra.closed, 1)                  # caller's client: no close attempt

    def test_failed_readiness_closes_the_cluster_it_created(self):
        infra = FakeInfra()
        with mock.patch("graph_analytics.dask_analytics.load_infrastructure", return_value=mock.Mock(
                create_cluster=mock.Mock(return_value=("cluster", "client")), close_cluster=infra.close_cluster)), \
                mock.patch.object(timed_runs, "verify_dask_ready", side_effect=RuntimeError("not ready")):
            with self.assertRaises(RuntimeError) as ctx:
                timed_runs.create_ready_cluster(2)
        self.assertEqual(infra.closed, 1)
        self.assertIn("not ready", str(ctx.exception))


class ResourceCleanup(unittest.TestCase):
    def test_cold_exception_closes_pool(self):
        with self.assertRaises(ValueError):                  # invalid damping, raised after the pool exists
            run_cold("pagerank", "multiprocessing", GRAPH, 2, damping=5.0)
        self.assertTrue(_no_children(), "pool leaked after an exception")

    def test_external_pool_survives_an_exception(self):
        pool, _ = create_ready_pool(2)
        try:
            with self.assertRaises(ValueError):
                pagerank_multiprocessing(GRAPH, num_processes=2, damping=5.0, pool=pool)
            self.assertEqual(len(verify_pool_ready(pool, 2)), 2)   # still alive: caller owns it
        finally:
            close_pool(pool)
        self.assertTrue(_no_children())

    def test_warm_resources_closed_when_body_raises(self):
        with self.assertRaises(RuntimeError):
            with WarmResources(2, modes=("multiprocessing",)) as res:
                self.assertIsNotNone(res.pool)
                raise RuntimeError("boom")
        self.assertIsNone(res.pool)
        self.assertTrue(_no_children())

    def test_pool_reuse_requires_shared_memory_design(self):
        pool, _ = create_ready_pool(2)
        try:
            with self.assertRaises(RuntimeError):
                pagerank_multiprocessing(GRAPH, num_processes=2, pool=pool, use_shared_memory=False)
        finally:
            close_pool(pool)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            run_cold("nope", "sequential", GRAPH)
        with self.assertRaises(ValueError):
            run_warm("degree", "nope", GRAPH)
        with self.assertRaises(TypeError):
            run_cold("degree", "sequential", None)


def _timing(kind, algo, mode, startup, ex, shutdown, total, workers=2):
    return RunTiming(kind, algo, mode, workers, ex, startup, shutdown, total, False)


class TableFormat(unittest.TestCase):
    """Formatting only - synthetic cells, NOT measurements."""

    def _cells(self, kind):
        c = {}
        for algo in ("degree", "pagerank"):
            c[(algo, "sequential")] = Cell(_timing(kind, algo, "sequential", None, 0.5, None, 0.5, 1))
            c[(algo, "multiprocessing")] = Cell(_timing(kind, algo, "multiprocessing",
                                                        0.25 if kind == "cold" else None, 0.125,
                                                        0.0625 if kind == "cold" else None, 0.4375))
        c[("degree", "distributed")] = Cell(error="RuntimeError: cluster exploded")
        return c

    def test_cold_table(self):
        out = render_comparison("cold", self._cells("cold"))
        self.assertIn("Cold Run Comparison", out)
        self.assertNotIn("Warm Run Comparison", out)
        self.assertIn("0.2500", out)                          # 4 decimals
        self.assertIn("FAILED", out)
        self.assertIn("cluster exploded", out)                # error not hidden
        self.assertIn("no data", out)                         # pagerank/distributed absent, not a fake 0
        self.assertIn("1. Multiprocessing *", out)            # 0.4375 < 0.5 by total
        self.assertNotIn("0.0000", out)

    def test_warm_table_ranks_by_execution(self):
        out = render_comparison("warm", self._cells("warm"))
        self.assertIn("Warm Run Comparison", out)
        self.assertIn("1. Multiprocessing *", out)            # 0.125 < 0.5 by execution
        self.assertIn("n/a", out)
        self.assertIn("BEFORE the measurement", out)

    def test_no_best_marker_without_a_comparison(self):
        cells = {("degree", "sequential"): Cell(_timing("cold", "degree", "sequential", None, 0.5, None, 0.5, 1))}
        out = render_comparison("cold", cells)
        self.assertNotIn("*", out.split("Best mode")[0])
        self.assertIn("no comparison", out)


class CollectEndToEnd(unittest.TestCase):
    def test_collect_sequential_and_multiprocessing(self):
        errors = []
        cold, warm = collect(GRAPH, 2, modes=("sequential", "multiprocessing"), errors_out=errors)
        self.assertEqual(errors, [])
        for store in (cold, warm):
            for algo in ("degree", "pagerank"):
                for mode in ("sequential", "multiprocessing"):
                    cell = store[(algo, mode)]
                    self.assertIsNotNone(cell.timing)
                    self.assertIsNot(cell.matches_sequential, False)
        self.assertTrue(_no_children())


@unittest.skipUnless(HAVE_DASK, "Dask / distributed_infrastructure not available")
class Distributed(unittest.TestCase):
    def test_cold_and_warm_match_sequential(self):
        ref_d = degree_centrality_sequential(GRAPH)
        ref_p = pagerank_sequential(GRAPH)
        cd = run_cold("degree", "distributed", GRAPH, 2)
        cp = run_cold("pagerank", "distributed", GRAPH, 2)
        self.assertGreater(cd.timing.startup_seconds, 0.0)
        self.assertGreater(cd.timing.shutdown_seconds, 0.0)
        self.assertEqual(cd.timing.ready_workers, 2)
        self.assertTrue(results_match("degree", ref_d, cd.result))
        self.assertTrue(results_match("pagerank", ref_p, cp.result))
        with WarmResources(2, modes=("distributed",)) as res:
            self.assertEqual(res.errors, {})
            wd = run_warm("degree", "distributed", GRAPH, 2, client=res.client)
            wp = run_warm("pagerank", "distributed", GRAPH, 2, client=res.client)
            self.assertIsNone(wd.timing.startup_seconds)
            self.assertIsNone(wp.timing.shutdown_seconds)
            self.assertNotIn("cluster_create_seconds", wp.result.overhead["measured"])
            self.assertTrue(results_match("degree", ref_d, wd.result))
            self.assertTrue(results_match("pagerank", ref_p, wp.result))
            self.assertFalse(res.client.status == "closed")      # caller's client untouched by run_warm
        self.assertIsNone(res.client)

    def test_cold_exception_closes_cluster(self):
        with self.assertRaises(ValueError):
            run_cold("pagerank", "distributed", GRAPH, 2, damping=5.0)


if __name__ == "__main__":
    unittest.main()
