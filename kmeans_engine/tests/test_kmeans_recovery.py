"""Phase 3 / P3: the Dask K-Means survives the loss of a worker during the fit.

These tests start a real Dask cluster and kill a real worker process (SIGKILL; SIGTERM where SIGKILL does not
exist). They are slow on a single core, so the data is small and the fit is long only because ``tolerance=0``.
"""

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kmeans_engine import kmeans_core                                              # noqa: E402
from kmeans_engine.dask_engine import DaskClusterRegistry, run_dask_kmeans         # noqa: E402
from kmeans_engine.recovery import (ChunkRecovery, FaultTracker, KMeansRecoveryError,  # noqa: E402
                                    RetryPolicy)

N_WORKERS = 2


def make_problem(rows=60000, features=6, k=4, seed=0):
    data = np.random.default_rng(seed).normal(size=(rows, features))
    return data, kmeans_core.initialize_centroids(data, k, seed + 1)


def categories(run):
    return {e["category"] for e in run.fault_events}


def names(run):
    return [e["event"] for e in run.fault_events]


class KMeansWorkerRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = DaskClusterRegistry()
        cls.data, cls.init = make_problem()

    @classmethod
    def tearDownClass(cls):
        cls.registry.close_all()

    def fit(self, **kwargs):
        # tolerance=0 and many iterations: the fit lasts long enough for the kill to land inside it
        return run_dask_kmeans(self.data, self.init, N_WORKERS, 10000, 250, 0.0, registry=self.registry, **kwargs)

    def fit_with_kill(self, attempts=3, **kwargs):
        """A run in which the killed worker really cost data (``recovered``).

        Dask may keep a REPLICA of a chunk on the other worker (work stealing copies dependencies), and then
        killing the first worker loses nothing and needs no recovery. That is Dask helping, not a defect, but it
        makes one single attempt non-deterministic, so up to ``attempts`` runs are tried. EVERY run must still give
        the exact clean result.
        """
        run = None
        for _ in range(attempts):
            run = self.fit(kill_worker_after=1.0, **kwargs)
            self.assertIn("worker_killed", names(run), "the kill did not land during the fit (machine too fast?)")
            self.assertEqual(run.inertia, self.clean_run().inertia)
            if run.recovered:
                return run
        self.fail(f"no recovery in {attempts} attempts; last events: {names(run)}")

    _clean = None

    def clean_run(self):
        if KMeansWorkerRecoveryTests._clean is None:
            KMeansWorkerRecoveryTests._clean = self.fit()
        return KMeansWorkerRecoveryTests._clean

    # ------------------------------------------------------------ the main acceptance test
    def test_kill_during_fit_gives_the_same_result_as_a_clean_run(self):
        clean = self.fit()
        self.assertFalse(clean.recovered)
        self.assertFalse(clean.fault_injected)
        self.assertEqual(clean.fault_events, [])
        self.assertEqual(clean.recovery_time, 0.0)

        hurt = self.fit_with_kill()

        # the kill really landed inside the fit and was recovered
        self.assertIn("worker_killed", names(hurt))
        self.assertTrue(hurt.fault_injected)
        self.assertTrue(hurt.recovered)
        self.assertGreater(hurt.recovery_time, 0.0)
        self.assertGreaterEqual(hurt.recovery_rounds, 1)
        self.assertLess(hurt.recovery_time, hurt.execution_time)

        # identical result (deterministic chunk statistics, aggregated in chunk order)
        self.assertEqual(hurt.iterations, clean.iterations)
        self.assertEqual(hurt.converged, clean.converged)
        self.assertEqual(hurt.inertia, clean.inertia)
        self.assertEqual(hurt.inertia_history, clean.inertia_history)
        np.testing.assert_array_equal(hurt.centroids, clean.centroids)
        np.testing.assert_array_equal(hurt.labels, clean.labels)
        self.assertEqual(hurt.dataset_checksum, clean.dataset_checksum)
        self.assertEqual(hurt.initialization_checksum, clean.initialization_checksum)

    def test_events_use_the_p1_schema(self):
        run = self.fit_with_kill()
        for e in run.fault_events:
            self.assertIn("category", e)
            self.assertEqual(e["schema"], 1)
        self.assertTrue({"injection", "failure", "retry", "recovery"} <= categories(run))
        self.assertEqual(run.fault_counts["injection"], 1)
        self.assertGreaterEqual(run.fault_counts["failure"], 1)
        self.assertGreaterEqual(run.fault_counts["retry"], 1)
        summary = next(e for e in run.fault_events if e["event"] == "recovery_summary")
        self.assertGreater(summary["recovery_time"], 0)
        self.assertEqual(summary["not_recovered"], 0)

    def test_recovery_time_is_not_hidden_in_the_task_measurements(self):
        run = self.fit_with_kill()
        # the transfer time is only the first scatter; re-scattering is recorded inside recovery
        rescheduled = [e for e in run.fault_events if e["event"] == "task_rescheduled"]
        self.assertTrue(rescheduled and all(e["rescattered_chunks"] for e in rescheduled))
        summary = next(e for e in run.fault_events if e["event"] == "recovery_summary")
        self.assertGreater(summary["rescatter_time"], 0)
        # the dispatch window excludes the recovery, so overhead cannot absorb it
        self.assertLessEqual(run.dispatch_wall_seconds + run.recovery_time, run.execution_time + 1e-6)
        self.assertLessEqual(run.non_compute_seconds, run.dispatch_wall_seconds + 1e-9)

    def test_cluster_stays_usable_after_a_kill(self):
        self.fit(kill_worker_after=1.0)
        again = self.fit()                      # same registry: must be healthy (2 workers) and give a clean run
        self.assertFalse(again.recovered)
        self.assertEqual(again.fault_events, [])
        client, _ = self.registry.acquire(N_WORKERS)
        self.assertGreaterEqual(len(client.scheduler_info()["workers"]), N_WORKERS)

    def test_kill_after_the_fit_is_reported_as_skipped(self):
        run = self.fit(kill_worker_after=10_000)
        self.assertEqual(names(run), ["kill_skipped"])
        self.assertFalse(run.recovered)
        self.assertFalse(run.fault_injected)

    def test_recover_false_keeps_the_old_failure(self):
        with self.assertRaises(Exception):
            self.fit(kill_worker_after=1.0, recover=False)

    def test_backoff_delay_is_recorded(self):
        run = self.fit_with_kill(retry_policy=RetryPolicy(max_retries=3, base_delay=0.2))
        delays = [e["delay"] for e in run.fault_events if e["event"] == "task_rescheduled"]
        self.assertTrue(delays)
        self.assertEqual(delays[0], 0.2)
        self.assertGreaterEqual(run.recovery_time, 0.2)


class RecoveryPolicyTests(unittest.TestCase):
    """Permanent / transient classification on a real cluster, with task functions that fail on purpose."""

    @classmethod
    def setUpClass(cls):
        cls.registry = DaskClusterRegistry()
        cls.data, cls.init = make_problem(rows=2000, seed=3)
        cls.client, _ = cls.registry.acquire(N_WORKERS)
        from kmeans_engine.dask_engine import load_infrastructure
        cls.infra = load_infrastructure()
        cls.bounds = cls.infra.chunk_ranges(len(cls.data), 1000)

    @classmethod
    def tearDownClass(cls):
        cls.registry.close_all()

    def recovery(self, task_fn, policy):
        futures = self.client.scatter([np.ascontiguousarray(self.data[s:e]) for s, e in self.bounds], hash=False)
        tracker = FaultTracker()
        rec = ChunkRecovery(self.client, self.infra, self.data, self.bounds, futures, N_WORKERS, policy, tracker,
                            task_fn=task_fn)
        return rec, tracker

    def test_permanent_error_is_not_retried(self):
        def bad(points, centroids, return_labels=False):
            raise ValueError("bug in the task")

        rec, tracker = self.recovery(bad, RetryPolicy(max_retries=3))
        with self.assertRaises(ValueError):
            rec.collect(self.init, False)
        gave_up = [e for e in tracker.events if e["event"] == "task_gave_up"]
        self.assertTrue(gave_up)
        self.assertTrue(all(e["reason"] == "permanent_error" for e in gave_up))
        self.assertEqual(tracker.retries, 0)

    def test_transient_error_is_retried_then_given_up(self):
        def flaky(points, centroids, return_labels=False):
            raise OSError("network down")

        rec, tracker = self.recovery(flaky, RetryPolicy(max_retries=2))
        with self.assertRaises(KMeansRecoveryError):
            rec.collect(self.init, False)
        attempts = {e["attempt"] for e in tracker.events if e["event"] == "task_failed"}
        self.assertEqual(attempts, {1, 2, 3})                 # first try + 2 retries
        self.assertEqual({e["reason"] for e in tracker.events if e["event"] == "task_gave_up"}, {"max_retries"})
        self.assertTrue(all(e["error_class"] == "transient" for e in tracker.events if e["event"] == "task_failed"))


if __name__ == "__main__":
    unittest.main()
