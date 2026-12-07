"""Why does a "sequential" K-Means run report more than one core?  (run on the machine that produced the number)

    python -m performance.diagnose_sequential_cores [--size 100000] [--chunk-size 20000] [--warm-dask 3]

Prints (1) the BLAS / OpenMP thread pools threadpoolctl finds, (2) cores_used of the sequential run with the thread
limit OFF and ON (the fit is identical, only the limit differs), (3) the CPU time of every thread of this process
during the run, so the extra core can be attributed: a BLAS / OpenMP worker thread, the resource-monitor thread, a
Dask thread, or nothing at all (then the number is a measurement artefact). ``--warm-dask N`` first starts an
N-worker Dask cluster and keeps it alive, as the GUI does between experiments: its idle processes are children of
the driver and the monitor counts their CPU too.
"""
import argparse
import threading
import time

import psutil

from kmeans_engine import kmeans_core, threads
from kmeans_engine.preprocessing import prepare_dataset
from kmeans_engine.sequential import run_sequential_kmeans
from kmeans_engine.synthetic_data import generate_synthetic_investors
from performance import profile_call


def _thread_cpu():
    return {t.id: (t.user_time + t.system_time) for t in psutil.Process().threads()}


def _names():
    return {t.native_id: t.name for t in threading.enumerate() if t.native_id}


def _measure(data, centroids, chunk, limited):
    """cores_used of one sequential run (timed phase) and the CPU seconds per thread."""
    before = _thread_cpu()

    def call(**hooks):
        if limited:
            return run_sequential_kmeans(data, centroids, 100, 1e-4, chunk_size=chunk, **hooks)
        # same fit WITHOUT the engine's thread limit: temporarily neutralise it
        original = threads.single_thread
        from contextlib import nullcontext
        import kmeans_engine.sequential as seq
        seq.single_thread = lambda: nullcontext()
        try:
            return run_sequential_kmeans(data, centroids, 100, 1e-4, chunk_size=chunk, **hooks)
        finally:
            seq.single_thread = original

    run, perf = profile_call(call, timed_phase=True)
    after = _thread_cpu()
    per_thread = {tid: after[tid] - before.get(tid, 0.0) for tid in after}
    return run, perf, per_thread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=100_000)
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--warm-dask", type=int, default=0, metavar="N_WORKERS")
    a = ap.parse_args()

    print(f"cpu count (logical): {psutil.cpu_count()}   threadpoolctl available: {threads.single_thread_applied()}")
    for p in threads.pool_info():
        print(f"  pool: {p.get('internal_api')}/{p.get('user_api')}  threads={p.get('num_threads')}  "
              f"lib={p.get('filepath', '')[-40:]}")
    if not threads.pool_info():
        print("  no BLAS / OpenMP pool loaded")

    if a.warm_dask:
        from kmeans_engine.dask_engine import DASK_REGISTRY
        DASK_REGISTRY.acquire(a.warm_dask)
        time.sleep(1.0)
        print(f"warm Dask cluster with {a.warm_dask} workers is running (children of this process)")

    data = prepare_dataset(generate_synthetic_investors(a.size, seed=42)).features
    centroids = kmeans_core.initialize_centroids(data, 5, 42)
    for limited in (False, True):
        run, perf, per_thread = _measure(data, centroids, a.chunk_size, limited)
        print(f"\nthread limit {'ON ' if limited else 'OFF'}: execution {run.execution_time:.3f} s, "
              f"window {perf['elapsed']:.3f} s ({perf['monitor_scope']}), cpu {perf['cpu_seconds']:.3f} s, "
              f"cores_used {perf['cores_used']:.2f}")
        names = _names()
        for tid, secs in sorted(per_thread.items(), key=lambda kv: -kv[1]):
            if secs > 0.005:
                print(f"    thread {tid} ({names.get(tid, 'native / library thread')}): {secs:.3f} s CPU")
    print("\nReading it: cores_used close to 1.0 with the limit ON means the baseline is single-core. If it is still "
          "above 1.0, the thread list shows who used the extra CPU (a 'native / library thread' = BLAS / OpenMP; "
          "a named Python thread = the monitor or Dask; extra child processes = a warm Dask cluster).")


if __name__ == "__main__":
    main()
