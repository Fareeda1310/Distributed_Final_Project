"""
Live demo of the fault-tolerance scenario (for the presentation):

    python -m fault_tolerance.demo              # dynamic scheduling: recovers
    python -m fault_tolerance.demo --static     # static scheduling: tasks are lost
"""

import argparse

from distributed_infrastructure import close_cluster, create_cluster

from .engine import FaultTolerantRunner
from .sample_tasks import slow_square


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--kill-after", type=float, default=1.0)
    p.add_argument("--static", action="store_true")
    a = p.parse_args()

    cluster, client = create_cluster(n_workers=a.workers)
    try:
        print(f"1. Start: {a.tasks} tasks on {a.workers} workers "
              f"({'static' if a.static else 'dynamic'} scheduling)")
        report = FaultTolerantRunner(client, timeout=10).run(
            slow_square, list(range(a.tasks)),
            scheduling="static" if a.static else "dynamic",
            kill_worker_after=a.kill_after,
            progress_cb=lambda s: print(f"   progress {100 * s['progress']:5.1f}%  "
                                        f"workers={s['active_workers']}", end="\r"))
        print()
        for e in report["events"]:
            info = {k: v for k, v in e.items() if k not in ("event", "time")}
            print(f"   t={e['time']:5.2f}s  {e['event']:<18} {info}")
        print(f"\nstatus={report['status']}  completed={report['completed_tasks']}/{report['n_tasks']}  "
              f"lost={report['lost_tasks']}  worker_failures={report['worker_failures']}")
    finally:
        close_cluster(cluster, client)


if __name__ == "__main__":
    main()
