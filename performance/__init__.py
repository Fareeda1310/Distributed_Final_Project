"""
Performance and Optimization package (Member 6)
===============================================

Engine-independent tools to MEASURE, COMPARE and OPTIMIZE any engine of the
project (K-Means, graph, Monte Carlo ...) in its three execution modes.

    monitor      live CPU / RAM / workers / tasks monitor (for the GUI) + profile_call
    metrics      speedup, efficiency, overhead, load imbalance, utilization ...
    scheduling   static vs dynamic scheduling and load balancing (LPT)
    adapters     convert the result of an engine into one standard "run record"
    analysis     comparison table (speedup / efficiency / scalability) + CSV export
    charts       the 7 required charts (matplotlib)
    benchmark    ready-made experiments:  python -m performance.benchmark --help

This module imports nothing heavy (no numpy / pandas / matplotlib), so
``import performance`` is always safe. ``analysis`` and ``charts`` are imported
explicitly where needed.
"""

from .monitor import PerformanceMonitor, profile_call, memory_limit_from_client
from .metrics import (
    speedup, efficiency, karp_flatt, amdahl_max_speedup,
    load_imbalance, coefficient_of_variation, worker_utilization,
    communication_overhead, task_statistics, is_valid_time, safe_speedup, safe_efficiency,
)
from .scheduling import (
    run_static, run_dynamic, compare_scheduling, assign_tasks,
    estimated_makespan, skewed_costs, cpu_task,
)
from .adapters import (make_record, record_from_monte_carlo, record_from_graph_result,
                       record_from_kmeans)

__all__ = [
    "PerformanceMonitor", "profile_call", "memory_limit_from_client",
    "is_valid_time", "safe_speedup", "safe_efficiency", "record_from_kmeans",
    "speedup", "efficiency", "karp_flatt", "amdahl_max_speedup",
    "load_imbalance", "coefficient_of_variation", "worker_utilization",
    "communication_overhead", "task_statistics",
    "run_static", "run_dynamic", "compare_scheduling", "assign_tasks",
    "estimated_makespan", "skewed_costs", "cpu_task",
    "make_record", "record_from_monte_carlo", "record_from_graph_result",
]
