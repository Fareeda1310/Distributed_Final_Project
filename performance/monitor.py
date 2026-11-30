"""
Live performance monitor (psutil).

Collects, while an experiment runs: elapsed time, system CPU %, RAM of the
experiment (driver + all child processes), system RAM %, active workers,
completed / failed / total tasks and progress %. The GUI can poll
``snapshot()`` every few hundred ms; ``summary()`` gives the final numbers.

    monitor = PerformanceMonitor(total_tasks=100)
    with monitor:
        for ...:
            monitor.task_done()                 # or task_done(failed=True)
            gui.update(monitor.snapshot())
    print(monitor.summary())
"""

import threading
import time

import psutil


class PerformanceMonitor:
    def __init__(self, interval=0.2, total_tasks=0, workers_fn=None):
        """
        interval     seconds between samples
        total_tasks  total number of tasks (for the progress %)
        workers_fn   optional callable returning the number of active workers,
                     e.g. ``lambda: len(client.scheduler_info()["workers"])``.
                     Default: number of child processes of this process
                     (correct for multiprocessing pools and local Dask workers).
        """
        self.interval = interval
        self.total_tasks = total_tasks
        self.workers_fn = workers_fn
        self.samples = []            # dicts, one per sample (for GUI charts)
        self._completed = 0
        self._failed = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._t_end = None
        self._baseline_mb = 0.0
        self._process = psutil.Process()

    # ---- task counters (called by the engine / GUI callback) ----------------
    def set_total_tasks(self, total):
        with self._lock:
            self.total_tasks = total

    def task_done(self, failed=False):
        with self._lock:
            if failed:
                self._failed += 1
            else:
                self._completed += 1

    def update_tasks(self, completed, failed=0, total=None):
        """Set absolute counters (use with an engine ``progress_cb``)."""
        with self._lock:
            self._completed, self._failed = completed, failed
            if total is not None:
                self.total_tasks = total

    # ---- measurement ---------------------------------------------------------
    def _children(self):
        try:
            return self._process.children(recursive=True)
        except psutil.Error:
            return []

    def _memory_mb(self):
        total = 0
        for proc in [self._process] + self._children():
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                continue
        return total / 1024 ** 2

    def _active_workers(self):
        if self.workers_fn is not None:
            try:
                return int(self.workers_fn())
            except Exception:
                return 0
        return len(self._children())

    def _build_sample(self):
        with self._lock:
            completed, failed, total = self._completed, self._failed, self.total_tasks
        done = completed + failed
        return {
            "elapsed": time.perf_counter() - self._t0,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_mb": self._memory_mb(),
            "system_ram_percent": psutil.virtual_memory().percent,
            "active_workers": self._active_workers(),
            "completed_tasks": completed,
            "failed_tasks": failed,
            "total_tasks": total,
            "progress_percent": min(100.0, 100.0 * done / total) if total else 0.0,
        }

    def snapshot(self):
        """Current values, always fresh. Safe to call from the GUI thread."""
        if self._t0 is None:
            raise RuntimeError("Monitor has not been started")
        return self._build_sample()

    def _loop(self):
        while not self._stop.wait(self.interval):
            self.samples.append(self._build_sample())

    def start(self):
        psutil.cpu_percent(interval=None)        # first call only primes the counter
        self.samples = []
        self._stop.clear()
        self._t_end = None
        self._t0 = time.perf_counter()
        self._baseline_mb = self._memory_mb()
        self.samples.append(self._build_sample())
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.samples.append(self._build_sample())
        self._t_end = self.samples[-1]["elapsed"]
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False

    def summary(self):
        """Averages and peaks over the whole run."""
        if not self.samples:
            return {"elapsed": 0.0, "avg_cpu_percent": 0.0, "peak_cpu_percent": 0.0,
                    "baseline_memory_mb": 0.0, "peak_memory_mb": 0.0,
                    "memory_increase_mb": 0.0, "max_active_workers": 0,
                    "completed_tasks": 0, "failed_tasks": 0, "total_tasks": self.total_tasks}
        cpu = [s["cpu_percent"] for s in self.samples[1:]] or [0.0]
        mem = [s["ram_mb"] for s in self.samples]
        last = self.samples[-1]
        return {
            "elapsed": last["elapsed"],
            "avg_cpu_percent": sum(cpu) / len(cpu),
            "peak_cpu_percent": max(cpu),
            "baseline_memory_mb": self._baseline_mb,
            "peak_memory_mb": max(mem),
            "memory_increase_mb": max(mem) - self._baseline_mb,
            "max_active_workers": max(s["active_workers"] for s in self.samples),
            "completed_tasks": last["completed_tasks"],
            "failed_tasks": last["failed_tasks"],
            "total_tasks": last["total_tasks"],
        }


def profile_call(func, *args, interval=0.1, **kwargs):
    """Run ``func(*args, **kwargs)`` under a monitor.

    Returns ``(result, perf)`` where perf has ``execution_time`` plus the
    monitor summary (CPU, peak RAM ...). Use it for engines that do not
    measure CPU / memory themselves (e.g. the graph engine):

        result, perf = profile_call(pagerank_multiprocessing, graph, ...)
    """
    monitor = PerformanceMonitor(interval=interval)
    t0 = time.perf_counter()
    with monitor:
        result = func(*args, **kwargs)
    perf = monitor.summary()
    perf["execution_time"] = time.perf_counter() - t0
    return result, perf
