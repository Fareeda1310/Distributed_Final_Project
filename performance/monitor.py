"""
Live performance monitor (psutil).

Collects, while an experiment runs: elapsed time, CPU, RAM, active workers,
completed / failed / total tasks and progress %. The GUI polls ``snapshot()``;
``summary()`` gives the final numbers.

How the numbers are measured (see README, "Monitoring method"):

* CPU   - CPU SECONDS of the driver + all child processes (psutil cpu_times).
          ``cores_used`` = cpu_seconds / elapsed; ``avg_cpu_percent`` is the share
          of the WHOLE machine used by the experiment, not by other programs.
          System-wide CPU is kept separately (``system_cpu_*``).
* RAM   - peak = driver peak + sum of the peak of every child process. Per-process
          peaks come from the OS (Windows ``peak_wset``, Linux/macOS ``ru_maxrss``)
          or the highest sample, so a short spike inside a live process is not
          missed. Children that start AND exit between two samples can still be
          missed (Unix: covered by RUSAGE_CHILDREN). Summing peaks is an upper
          bound of the simultaneous peak, and shared pages may be counted twice.
* Workers - child processes, without the multiprocessing resource tracker; or the
          value of ``workers_fn`` (recommended for Dask).

    monitor = PerformanceMonitor(total_tasks=100)
    with monitor:
        ...
        monitor.task_done()                 # or task_done(failed=True)
        gui.update(monitor.snapshot())
    print(monitor.summary())
"""

import logging
import sys
import threading
import time
from collections import deque

import psutil

try:
    import resource                          # Linux / macOS only
except ImportError:                          # Windows
    resource = None

log = logging.getLogger(__name__)
MB = 1024 ** 2
_TRACKERS = ("resource_tracker", "semaphore_tracker")


def _ru_maxrss_mb(who):
    """Peak RSS in MB reported by the OS for this process / its waited children."""
    if resource is None:
        return None
    raw = resource.getrusage(who).ru_maxrss
    return raw / MB if sys.platform == "darwin" else raw / 1024


_CPU_STEP = []                                              # measured once per process: [seconds] or [None]


def _cpu_timer_resolution(max_wait=0.3):
    """Smallest step (seconds) of the CPU-time counter that psutil reads (the one behind every CPU figure).

    Measured, not assumed: the process burns CPU until its own ``cpu_times()`` changes twice and the distance
    between the two changes is the step (about 10 ms on Linux, about 16 ms on Windows). The result is cached, so
    the ~20-30 ms spin happens once per process, after the monitored call. ``None`` if no step was observed.
    """
    if _CPU_STEP:
        return _CPU_STEP[0]
    value = None
    try:
        proc = psutil.Process()

        def used():
            ct = proc.cpu_times()
            return ct.user + ct.system

        deadline = time.perf_counter() + max_wait
        seen, last = [], used()
        while time.perf_counter() < deadline and len(seen) < 2:
            now = used()
            if now != last:
                seen.append(now)
                last = now
        if len(seen) == 2 and seen[1] > seen[0]:
            value = seen[1] - seen[0]
    except (psutil.Error, OSError):                        # pragma: no cover
        value = None
    _CPU_STEP.append(value)
    return value


class PerformanceMonitor:
    def __init__(self, interval=0.05, total_tasks=0, workers_fn=None, max_samples=5000):
        """
        interval     seconds between samples (short runs need a short interval)
        total_tasks  total number of tasks (for the progress %)
        workers_fn   optional callable returning the number of active workers,
                     e.g. ``lambda: len(client.scheduler_info()["workers"])``
        max_samples  length of the sample history kept for GUI charts (the
                     summary does not depend on it, so long runs use bounded memory)
        """
        self.interval = interval
        self.total_tasks = total_tasks
        self.workers_fn = workers_fn
        self.samples = deque(maxlen=max_samples)
        self._completed = self._failed = 0
        self._lock = threading.Lock()            # task counters
        self._scan_lock = threading.RLock()      # sampling state
        self._stop = threading.Event()
        self._thread = None
        self._t0 = self._t_end = None
        self._process = psutil.Process()
        self._ncpu = psutil.cpu_count() or 1
        self._workers_error_logged = False
        self._frozen = None                      # summary frozen by phase_end()
        self._phase_started = False
        self._reset_aggregates()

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
    def _reset_aggregates(self):
        self._child_mem_peak, self._child_cpu = {}, {}
        self._driver_mem_peak = 0.0
        self._peak_workers = 0
        self._cpu_peak_pct = 0.0
        self._sys_cpu_sum = 0.0
        self._sys_cpu_n = 0
        self._sys_cpu_peak = 0.0
        self._ram_peak_now = 0.0
        self._last_scan = None                    # (time, tree cpu seconds)
        self._pre_cpu = {}                        # CPU already used by children that existed at start

    def _children(self):
        try:
            return self._process.children(recursive=True)
        except psutil.Error:
            return []

    @staticmethod
    def _is_worker(proc):
        try:
            cmd = " ".join(proc.cmdline()).lower()
        except psutil.Error:
            return True
        return not any(t in cmd for t in _TRACKERS)

    def _driver_os_peak_mb(self):
        if resource is not None:
            return _ru_maxrss_mb(resource.RUSAGE_SELF)
        try:
            return getattr(self._process.memory_info(), "peak_wset", 0) / MB or None
        except psutil.Error:
            return None

    def _scan(self):
        """One pass over the process tree; updates peaks. Returns (rss_mb, workers, tree_cpu_s)."""
        with self._scan_lock:
            rss_total, cpu_total = 0.0, 0.0
            try:
                mi = self._process.memory_info()
                rss = mi.rss / MB
                self._driver_mem_peak = max(self._driver_mem_peak, rss)
                rss_total += rss
                ct = self._process.cpu_times()
                cpu_total += (ct.user + ct.system) - self._driver_cpu0
            except psutil.Error:
                pass

            workers = 0
            for proc in self._children():
                try:
                    mi = proc.memory_info()
                    ct = proc.cpu_times()
                except psutil.Error:
                    continue
                rss = mi.rss / MB
                peak = max(rss, getattr(mi, "peak_wset", 0) / MB)    # Windows: OS peak of this process
                self._child_mem_peak[proc.pid] = max(self._child_mem_peak.get(proc.pid, 0.0), peak)
                secs = max(0.0, ct.user + ct.system - self._pre_cpu.get(proc.pid, 0.0))
                self._child_cpu[proc.pid] = max(self._child_cpu.get(proc.pid, 0.0), secs)
                rss_total += rss
                cpu_total += secs
                if self._is_worker(proc):
                    workers += 1

            if self.workers_fn is not None:
                try:
                    workers = int(self.workers_fn())
                except Exception as exc:                              # never hide a broken counter
                    if not self._workers_error_logged:
                        log.warning("workers_fn failed: %r (reporting 0 workers)", exc)
                        self._workers_error_logged = True
                    workers = 0

            self._ram_peak_now = max(self._ram_peak_now, rss_total)
            self._peak_workers = max(self._peak_workers, workers)
            now = time.perf_counter()
            if self._last_scan is not None and now > self._last_scan[0]:
                pct = 100.0 * (cpu_total - self._last_scan[1]) / ((now - self._last_scan[0]) * self._ncpu)
                self._cpu_peak_pct = max(self._cpu_peak_pct, min(pct, 100.0))
            self._last_scan = (now, cpu_total)
            return rss_total, workers, cpu_total

    def _build_sample(self):
        rss, workers, cpu_s = self._scan()
        sys_cpu = psutil.cpu_percent(interval=None)
        self._sys_cpu_sum += sys_cpu
        self._sys_cpu_n += 1
        self._sys_cpu_peak = max(self._sys_cpu_peak, sys_cpu)
        with self._lock:
            completed, failed, total = self._completed, self._failed, self.total_tasks
        done = completed + failed
        elapsed = time.perf_counter() - self._t0
        return {
            "elapsed": elapsed,
            "cpu_percent": sys_cpu,                                   # system-wide, for the GUI gauge
            "process_cpu_percent": min(100.0, 100.0 * cpu_s / (max(elapsed, 1e-9) * self._ncpu)),
            "cpu_seconds": cpu_s,
            "ram_mb": rss,
            "system_ram_percent": psutil.virtual_memory().percent,
            "active_workers": workers,
            "completed_tasks": completed, "failed_tasks": failed, "total_tasks": total,
            "progress_percent": min(100.0, 100.0 * done / total) if total else 0.0,
        }

    def snapshot(self):
        """Current values, always fresh. Safe to call from the GUI thread."""
        if self._t0 is None:
            raise RuntimeError("Monitor has not been started")
        return self._build_sample()

    def _loop(self):
        while not self._stop.wait(self.interval):
            if self._frozen is None:             # after phase_end() the window is closed: no more samples
                self.samples.append(self._build_sample())

    def start(self):
        psutil.cpu_percent(interval=None)        # first call only primes the counter
        self.samples.clear()
        self._reset_aggregates()
        self._stop.clear()
        self._t_end = None
        self._frozen, self._phase_started = None, False
        ct = self._process.cpu_times()
        self._driver_cpu0 = ct.user + ct.system
        self._children_cpu0 = getattr(ct, "children_user", 0.0) + getattr(ct, "children_system", 0.0)
        for proc in self._children():             # e.g. a warm Dask cluster: its past CPU is not this run's
            try:
                cts = proc.cpu_times()
                self._pre_cpu[proc.pid] = cts.user + cts.system
            except psutil.Error:
                pass
        self._os_peak0 = self._driver_os_peak_mb()
        self._rusage_children0 = _ru_maxrss_mb(resource.RUSAGE_CHILDREN) if resource else None
        self._t0 = time.perf_counter()
        self.samples.append(self._build_sample())
        self._baseline_mb = self.samples[-1]["ram_mb"]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._frozen is None:                             # a closed timed phase keeps its own end
            self.samples.append(self._build_sample())        # final sample
            self._t_end = self.samples[-1]["elapsed"]
        return self

    # ---- timed phase (window = what the engine times as execution time) -------
    def phase_start(self):
        """Re-base every counter at the start of the engine's TIMED phase.

        ``profile_call`` starts the monitor before the engine is called, so pool / cluster start-up, input
        validation and result packaging would otherwise be inside the monitored window (the window was 100x the
        execution time for multiprocessing). The engine calls this right before its timer starts and ``phase_end``
        right after it stops; CPU time, memory peaks and the window length then describe exactly the timed phase.
        CPU already used by processes that exist now (the started workers) is not counted. No-op when the monitor
        is not running."""
        if self._t0 is None:
            return
        with self._scan_lock:
            ct = self._process.cpu_times()
            self._driver_cpu0 = ct.user + ct.system
            self._children_cpu0 = getattr(ct, "children_user", 0.0) + getattr(ct, "children_system", 0.0)
            self._reset_aggregates()
            for proc in self._children():
                try:
                    cts = proc.cpu_times()
                    self._pre_cpu[proc.pid] = cts.user + cts.system
                except psutil.Error:
                    pass
            self._os_peak0 = self._driver_os_peak_mb()
            self._rusage_children0 = _ru_maxrss_mb(resource.RUSAGE_CHILDREN) if resource else None
            self.samples.clear()
            self._frozen, self._t_end = None, None
            self._t0 = time.perf_counter()
            self._phase_started = True
            self.samples.append(self._build_sample())
            self._baseline_mb = self.samples[-1]["ram_mb"]

    def phase_end(self):
        """Close the window opened by ``phase_start``: the summary is frozen here, so start-up / shutdown work after
        the timed phase cannot change it. No-op without a preceding ``phase_start``."""
        if self._t0 is None or not self._phase_started or self._frozen is not None:
            return
        with self._scan_lock:
            self.samples.append(self._build_sample())
            self._t_end = self.samples[-1]["elapsed"]
            self._frozen = self._compute_summary()

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False

    # ---- results -------------------------------------------------------------
    def _peak_memory_mb(self):
        driver = self._driver_mem_peak
        os_peak = self._driver_os_peak_mb()
        if os_peak is not None and self._os_peak0 is not None and os_peak > self._os_peak0 + 0.5:
            driver = max(driver, os_peak)                    # the OS saw a higher peak than any sample
        children = sum(self._child_mem_peak.values())
        if resource is not None and self._rusage_children0 is not None:
            now = _ru_maxrss_mb(resource.RUSAGE_CHILDREN)
            if now > self._rusage_children0 + 0.5:
                children = max(children, now)                # covers children that exited between samples
        return max(driver + children, self._ram_peak_now)

    def _cpu_seconds(self):
        ct = self._process.cpu_times()
        driver = (ct.user + ct.system) - self._driver_cpu0
        children = sum(self._child_cpu.values())
        children = max(children, getattr(ct, "children_user", 0.0) + getattr(ct, "children_system", 0.0)
                       - self._children_cpu0)
        return max(0.0, driver + children)

    def summary(self):
        """Averages and peaks over the monitored window: the whole run, or only the timed phase when the engine
        reported it (``phase_start`` / ``phase_end``); ``monitor_scope`` says which."""
        return dict(self._frozen) if self._frozen is not None else self._compute_summary()

    def _compute_summary(self):
        if not self.samples:
            return {"elapsed": 0.0, "avg_cpu_percent": 0.0, "peak_cpu_percent": 0.0,
                    "cpu_seconds": 0.0, "cores_used": 0.0, "system_cpu_avg_percent": 0.0,
                    "system_cpu_peak_percent": 0.0, "baseline_memory_mb": 0.0, "peak_memory_mb": 0.0,
                    "memory_increase_mb": 0.0, "max_active_workers": 0, "completed_tasks": 0,
                    "failed_tasks": 0, "total_tasks": self.total_tasks,
                    "cpu_timer_resolution": _cpu_timer_resolution()}
        last = self.samples[-1]
        elapsed = self._t_end if self._t_end is not None else last["elapsed"]
        cpu_s = self._cpu_seconds()
        cores = min(cpu_s / elapsed, self._ncpu) if elapsed > 0 else 0.0   # tiny runs: monitor overhead can exceed 100 %
        peak = self._peak_memory_mb()
        return {
            "monitor_scope": "timed phase" if self._phase_started else "whole call",
            "elapsed": elapsed,
            "cpu_seconds": cpu_s,
            "cores_used": cores,
            "avg_cpu_percent": min(100.0, 100.0 * cores / self._ncpu),
            "peak_cpu_percent": max(self._cpu_peak_pct, min(100.0, 100.0 * cores / self._ncpu)),
            "system_cpu_avg_percent": self._sys_cpu_sum / self._sys_cpu_n if self._sys_cpu_n else 0.0,
            "system_cpu_peak_percent": self._sys_cpu_peak,
            "baseline_memory_mb": self._baseline_mb,
            "peak_memory_mb": peak,
            "memory_increase_mb": max(0.0, peak - self._baseline_mb),
            "max_active_workers": self._peak_workers,
            "completed_tasks": last["completed_tasks"],
            "failed_tasks": last["failed_tasks"],
            "total_tasks": last["total_tasks"],
            # smallest step of the OS CPU-time counter (psutil reads the same counters): about 16 ms on Windows,
            # ~1 ns on Linux. A run of only a few steps cannot have a meaningful CPU percentage.
            "cpu_timer_resolution": _cpu_timer_resolution(),
        }


def memory_limit_from_client(client):
    """Total Dask worker memory limit in MB (sum over workers), or None."""
    try:
        workers = client.scheduler_info()["workers"].values()
        total = sum(w.get("memory_limit", 0) for w in workers)
        return total / MB if total else None
    except Exception as exc:
        log.warning("cannot read the Dask memory limit: %r", exc)
        return None


def profile_call(func, *args, interval=0.05, workers_fn=None, total_tasks=0, timed_phase=False, **kwargs):
    """Run ``func(*args, **kwargs)`` under a monitor.

    Returns ``(result, perf)`` where perf has ``execution_time`` (the call
    itself, measured outside the monitor start/stop) plus the monitor summary.
    ``workers_fn`` / ``total_tasks`` are passed to the monitor.
    ``timed_phase=True`` also passes ``on_timed_start`` / ``on_timed_end`` callbacks to ``func`` (an engine that
    accepts them calls them around its timed phase, so CPU / memory describe that phase only).

        result, perf = profile_call(pagerank_multiprocessing, graph, num_processes=4)
    """
    monitor = PerformanceMonitor(interval=interval, total_tasks=total_tasks, workers_fn=workers_fn)
    if timed_phase:        # the engine narrows the monitored window to its timed phase through these two hooks
        kwargs["on_timed_start"], kwargs["on_timed_end"] = monitor.phase_start, monitor.phase_end
    with monitor:
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
    perf = monitor.summary()
    perf["execution_time"] = elapsed
    return result, perf
