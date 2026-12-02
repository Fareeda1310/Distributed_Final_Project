"""
Resource monitoring used while an experiment runs (CPU %, RAM).

What is measured (be precise about this in reports):
  * cpu_percent          SYSTEM-WIDE CPU usage of the whole machine (psutil.cpu_percent),
                         so other programs running at the same time are included.
  * process_cpu_percent  CPU used by the driver process plus all its child processes
                         (pool / Dask workers). 100 = one fully used core, so it can be
                         higher than 100 on multi-core runs.
  * memory_mb            resident memory (RSS) of the driver plus ALL its child
                         processes, i.e. multiprocessing pool workers and local Dask
                         workers. It is a total, not a per-worker value.
"""

import threading
import time

import psutil


class ResourceMonitor:
    """
        with ResourceMonitor() as monitor:
            ...run...
        monitor.summary()       # averages / peaks
        monitor.samples         # [(seconds, system_cpu %, memory_mb, process_cpu %), ...]
        monitor.latest()        # last sample, for the live monitoring screen
    """

    def __init__(self, interval=0.1):
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self._t0 = None
        self._baseline_mb = 0.0
        self._process = psutil.Process()
        self._known = {}                       # pid -> Process (cpu_percent needs a stable object)

    def _memory_mb(self):
        total = 0

        try:
            processes = [self._process] + self._process.children(recursive=True)
        except psutil.Error:
            processes = [self._process]

        for proc in processes:
            try:
                total += proc.memory_info().rss
            except psutil.Error:
                continue                      # process ended between listing and reading

        return total / 1024 ** 2

    def _process_cpu(self):
        """Summed CPU % of driver + children (first reading of a new process is 0)."""

        try:
            current = [self._process] + self._process.children(recursive=True)
        except psutil.Error:
            current = [self._process]

        total = 0.0
        alive = set()

        for proc in current:
            known = self._known.setdefault(proc.pid, proc)
            alive.add(proc.pid)

            try:
                total += known.cpu_percent(interval=None)
            except psutil.Error:
                continue

        for pid in set(self._known) - alive:
            del self._known[pid]

        return total

    def _sample(self):
        # sample layout: (seconds, system cpu %, memory MB of the process tree, process-tree cpu %)
        self.samples.append((
            time.perf_counter() - self._t0,
            psutil.cpu_percent(interval=None),
            self._memory_mb(),
            self._process_cpu(),
        ))

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        psutil.cpu_percent(interval=None)       # first call only primes the counter
        self._known = {}
        self._process_cpu()
        self.samples = []
        self._stop.clear()
        self._t0 = time.perf_counter()
        self._baseline_mb = self._memory_mb()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

        if self._thread is not None:
            self._thread.join(timeout=2.0)

        self._sample()
        return self

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        self.stop()
        return False

    def latest(self):
        return self.samples[-1] if self.samples else None

    def summary(self):
        if not self.samples:
            return {"avg_cpu_percent": 0.0, "peak_cpu_percent": 0.0,
                    "avg_process_cpu_percent": 0.0, "peak_process_cpu_percent": 0.0,
                    "baseline_memory_mb": 0.0, "peak_memory_mb": 0.0,
                    "memory_increase_mb": 0.0}

        cpu = [s[1] for s in self.samples[1:]] or [0.0]
        proc_cpu = [s[3] for s in self.samples[1:]] or [0.0]
        mem = [s[2] for s in self.samples]

        return {
            "avg_cpu_percent": sum(cpu) / len(cpu),
            "peak_cpu_percent": max(cpu),
            "avg_process_cpu_percent": sum(proc_cpu) / len(proc_cpu),
            "peak_process_cpu_percent": max(proc_cpu),
            "baseline_memory_mb": self._baseline_mb,
            "peak_memory_mb": max(mem),
            "memory_increase_mb": max(mem) - self._baseline_mb,
        }
