"""
Resource monitoring used while an experiment runs (CPU %, RAM).

RAM is the resident memory of the driver process plus ALL its child processes,
so it covers multiprocessing pool workers and local Dask workers alike.
"""

import threading
import time

import psutil


class ResourceMonitor:
    """
        with ResourceMonitor() as monitor:
            ...run...
        monitor.summary()       # averages / peaks
        monitor.samples         # [(seconds, cpu_percent, memory_mb), ...] for GUI charts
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

    def _sample(self):
        self.samples.append((
            time.perf_counter() - self._t0,
            psutil.cpu_percent(interval=None),
            self._memory_mb(),
        ))

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        psutil.cpu_percent(interval=None)       # first call only primes the counter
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
                    "baseline_memory_mb": 0.0, "peak_memory_mb": 0.0,
                    "memory_increase_mb": 0.0}

        cpu = [s[1] for s in self.samples[1:]] or [0.0]
        mem = [s[2] for s in self.samples]

        return {
            "avg_cpu_percent": sum(cpu) / len(cpu),
            "peak_cpu_percent": max(cpu),
            "baseline_memory_mb": self._baseline_mb,
            "peak_memory_mb": max(mem),
            "memory_increase_mb": max(mem) - self._baseline_mb,
        }
