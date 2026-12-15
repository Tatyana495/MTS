"""Measure current process RSS during a load run, including native allocations."""
import platform
import threading
import psutil


class ResourceMonitor:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.proc = psutil.Process()
        self.stop = threading.Event()
        self.peak = 0
        self.thread = None

    def sample(self):
        self.peak = max(self.peak, self.proc.memory_info().rss)

    def _poll(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.sample()

    def metadata(self):
        return {'rss_sampled_peak_mb': self.peak / 2**20, 'rss_sampling_interval_seconds': self.interval,
                'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                'processor': platform.processor() or platform.machine(),
                                'logical_cpus': psutil.cpu_count(), 'catboost_threads': 5}}
