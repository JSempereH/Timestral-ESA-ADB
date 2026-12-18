"""Resource measurement: wall time, CPU time/utilisation and peak RSS of a code block.

`ResourceMonitor` samples the current process's RSS from a background thread (psutil),
because `ru_maxrss` only ever reports the lifetime peak and cannot attribute a peak to
one particular call. CPU utilisation is (user+sys CPU seconds) / wall seconds, so 8.0
means "all 8 cores busy for the whole call".
"""
from __future__ import annotations

import os
import resource
import threading
import time
from dataclasses import dataclass, field

import psutil


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def lifetime_peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


@dataclass
class Measurement:
    wall_s: float = 0.0
    cpu_s: float = 0.0
    rss_before_mb: float = 0.0
    peak_rss_mb: float = 0.0

    @property
    def cpu_util(self) -> float:
        return self.cpu_s / self.wall_s if self.wall_s > 0 else 0.0

    @property
    def delta_peak_mb(self) -> float:
        return self.peak_rss_mb - self.rss_before_mb

    def as_dict(self) -> dict:
        return {
            "wall_s": self.wall_s,
            "cpu_s": self.cpu_s,
            "cpu_util": self.cpu_util,
            "rss_before_mb": self.rss_before_mb,
            "peak_rss_mb": self.peak_rss_mb,
            "delta_peak_mb": self.delta_peak_mb,
        }


@dataclass
class ResourceMonitor:
    """Context manager: `with ResourceMonitor() as m: ...; m.result`."""

    interval_s: float = 0.005
    result: Measurement = field(default_factory=Measurement)

    def __post_init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        while not self._stop.is_set():
            r = self._proc.memory_info().rss / 2**20
            if r > self.result.peak_rss_mb:
                self.result.peak_rss_mb = r
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceMonitor":
        self.result.rss_before_mb = rss_mb()
        self.result.peak_rss_mb = self.result.rss_before_mb
        self._cpu0 = self._proc.cpu_times()
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.result.wall_s = time.perf_counter() - self._t0
        cpu1 = self._proc.cpu_times()
        self.result.cpu_s = (cpu1.user - self._cpu0.user) + (cpu1.system - self._cpu0.system)
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.result.peak_rss_mb = max(self.result.peak_rss_mb, rss_mb())


class StageTimer:
    """Accumulates wall/CPU seconds per named stage (load, preprocess, inference, scoring...)."""

    def __init__(self) -> None:
        self.stages: dict[str, Measurement] = {}

    def stage(self, name: str) -> "_Stage":
        return _Stage(self, name)

    def as_dict(self) -> dict:
        return {k: v.as_dict() for k, v in self.stages.items()}


class _Stage:
    def __init__(self, timer: StageTimer, name: str) -> None:
        self.timer, self.name = timer, name

    def __enter__(self):
        self.mon = ResourceMonitor()
        self.mon.__enter__()
        return self

    def __exit__(self, *exc):
        self.mon.__exit__(*exc)
        acc = self.timer.stages.setdefault(self.name, Measurement(rss_before_mb=self.mon.result.rss_before_mb))
        acc.wall_s += self.mon.result.wall_s
        acc.cpu_s += self.mon.result.cpu_s
        acc.peak_rss_mb = max(acc.peak_rss_mb, self.mon.result.peak_rss_mb)
