# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``local-process``: CPU and memory of a local process, sampled with psutil."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.metrics_manager import (
    MetricRequest,
    MetricSeries,
    MetricsManager,
    TimeWindow,
    points_in,
    summarize,
)


class LocalProcessMetricsManager(MetricsManager):
    """Samples the process between ``start`` and ``stop``.

    Used with in-process models, where the measured service is the driver
    process itself. ``cpu`` is in cores (CPU seconds per second, children
    included) and ``memory`` is the resident set size in bytes.

    Options: ``pid`` (default: the current process, or ``handle['pid']`` of
    the deployment) and ``interval_s`` (default 0.5).
    """

    name: ClassVar[str] = "local-process"
    SUPPORTED: ClassVar[frozenset[str]] = frozenset({"cpu", "memory"})

    def __init__(
        self,
        *,
        deployment: Deployment | None = None,
        pid: int | None = None,
        interval_s: float = 0.5,
        clock: Callable[[], float] = time.time,
        **options: Any,
    ) -> None:
        import psutil

        if pid is None and deployment is not None and "pid" in deployment.handle:
            pid = int(deployment.handle["pid"])
        self.pid = pid or os.getpid()
        self.process = psutil.Process(self.pid)
        self.interval_s = float(interval_s)
        self._clock = clock
        self._points: dict[str, list[tuple[float, float]]] = {"cpu": [], "memory": []}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def supports(self, name: str) -> bool:
        return name in self.SUPPORTED

    def accepts(self, request: MetricRequest) -> bool:
        if request.manager is not None:
            return request.manager == self.name
        return request.well_known and self.supports(request.name)

    def _cpu_seconds(self) -> float:
        times = self.process.cpu_times()
        return times.user + times.system + getattr(times, "children_user", 0.0) + getattr(times, "children_system", 0.0)

    def sample_once(self, previous: tuple[float, float] | None) -> tuple[float, float]:
        """Record one point of each metric; return the CPU reference for the next."""
        now = self._clock()
        cpu_seconds = self._cpu_seconds()
        memory = float(self.process.memory_info().rss)
        with self._lock:
            self._points["memory"].append((now, memory))
            if previous is not None and now > previous[0]:
                cores = max(0.0, (cpu_seconds - previous[1]) / (now - previous[0]))
                self._points["cpu"].append((now, cores))
        return now, cpu_seconds

    def _loop(self) -> None:
        previous = self.sample_once(None)
        while not self._stop.wait(self.interval_s):
            previous = self.sample_once(previous)

    def start(self, metrics: Sequence[MetricRequest]) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="local-process-metrics", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def collect(self, window: TimeWindow, metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]:
        if self._thread is not None:
            # A last point at or after the end of the window.
            deadline = time.monotonic() + max(2.0, 3 * self.interval_s)
            while time.monotonic() < deadline:
                with self._lock:
                    latest = self._points["memory"][-1][0] if self._points["memory"] else None
                if latest is not None and latest >= window.end:
                    break
                time.sleep(min(0.05, self.interval_s))
        series = []
        for request in metrics:
            if request.name not in self.SUPPORTED:
                series.append(MetricSeries.failed(request, self.name, "not supported by local-process"))
                continue
            with self._lock:
                points = points_in(self._points[request.name], window)
            series.append(
                MetricSeries(
                    name=request.name,
                    unit=request.resolved_unit,
                    scope=request.scope,
                    source=self.name,
                    labels={"pid": str(self.pid)},
                    points=points,
                    summary=summarize([v for _, v in points], request.summary),
                    status="ok" if points else "empty",
                    reason=None if points else "no sample inside the window",
                )
            )
        return series
