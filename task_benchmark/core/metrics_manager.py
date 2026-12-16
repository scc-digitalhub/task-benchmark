# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Runtime metrics of the measured service (design section 5.5)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TimeWindow:
    """A measurement window in seconds since the epoch, driver clock."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("A window must not end before it starts")

    @property
    def duration(self) -> float:
        return self.end - self.start

    def shifted(self, offset: float) -> TimeWindow:
        return TimeWindow(self.start + offset, self.end + offset)

    def to_dict(self) -> dict[str, float]:
        return {"from": self.start, "to": self.end}


@dataclass(frozen=True)
class WellKnownMetric:
    unit: str
    scope: Literal["service", "node"]
    kind: Literal["gauge", "counter"] = "gauge"


#: Names with a fixed meaning and unit, so results of different sources compare.
WELL_KNOWN: Mapping[str, WellKnownMetric] = {
    "cpu": WellKnownMetric("cores", "service"),
    "memory": WellKnownMetric("bytes", "service"),
    "gpu_utilization": WellKnownMetric("ratio", "node"),
    "gpu_memory": WellKnownMetric("bytes", "node"),
    "power": WellKnownMetric("W", "node"),
    "temperature": WellKnownMetric("°C", "node"),
    "network_rx": WellKnownMetric("bytes/s", "service"),
    "network_tx": WellKnownMetric("bytes/s", "service"),
}

SUMMARIES = ("avg", "peak", "min", "p95", "last")
DERIVED = ("energy", "energy_per_request")


@dataclass(frozen=True)
class MetricRequest:
    name: str  # name in the result: "cpu", "power"
    query: str | None = None  # source-specific selector; None for well-known names
    unit: str | None = None
    kind: Literal["gauge", "counter"] = "gauge"
    scope: Literal["service", "node"] = "service"
    combine: Literal["none", "sum", "avg", "max"] = "none"
    summary: tuple[str, ...] = ("avg", "peak")
    derive: tuple[str, ...] = ()
    manager: str | None = None  # which source to ask; None = first that can

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("A metric needs a name")
        unknown = sorted(set(self.summary) - set(SUMMARIES))
        if unknown:
            raise ValueError(f"Unknown summaries for '{self.name}': {', '.join(unknown)}")
        unknown = sorted(set(self.derive) - set(DERIVED))
        if unknown:
            raise ValueError(f"Unknown derived metrics for '{self.name}': {', '.join(unknown)}")
        if self.combine not in ("none", "sum", "avg", "max"):
            raise ValueError(f"Unknown combine mode '{self.combine}'")
        if self.name not in WELL_KNOWN and (self.query is None or self.unit is None):
            raise ValueError(f"Custom metric '{self.name}' needs a query and a unit")

    @property
    def well_known(self) -> bool:
        return self.name in WELL_KNOWN and self.query is None

    @property
    def resolved_unit(self) -> str:
        if self.unit is not None:
            return self.unit
        return WELL_KNOWN[self.name].unit

    @classmethod
    def parse(cls, entry: str | Mapping[str, Any] | MetricRequest) -> MetricRequest:
        """Build from a spec entry: a well-known name or a mapping."""
        if isinstance(entry, MetricRequest):
            return entry
        if isinstance(entry, str):
            if entry not in WELL_KNOWN:
                raise ValueError(f"'{entry}' is not a well-known metric; give a query and a unit")
            known = WELL_KNOWN[entry]
            return cls(name=entry, kind=known.kind, scope=known.scope, unit=known.unit)
        data = dict(entry)
        name = data.get("name")
        if not isinstance(name, str):
            raise ValueError("A metric entry needs a name")
        if name in WELL_KNOWN:
            known = WELL_KNOWN[name]
            data.setdefault("unit", known.unit)
            data.setdefault("scope", known.scope)
            data.setdefault("kind", known.kind)
        for key in ("summary", "derive"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name}
        defaults = MetricRequest.parse(self.name) if self.name in WELL_KNOWN else None
        for key in ("query", "unit", "kind", "scope", "combine", "summary", "derive", "manager"):
            value = getattr(self, key)
            default = getattr(defaults, key) if defaults is not None else getattr(_DEFAULT_REQUEST, key)
            if value != default:
                data[key] = list(value) if isinstance(value, tuple) else value
        return data


_DEFAULT_REQUEST = MetricRequest(name="cpu")


@dataclass(frozen=True)
class MetricSeries:
    name: str
    unit: str
    scope: str
    source: str  # the manager that produced it
    labels: Mapping[str, str] = field(default_factory=dict)
    points: Sequence[tuple[float, float]] = ()  # (timestamp, value)
    summary: Mapping[str, float] = field(default_factory=dict)
    status: Literal["ok", "empty", "failed"] = "ok"
    reason: str | None = None
    clock_offset_s: float | None = None

    @classmethod
    def failed(cls, request: MetricRequest, source: str, reason: str) -> MetricSeries:
        return cls(
            name=request.name,
            unit=request.resolved_unit,
            scope=request.scope,
            source=source,
            status="failed",
            reason=reason,
        )


def summarize(values: Sequence[float], summaries: Sequence[str]) -> dict[str, float]:
    """Summary statistics of a series; empty for no values."""
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    computed = {
        "avg": float(array.mean()),
        "peak": float(array.max()),
        "min": float(array.min()),
        "p95": float(np.percentile(array, 95)),
        "last": float(array[-1]),
    }
    return {name: computed[name] for name in summaries}


def points_in(points: Sequence[tuple[float, float]], window: TimeWindow) -> list[tuple[float, float]]:
    return [(t, v) for t, v in points if window.start <= t <= window.end]


def combine_series(series: Sequence[MetricSeries], mode: str, request: MetricRequest) -> list[MetricSeries]:
    """Reduce several series of one request to one, by timestamp."""
    ok = [s for s in series if s.status == "ok" and s.points]
    if mode == "none" or len(ok) <= 1:
        return list(series)
    by_time: dict[float, list[float]] = {}
    for s in ok:
        for t, v in s.points:
            by_time.setdefault(t, []).append(v)
    reducer = {"sum": sum, "avg": lambda vs: sum(vs) / len(vs), "max": max}[mode]
    points = sorted((t, float(reducer(vs))) for t, vs in by_time.items())
    first = ok[0]
    return [
        replace(
            first,
            labels={"combined": f"{mode} of {len(ok)}"},
            points=points,
            summary=summarize([v for _, v in points], request.summary),
        )
    ]


class MetricsManager(ABC):
    """A source of runtime metrics, connected to what it measures when created."""

    name: ClassVar[str] = "metrics"

    def supports(self, name: str) -> bool:
        """Whether a well-known name can be served without a query."""
        return False

    def accepts(self, request: MetricRequest) -> bool:
        """Whether this manager should be asked for ``request``."""
        if request.manager is not None:
            return request.manager == self.name
        if request.well_known:
            return self.supports(request.name)
        return request.query is not None

    def start(self, metrics: Sequence[MetricRequest]) -> None:
        """Begin sampling, for sources that are not recorded elsewhere."""

    @abstractmethod
    def collect(self, window: TimeWindow, metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]: ...

    def stop(self) -> None:
        """End sampling."""


class MetricsCollector:
    """Routes requests to managers and isolates the failure of each metric."""

    def __init__(self, managers: Sequence[MetricsManager], requests: Sequence[MetricRequest]) -> None:
        self.managers = list(managers)
        self.requests = list(requests)
        self.routes: dict[int, list[MetricRequest]] = {i: [] for i in range(len(self.managers))}
        self.unrouted: list[MetricRequest] = []
        for request in self.requests:
            for index, manager in enumerate(self.managers):
                if manager.accepts(request):
                    self.routes[index].append(request)
                    break
            else:
                self.unrouted.append(request)

    def start(self) -> None:
        for index, manager in enumerate(self.managers):
            if self.routes[index]:
                try:
                    manager.start(self.routes[index])
                except Exception:  # noqa: BLE001 - reported at collection
                    logger.exception("Metrics manager '%s' failed to start", manager.name)

    def stop(self) -> None:
        for manager in self.managers:
            try:
                manager.stop()
            except Exception:  # noqa: BLE001 - stopping must not fail a run
                logger.exception("Metrics manager '%s' failed to stop", manager.name)

    def collect(self, window: TimeWindow) -> list[MetricSeries]:
        results: list[MetricSeries] = []
        for index, manager in enumerate(self.managers):
            requests = self.routes[index]
            if not requests:
                continue
            try:
                collected = list(manager.collect(window, requests))
            except Exception as exc:  # noqa: BLE001 - each metric fails alone
                logger.warning("Metrics manager '%s' failed: %s", manager.name, exc)
                results.extend(MetricSeries.failed(r, manager.name, f"{type(exc).__name__}: {exc}") for r in requests)
                continue
            for request in requests:
                mine = [s for s in collected if s.name == request.name]
                if not mine:
                    mine = [
                        MetricSeries(
                            name=request.name,
                            unit=request.resolved_unit,
                            scope=request.scope,
                            source=manager.name,
                            status="empty",
                            reason="the source returned no series",
                        )
                    ]
                results.extend(combine_series(mine, request.combine, request))
        for request in self.unrouted:
            results.append(MetricSeries.failed(request, "none", "no metrics manager supports this metric"))
        for series in results:
            if series.status != "ok":
                logger.warning("Metric '%s' from %s is %s: %s", series.name, series.source, series.status, series.reason)
        return results
