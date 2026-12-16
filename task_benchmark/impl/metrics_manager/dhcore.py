# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``dhcore`` metrics manager: Core resource metrics of a serve run (design sections 5.5 and 10.4).

Roadmap M1.5, M1.6 and M3.6. The manager is created from a ``Deployment``, so
it always asks for the project and the run of the case. Endpoint and
credentials come from the DigitalHub SDK configuration
(``digitalhub.get_credentials_and_config``): outside the platform the
environment set up with ``dhcli``, inside a run what the platform injects. On
a 401 the token is refreshed once with ``digitalhub.refresh_token`` and the
request is repeated, because collection happens at the end of a long run.

Core answers ``GET <endpoint>/api/v1/-/<project>/resource_metrics/runs/<run id>``
with a list of entries, each holding named series of ``{timestamp, value}``
points, one every 15 seconds (``examples/json/dh_core_metrics.json``). A
``tvm+serve`` run has the series ``cpu``, ``cpu-requested``, ``memory``,
``memory-requested``, ``<interface>-receive``, ``<interface>-send`` and
volume figures.

- The well-known names are served from these series, summed over the
  containers or interfaces of the run:

  | Name | Core series | Note |
  | --- | --- | --- |
  | ``cpu`` | ``cpu`` | Core labels it ``seconds``; the values are CPU seconds per second, that is cores |
  | ``memory`` | ``memory`` | bytes |
  | ``network_rx`` | ``<interface>-receive`` | a byte counter, differentiated to bytes/s |
  | ``network_tx`` | ``<interface>-send`` | a byte counter, differentiated to bytes/s |

- Any other Core series is a custom metric whose ``query`` is the Core name,
  asked with ``manager: dhcore``. Each entry gives one series; ``kind:
  counter`` differentiates it.

Counters are differentiated between the points inside the window, never over
a fixed range that would reach before it.

Collection follows the rules of section 5.5. The window is moved to Core's
clock, read once from the ``Date`` header of its answer; Core is polled until
it has a point at or after the end of the window, or ``wait_timeout_s``
expires; only points inside the window are kept.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.metrics_manager import MetricRequest, MetricSeries, MetricsManager, TimeWindow

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CoreSource:
    """The Core series that serve a well-known name."""

    match: Callable[[str], bool]
    counter: bool = False


#: Well-known names and the Core series that serve them.
CORE_SERIES: Mapping[str, CoreSource] = {
    "cpu": CoreSource(lambda name: name == "cpu"),
    "memory": CoreSource(lambda name: name == "memory"),
    "network_rx": CoreSource(lambda name: name.endswith("-receive"), counter=True),
    "network_tx": CoreSource(lambda name: name.endswith("-send"), counter=True),
}
#: Labels of a Core entry kept on a series: what tells containers apart.
ENTRY_LABELS = ("pod", "container", "node")
#: The ``Date`` header has a resolution of one second: smaller offsets are noise.
MIN_CLOCK_OFFSET_S = 1.0


def _sdk() -> Any:
    try:
        import digitalhub
    except ImportError as exc:  # pragma: no cover - depends on the installed extras
        raise ImportError("The dhcore metrics manager needs the 'digitalhub' extra") from exc
    return digitalhub


def entry_labels(entry: Mapping[str, Any]) -> dict[str, str]:
    """Core labels are ``name:value`` strings."""
    labels: dict[str, str] = {}
    for item in (entry.get("metadata") or {}).get("labels") or []:
        name, sep, value = str(item).partition(":")
        if sep:
            labels.setdefault(name, value)
    return labels


def core_points(series: Mapping[str, Any]) -> list[tuple[float, float]]:
    """The ``(timestamp, value)`` points of one Core series, in time order."""
    points = []
    for point in series.get("metrics") or []:
        timestamp, value = point.get("timestamp"), point.get("value")
        if isinstance(timestamp, (int, float)) and isinstance(value, (int, float)) and not isinstance(value, bool):
            points.append((float(timestamp), float(value)))
    return sorted(points)


def sum_by_time(parts: Sequence[Sequence[tuple[float, float]]]) -> list[tuple[float, float]]:
    """Several series summed by timestamp; a timestamp counts where all of them have it."""
    if len(parts) == 1:
        return list(parts[0])
    common = set.intersection(*(set(t for t, _ in p) for p in parts)) if parts else set()
    totals: dict[float, float] = {}
    for points in parts:
        for t, v in points:
            if t in common:
                totals[t] = totals.get(t, 0.0) + v
    return sorted(totals.items())


def rates(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """A counter as rates per second between consecutive points; a reset (a drop) is skipped."""
    result = []
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t1 > t0 and v1 >= v0:
            result.append((t1, (v1 - v0) / (t1 - t0)))
    return result


def median_step(points: Sequence[tuple[float, float]]) -> float | None:
    times = sorted({t for t, _ in points})
    if len(times) < 2:
        return None
    gaps = sorted(b - a for a, b in zip(times, times[1:]))
    return gaps[len(gaps) // 2]


class DHCoreClient:
    """Reads Core resource metrics with the credentials of the DigitalHub SDK."""

    def __init__(
        self,
        *,
        endpoint: str | None = None,
        timeout: float = 30.0,
        opener: Callable[..., Any] = urlopen,
        sdk: Any = None,
    ) -> None:
        self._endpoint = endpoint
        self.timeout = timeout
        self._opener = opener
        self._sdk = sdk

    @property
    def sdk(self) -> Any:
        if self._sdk is None:
            self._sdk = _sdk()
        return self._sdk

    def _config(self) -> Mapping[str, Any]:
        """The SDK configuration, keys in upper case (``DHCORE_ENDPOINT``, ...)."""
        return {str(k).upper(): v for k, v in (self.sdk.get_credentials_and_config() or {}).items()}

    @staticmethod
    def _headers(config: Mapping[str, Any]) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        token = config.get("DHCORE_ACCESS_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        elif config.get("DHCORE_USER") and config.get("DHCORE_PASSWORD"):
            pair = f"{config['DHCORE_USER']}:{config['DHCORE_PASSWORD']}".encode()
            headers["Authorization"] = "Basic " + base64.b64encode(pair).decode("ascii")
        return headers

    def url(self, project: str, run_id: str, config: Mapping[str, Any] | None = None) -> str:
        endpoint = self._endpoint or (config or self._config()).get("DHCORE_ENDPOINT")
        if not endpoint:
            raise RuntimeError("No Core endpoint: configure the DigitalHub SDK (dhcli login) or pass 'endpoint'")
        return f"{str(endpoint).rstrip('/')}/api/v1/-/{quote(project, safe='')}/resource_metrics/runs/{quote(run_id, safe='')}"

    def run_metrics(self, project: str, run_id: str) -> tuple[list[Mapping[str, Any]], float | None]:
        """The entries of a run, and the offset of Core's clock from ours (seconds)."""
        for attempt in (0, 1):
            config = self._config()
            request = Request(self.url(project, run_id, config), headers=self._headers(config))
            sent = time.time()
            try:
                with self._opener(request, timeout=self.timeout) as response:
                    received = time.time()
                    body = json.loads(response.read() or b"[]")
                    date = response.headers.get("Date") if getattr(response, "headers", None) is not None else None
            except HTTPError as exc:
                if exc.code == 401 and attempt == 0:
                    logger.info("Core answered 401: refreshing the DigitalHub token and retrying once")
                    self.sdk.refresh_token()
                    continue
                raise RuntimeError(f"Core resource metrics of run {run_id}: HTTP {exc.code} {exc.reason}") from exc
            if not isinstance(body, list):
                raise ValueError(f"Core resource metrics of run {run_id}: expected a list, got {type(body).__name__}")
            offset = None
            if date:
                try:
                    offset = parsedate_to_datetime(date).timestamp() - (sent + received) / 2
                except (TypeError, ValueError):
                    offset = None
            return body, offset
        raise AssertionError("unreachable")


class DHCoreMetricsManager(MetricsManager):
    """Resource metrics of one serve run, read from DigitalHub Core.

    Created with the ``Deployment`` of the case: project and run come from
    its handle. Options:

    - ``project`` and ``run_id``: override the deployment handle;
    - ``wait_timeout_s``: how long to wait for a point at or after the end of
      the window (default 120); ``poll_interval_s`` between attempts (10);
    - ``request_timeout_s``: of each HTTP request (30);
    - ``endpoint``: the Core endpoint, by default the SDK's;
    - ``clock_sync``: move the window to Core's clock (default true).
    """

    name: ClassVar[str] = "dhcore"

    def __init__(
        self,
        *,
        deployment: Deployment | None = None,
        project: str | None = None,
        run_id: str | None = None,
        wait_timeout_s: float = 120.0,
        poll_interval_s: float = 10.0,
        request_timeout_s: float = 30.0,
        endpoint: str | None = None,
        clock_sync: bool = True,
        client: DHCoreClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
        **options: Any,
    ) -> None:
        handle = dict(deployment.handle) if deployment is not None else {}
        self.project = project or handle.get("project")
        self.run_id = run_id or handle.get("run_id")
        if not self.project or not self.run_id:
            raise ValueError("dhcore needs a project and a run: a DigitalHub deployment, or 'project' and 'run_id'")
        self.wait_timeout_s = float(wait_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.clock_sync = bool(clock_sync)
        self.client = client or DHCoreClient(endpoint=endpoint, timeout=request_timeout_s)
        self._sleep = sleep
        self.clock_offset_s: float | None = None  # read once, at the first answer

    def supports(self, name: str) -> bool:
        return name in CORE_SERIES

    def accepts(self, request: MetricRequest) -> bool:
        """Well-known ``cpu`` and ``memory``; custom metrics only when addressed to ``dhcore``."""
        if request.manager is not None:
            return request.manager == self.name
        return request.well_known and self.supports(request.name)

    # ------------------------------------------------------------------

    def _entries(self) -> list[Mapping[str, Any]]:
        entries, offset = self.client.run_metrics(self.project, self.run_id)
        if self.clock_offset_s is None:
            offset = offset or 0.0
            self.clock_offset_s = offset if self.clock_sync and abs(offset) >= MIN_CLOCK_OFFSET_S else 0.0
        mine = [e for e in entries if entry_labels(e).get("dhcore_run") == self.run_id or e.get("id") == self.run_id]
        return mine

    @staticmethod
    def _latest(entries: Sequence[Mapping[str, Any]], sources: Sequence[CoreSource]) -> float | None:
        latest = None
        for entry in entries:
            for series in entry.get("metrics") or []:
                if any(source.match(str(series.get("name"))) for source in sources):
                    points = core_points(series)
                    if points and (latest is None or points[-1][0] > latest):
                        latest = points[-1][0]
        return latest

    def _fetch(self, window: TimeWindow, sources: Any) -> tuple[list[Mapping[str, Any]], TimeWindow, str | None]:
        """Poll Core until a point reaches the end of the window; return entries and the window in Core time."""
        deadline = time.monotonic() + self.wait_timeout_s
        while True:
            entries = self._entries()
            core_window = window.shifted(self.clock_offset_s or 0.0)
            latest = self._latest(entries, list(sources))
            if latest is not None and latest >= core_window.end:
                return entries, core_window, None
            if time.monotonic() >= deadline:
                note = (
                    f"no point at or after the end of the window within {self.wait_timeout_s:g}s"
                    + (f"; the last is {core_window.end - latest:.0f}s earlier" if latest is not None else "")
                )
                return entries, core_window, note
            self._sleep(self.poll_interval_s)

    @staticmethod
    def _source(request: MetricRequest) -> CoreSource:
        if request.well_known:
            return CORE_SERIES[request.name]
        query = str(request.query)
        return CoreSource(lambda name, query=query: name == query, counter=request.kind == "counter")

    @staticmethod
    def _matching(entries: Sequence[Mapping[str, Any]], source: CoreSource) -> list[tuple[dict[str, str], list]]:
        parts = []
        for entry in entries:
            labels = entry_labels(entry)
            for series in entry.get("metrics") or []:
                name = str(series.get("name"))
                if source.match(name):
                    kept = {k: labels[k] for k in ENTRY_LABELS if k in labels}
                    parts.append(({**kept, "series": name}, core_points(series)))
        return parts

    def collect(self, window: TimeWindow, metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]:
        sources = {r.name: self._source(r) for r in metrics}
        entries, core_window, late = self._fetch(window, sources.values())
        offset = self.clock_offset_s or 0.0
        if not entries:
            return [
                MetricSeries.failed(r, self.name, f"Core has no resource metrics for run {self.run_id}") for r in metrics
            ]
        results: list[MetricSeries] = []
        for request in metrics:
            source = sources[request.name]
            parts = self._matching(entries, source)
            if not parts:
                wanted = request.query if not request.well_known else request.name
                results.append(self._empty(request, f"Core has no series for '{wanted}' in run {self.run_id}", offset))
                continue
            step = median_step(parts[0][1])
            # Only points inside the window count; counters become rates between them.
            parts = [(labels, [p for p in points if core_window.start <= p[0] <= core_window.end]) for labels, points in parts]
            if source.counter:
                parts = [(labels, rates(points)) for labels, points in parts]
            if request.well_known and len(parts) > 1:
                # The built-in names sum the containers or interfaces of the service (section 5.5).
                parts = [({"summed": str(len(parts))}, sum_by_time([p for _, p in parts]))]
            elif request.well_known:
                parts = [({k: v for k, v in parts[0][0].items() if k != "series"}, parts[0][1])]
            for labels, points in parts:
                if points:
                    results.append(
                        MetricSeries(
                            name=request.name,
                            unit=request.resolved_unit,
                            scope=request.scope,
                            source=self.name,
                            labels=labels,
                            points=[(t - offset, v) for t, v in points],
                            clock_offset_s=offset,
                            reason=late,
                        )
                    )
                else:
                    needed = "two points" if source.counter else "a point"
                    reason = (
                        f"Core has not {needed} inside the window of {core_window.duration:.0f}s"
                        + (f"; it keeps one point every {step:.0f}s" if step else "")
                        + (f"; {late}" if late else "")
                    )
                    results.append(self._empty(request, reason, offset, labels))
        return results

    def _empty(
        self, request: MetricRequest, reason: str, offset: float, labels: Mapping[str, str] | None = None
    ) -> MetricSeries:
        return MetricSeries(
            name=request.name,
            unit=request.resolved_unit,
            scope=request.scope,
            source=self.name,
            labels=dict(labels or {}),
            status="empty",
            reason=reason,
            clock_offset_s=offset,
        )
