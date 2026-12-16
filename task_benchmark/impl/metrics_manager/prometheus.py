# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``prometheus`` metrics manager: any series a Prometheus server holds (design 5.5 and 10.4).

Roadmap M3.9. The manager runs a range query over the measurement window for
each requested metric and turns the matrix it gets back into series
(``examples/json/prometheus_metrics.json`` is such an answer).

**Queries are PromQL templates.** Placeholders are written ``$name`` or
``${name}``, because PromQL uses braces itself. Values are escaped for a PromQL
string literal:

| Placeholder | From |
| --- | --- |
| ``$run_id``, ``$project`` | the handle of the deployment the manager was created for |
| ``$profile``, ``$arch`` | the target of the deployment |
| ``$namespace``, ``$pod``, ``$node`` | discovery, see below |
| anything else | the ``variables`` option |

**Discovery** runs once, only when a query needs ``$namespace``, ``$pod`` or
``$node`` and the ``variables`` option does not give them. One query lists the
label sets of the deployment's series at the end of the window; by default
the ``memory`` series of the chosen set, for example::

    group by (namespace, pod, node) (container_memory_working_set_bytes{pod=~".*$run_id.*", container!=""})

A label with one value is substituted as it is; several values (a service with
more pods) are joined into a regular expression ``a|b``, to be used with
``=~``.

**Built-in queries** serve ``cpu``, ``memory``, ``network_rx`` and
``network_tx`` on DigitalHub from the cAdvisor series, the same ones Core reads
for its own resource metrics (``prometheus-metrics-provider``). The option
``series`` chooses how a DigitalHub installation exposes them:

- ``kubernetes`` (default): the standard cAdvisor names; the run is found by
  the name of its pod, ``d-<runtime>serve-<run id>-...``, as Core's default
  configuration does (seen on the IPCEI testbed);
- ``dhcore``: the copies ``dhcore_container_*`` carrying the label
  ``dhcore_run`` (seen on the development platform).

| Name | Series (``kubernetes``) | Kind |
| --- | --- | --- |
| ``cpu`` | ``container_cpu_usage_seconds_total`` | counter of CPU seconds; its rate is cores |
| ``memory`` | ``container_memory_working_set_bytes`` | gauge, bytes |
| ``network_rx`` | ``container_network_receive_bytes_total`` | counter of bytes; its rate is bytes/s |
| ``network_tx`` | ``container_network_transmit_bytes_total`` | as above |

Each query keeps one series per container (per interface for the network,
which is counted for the whole pod):

- ``container!=""`` leaves out the cgroup of the whole pod and the ``pause``
  container, which would count every container twice;
- ``max by (namespace, pod, container, node)`` merges the copies of a series
  scraped by more than one job: on the testbed cAdvisor is scraped twice, by
  ``kubelet`` and ``kube-prometheus-stack-kubelet``.

Core reports ``rate(...[2m])`` of the counters; this manager differentiates
the raw counters inside the window.

The ``queries`` option replaces them or serves more well-known names (for
example ``power`` from a meter, ``gpu_utilization`` from DCGM). A custom metric
brings its own ``query`` and ``unit`` in the spec. A well-known name sums the
series of its query (the containers of the service); a custom metric keeps one
series per label set, unless ``combine`` says otherwise.

**Counters are differentiated here, over the exact window**, never with a
server-side ``rate()`` over a fixed range that would reach before the run. A
range query repeats the last sample of a counter at every step until the next
one is scraped, so the rate is taken between the points where the value
changes: the increase between two updates over the time between them. A
counter that never changes inside the window has rate zero.

**Time.** Prometheus's clock is read once with the query ``time()``; the window
is moved to it and the points back to the driver's clock. Prometheus evaluates
a range query from the latest sample it has, so before querying the manager
waits until the server's clock is ``settle_s`` past the end of the window (one
step by default), at most ``wait_timeout_s``.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import re
import ssl
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPSHandler, Request, build_opener

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.metrics_manager import WELL_KNOWN, MetricRequest, MetricSeries, MetricsManager, TimeWindow
from task_benchmark.impl.metrics_manager.series import counter_rates, median_step, sum_by_time

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PromQuery:
    """A PromQL template and whether its series are counters."""

    query: str
    counter: bool = False

    @classmethod
    def parse(cls, entry: str | Mapping[str, Any], name: str) -> PromQuery:
        if isinstance(entry, str):
            return cls(entry, counter=WELL_KNOWN[name].kind == "counter")
        data = dict(entry)
        query = data.pop("query", None)
        kind = data.pop("kind", WELL_KNOWN[name].kind)
        if not isinstance(query, str) or data or kind not in ("gauge", "counter"):
            raise ValueError(f"queries.{name}: a PromQL string, or a mapping with 'query' and 'kind' (gauge or counter)")
        return cls(query, counter=kind == "counter")


def _cadvisor(prefix: str, run: str) -> dict[str, PromQuery]:
    """The well-known names from cAdvisor series: one series per container, copies merged."""
    per_container = "max by (namespace, pod, container, node)"
    per_interface = "max by (namespace, pod, interface, node)"
    return {
        "cpu": PromQuery(f'{per_container} ({prefix}container_cpu_usage_seconds_total{{{run}, container!=""}})', True),
        "memory": PromQuery(f'{per_container} ({prefix}container_memory_working_set_bytes{{{run}, container!=""}})'),
        "network_rx": PromQuery(f"{per_interface} ({prefix}container_network_receive_bytes_total{{{run}}})", True),
        "network_tx": PromQuery(f"{per_interface} ({prefix}container_network_transmit_bytes_total{{{run}}})", True),
    }


#: Built-in queries of each way a DigitalHub installation exposes cAdvisor series.
SERIES_SETS: Mapping[str, Mapping[str, PromQuery]] = {
    "kubernetes": _cadvisor("", 'pod=~".*$run_id.*"'),
    "dhcore": _cadvisor("dhcore_", 'dhcore_run="$run_id"'),
}
DISCOVERY: Mapping[str, str] = {
    "kubernetes": 'group by (namespace, pod, node) (container_memory_working_set_bytes{pod=~".*$run_id.*", container!=""})',
    "dhcore": 'group by (namespace, pod, node) (dhcore_container_memory_working_set_bytes{dhcore_run="$run_id", container!=""})',
}
#: The built-in queries of the default set.
BUILTIN_QUERIES = SERIES_SETS["kubernetes"]
#: The placeholders discovery fills.
DISCOVERED = ("namespace", "pod", "node")
#: Labels kept on a single series of a well-known name.
KEPT_LABELS = ("namespace", "pod", "container", "interface", "node")
#: Prometheus refuses a range query of more than 11000 points per series.
MAX_POINTS = 11000
MIN_CLOCK_OFFSET_S = 1.0

_PLACEHOLDER = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
_DURATION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*$")


class PrometheusError(RuntimeError):
    """Prometheus refused a query or could not be reached."""


def parse_duration(value: float | int | str, what: str = "duration") -> float:
    """Seconds from a number or a Prometheus-style duration: ``15s``, ``500ms``, ``1m``, ``1h``."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
    else:
        match = _DURATION.match(str(value))
        if not match:
            raise ValueError(f"Invalid {what} '{value}': a number of seconds or e.g. '15s', '1m'")
        seconds = float(match.group(1)) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[match.group(2) or "s"]
    if seconds <= 0:
        raise ValueError(f"Invalid {what} '{value}': it must be positive")
    return seconds


def placeholders(template: str) -> set[str]:
    return {m.group(1) or m.group(2) for m in _PLACEHOLDER.finditer(template)}


def promql_string(value: str) -> str:
    """A value made safe inside a double-quoted PromQL string."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def fill(template: str, variables: Mapping[str, str]) -> str:
    """Replace ``$name`` and ``${name}``; a missing name raises ``KeyError`` naming all of them."""
    missing = sorted(placeholders(template) - set(variables))
    if missing:
        raise KeyError(", ".join(f"${name}" for name in missing))
    return _PLACEHOLDER.sub(lambda m: promql_string(str(variables[m.group(1) or m.group(2)])), template)


def matrix(data: Mapping[str, Any]) -> list[tuple[dict[str, str], list[tuple[float, float]]]]:
    """The series of a query answer (``matrix`` or ``vector``): labels without ``__name__``, finite points."""
    kind = data.get("resultType")
    if kind not in ("matrix", "vector"):
        raise PrometheusError(f"expected a matrix or a vector, got {kind!r}")
    parts = []
    for item in data.get("result") or []:
        labels = {str(k): str(v) for k, v in (item.get("metric") or {}).items() if k != "__name__"}
        values = item.get("values") or ([item["value"]] if "value" in item else [])
        points = []
        for timestamp, value in values:
            number = float(value)
            if math.isfinite(number):
                points.append((float(timestamp), number))
        parts.append((labels, sorted(points)))
    return parts


class PrometheusClient:
    """The HTTP API of a Prometheus server: instant and range queries."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | Callable[[], Mapping[str, str]] | None = None,
        timeout: float = 30.0,
        verify_tls: bool = True,
        ca_file: str | None = None,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        self._headers = headers
        self.timeout = timeout
        if opener is None:
            context = ssl.create_default_context(cafile=ca_file)
            if not verify_tls:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
            opener = build_opener(HTTPSHandler(context=context)).open
        self._opener = opener

    def headers(self) -> dict[str, str]:
        extra = self._headers() if callable(self._headers) else self._headers
        return {"Accept": "application/json", **dict(extra or {})}

    def get(self, path: str, params: Mapping[str, Any]) -> Mapping[str, Any]:
        headers = self.headers()
        request = Request(f"{self.url}/api/v1/{path}?{urlencode(params)}", headers=headers)
        logger.debug("Prometheus %s: %s", path, params.get("query"))
        try:
            with self._opener(request, timeout=self.timeout) as response:
                body = json.loads(response.read() or b"{}")
        except HTTPError as exc:
            detail = ""
            try:
                detail = json.loads(exc.read() or b"{}").get("error", "")
            except (ValueError, AttributeError):
                pass
            hint = ""
            if exc.code in (401, 403):
                sent = (headers.get("Authorization") or "").split(" ", 1)[0]
                hint = (
                    f"; sent {sent} authorization: check 'credentials' and 'auth' (bearer or basic)"
                    if sent
                    else "; no credentials sent: set 'credentials' (or PROMETHEUS_TOKEN)"
                )
            raise PrometheusError(
                f"HTTP {exc.code} {exc.reason} from {self.url}" + (f": {detail}" if detail else "") + hint
            ) from exc
        except URLError as exc:
            raise PrometheusError(f"cannot reach {self.url}: {exc.reason}") from exc
        if body.get("status") != "success":
            raise PrometheusError(f"{body.get('errorType', 'error')}: {body.get('error', body)}")
        for warning in body.get("warnings") or []:
            logger.warning("Prometheus: %s", warning)
        return body.get("data") or {}

    def query(self, expr: str, at: float | None = None) -> Mapping[str, Any]:
        params: dict[str, Any] = {"query": expr}
        if at is not None:
            params["time"] = f"{at:.3f}"
        return self.get("query", params)

    def query_range(self, expr: str, start: float, end: float, step: float) -> Mapping[str, Any]:
        return self.get("query_range", {"query": expr, "start": f"{start:.3f}", "end": f"{end:.3f}", "step": f"{step:g}"})

    def clock_offset(self) -> float:
        """Prometheus's clock minus ours, in seconds, from the query ``time()``."""
        sent = time.time()
        data = self.query("time()")
        received = time.time()
        result = data.get("result")
        if data.get("resultType") != "scalar" or not isinstance(result, list) or len(result) != 2:
            raise PrometheusError(f"unexpected answer to time(): {data}")
        return float(result[1]) - (sent + received) / 2


class PrometheusMetricsManager(MetricsManager):
    """Runtime metrics from a Prometheus server, selected by PromQL templates.

    Options:

    - ``url``: the server, e.g. ``https://prometheus.example`` (default: the
      ``PROMETHEUS_URL`` environment variable);
    - ``credentials``: where the token is, never the token itself (a spec ends
      up in the results): ``{secret: NAME}`` reads the environment variable
      ``NAME``, or else the DigitalHub secret ``NAME`` of the project;
      ``{env: NAME}`` only the environment variable. Without it,
      ``PROMETHEUS_TOKEN`` is used when set. The token is sent as a bearer
      token, or with ``auth: basic`` as an HTTP basic token: the password of
      ``username``, or without ``username`` the encoded ``user:password``
      itself (a Grafana or ingress token);
    - ``headers``: extra HTTP headers; ``verify_tls`` (true), ``ca_file``;
    - ``step``: of the range queries (``15s``); ``request_timeout_s`` (30);
    - ``settle_s``: how long after the end of the window, in the server's
      clock, to wait before querying (default: one step); ``wait_timeout_s``:
      the longest such wait (120);
    - ``series``: the built-in queries, ``kubernetes`` (default) or
      ``dhcore``, see the module documentation;
    - ``queries``: well-known names and their templates, a string or
      ``{query, kind}``, on top of the built-in ones;
    - ``discovery``: the discovery template (default: the one of ``series``),
      or null to skip it;
    - ``variables``: more placeholder values, or fixed ones;
    - ``clock_sync``: move the window to the server's clock (true).
    """

    name: ClassVar[str] = "prometheus"

    def __init__(
        self,
        *,
        deployment: Deployment | None = None,
        url: str | None = None,
        credentials: str | Mapping[str, Any] | None = None,
        username: str | None = None,
        auth: str | None = None,
        headers: Mapping[str, str] | None = None,
        step: float | str = "15s",
        settle_s: float | str | None = None,
        wait_timeout_s: float = 120.0,
        request_timeout_s: float = 30.0,
        series: str = "kubernetes",
        queries: Mapping[str, str | Mapping[str, Any]] | None = None,
        discovery: str | None = "auto",
        variables: Mapping[str, Any] | None = None,
        clock_sync: bool = True,
        verify_tls: bool = True,
        ca_file: str | None = None,
        opener: Callable[..., Any] | None = None,
        sdk: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.step = parse_duration(step, "step")
        self.settle_s = self.step if settle_s is None else parse_duration(settle_s, "settle_s")
        self.wait_timeout_s = float(wait_timeout_s)
        self.clock_sync = bool(clock_sync)
        unknown = sorted(set(queries or {}) - set(WELL_KNOWN))
        if unknown:
            raise ValueError(
                f"queries.{unknown[0]}: only well-known names ({', '.join(WELL_KNOWN)}) take a query here; "
                "a custom metric gives its query and unit in metrics.collect"
            )
        if series not in SERIES_SETS:
            raise ValueError(f"Unknown series '{series}': {' or '.join(SERIES_SETS)}")
        self.series = series
        self.queries = {**SERIES_SETS[series], **{n: PromQuery.parse(q, n) for n, q in (queries or {}).items()}}
        self.discovery = DISCOVERY[series] if discovery == "auto" else discovery
        self.auth = auth or ("basic" if username else "bearer")
        if self.auth not in ("bearer", "basic"):
            raise ValueError(f"Unknown auth '{auth}': bearer or basic")

        handle = dict(deployment.handle) if deployment is not None else {}
        found: dict[str, str] = {}
        for key in ("run_id", "project"):
            if handle.get(key):
                found[key] = str(handle[key])
        if deployment is not None:
            found["profile"] = deployment.target.profile
            if deployment.target.arch:
                found["arch"] = deployment.target.arch
        self.variables = {**found, **{str(k): str(v) for k, v in (variables or {}).items()}}

        self._credentials = credentials
        self._username = username
        self._extra_headers = dict(headers or {})
        self._sdk = sdk
        self._token: str | None = None
        self._token_read = False
        url = url or os.environ.get("PROMETHEUS_URL")
        if not url:
            raise ValueError("prometheus needs a 'url' (or the PROMETHEUS_URL environment variable)")
        self.client = PrometheusClient(
            url, headers=self._auth_headers, timeout=request_timeout_s, verify_tls=verify_tls, ca_file=ca_file,
            opener=opener,
        )
        self._sleep = sleep
        self._now = now
        self.clock_offset_s: float | None = None
        self._discovered = False
        self._discovery_note: str | None = None

    # -- credentials ---------------------------------------------------

    def _read_token(self) -> str | None:
        ref = self._credentials
        if ref is None:
            return os.environ.get("PROMETHEUS_TOKEN") or None
        if isinstance(ref, str):
            ref = {"secret": ref}
        ref = dict(ref)
        if "env" in ref:
            value = os.environ.get(str(ref["env"]))
            if not value:
                raise RuntimeError(f"credentials: the environment variable {ref['env']} is not set")
            return value
        if "secret" in ref:
            name = str(ref["secret"])
            if os.environ.get(name):
                return os.environ[name]
            project = ref.get("project") or self.variables.get("project")
            try:
                sdk = self._sdk
                if sdk is None:
                    import digitalhub as sdk
                return str(sdk.get_secret(name, project=project).read_secret_value())
            except Exception as exc:  # noqa: BLE001 - reported with the name, never the value
                raise RuntimeError(
                    f"credentials: secret {name} is neither an environment variable nor readable "
                    f"as a DigitalHub secret of project {project!r} ({type(exc).__name__})"
                ) from None
        raise ValueError("credentials: {secret: NAME} or {env: NAME}")

    def _auth_headers(self) -> dict[str, str]:
        if not self._token_read:
            self._token = self._read_token()
            self._token_read = True
        headers = dict(self._extra_headers)
        if self._token:
            if self.auth == "bearer":
                headers["Authorization"] = f"Bearer {self._token}"
            elif self._username:
                pair = f"{self._username}:{self._token}".encode()
                headers["Authorization"] = "Basic " + base64.b64encode(pair).decode("ascii")
            else:  # already the encoded user:password
                headers["Authorization"] = f"Basic {self._token}"
        return headers

    # -- routing -------------------------------------------------------

    def supports(self, name: str) -> bool:
        return name in self.queries

    def _source(self, request: MetricRequest) -> PromQuery:
        if request.well_known:
            return self.queries[request.name]
        return PromQuery(str(request.query), counter=request.kind == "counter")

    # -- collection ----------------------------------------------------

    def _offset(self) -> float:
        if self.clock_offset_s is None:
            offset = self.client.clock_offset() if self.clock_sync else 0.0
            self.clock_offset_s = offset if abs(offset) >= MIN_CLOCK_OFFSET_S else 0.0
        return self.clock_offset_s

    def _settle(self, server_window: TimeWindow, offset: float) -> str | None:
        """Wait until the server's clock is ``settle_s`` past the window; a note if that takes too long."""
        wait = server_window.end + self.settle_s - (self._now() + offset)
        if wait <= 0:
            return None
        if wait > self.wait_timeout_s:
            self._sleep(self.wait_timeout_s)
            return f"queried {wait - self.wait_timeout_s:.0f}s before the end of the window had settled"
        self._sleep(wait)
        return None

    def _discover(self, server_window: TimeWindow) -> None:
        self._discovered = True
        if not self.discovery:
            self._discovery_note = "discovery is off"
            return
        try:
            expr = fill(self.discovery, self.variables)
            parts = matrix(self.client.query(expr, at=server_window.end))
        except KeyError as exc:
            self._discovery_note = f"the discovery query needs {exc.args[0]}"
            return
        except PrometheusError as exc:
            self._discovery_note = f"discovery failed: {exc}"
            logger.warning("Prometheus: %s", self._discovery_note)
            return
        for label in DISCOVERED:
            if label in self.variables:
                continue
            values = sorted({labels[label] for labels, _ in parts if labels.get(label)})
            if len(values) == 1:
                self.variables[label] = values[0]
            elif values:
                self.variables[label] = "|".join(re.escape(v) for v in values)
        if not parts:
            self._discovery_note = f"discovery found no series ({expr})"
            logger.warning("Prometheus: %s", self._discovery_note)
        else:
            logger.info(
                "Prometheus discovery: %s",
                ", ".join(f"{k}={self.variables[k]}" for k in DISCOVERED if k in self.variables),
            )

    def _expr(self, template: str, server_window: TimeWindow) -> str:
        needed = placeholders(template)
        if not self._discovered and any(n in needed and n not in self.variables for n in DISCOVERED):
            self._discover(server_window)
        try:
            return fill(template, self.variables)
        except KeyError as exc:
            note = f" ({self._discovery_note})" if self._discovery_note and set(DISCOVERED) & needed else ""
            raise PrometheusError(f"no value for {exc.args[0]}{note}") from None

    def collect(self, window: TimeWindow, metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]:
        logger.info(
            "Prometheus %s: %d metric(s) over a window of %.0fs", self.client.url, len(metrics), window.duration
        )
        offset = self._offset()
        if offset:
            logger.info("Prometheus clock is %+.1fs from the driver's: window shifted", offset)
        server_window = window.shifted(offset)
        late = self._settle(server_window, offset)
        results: list[MetricSeries] = []
        for request in metrics:
            try:
                collected = self._collect_one(request, server_window, offset, late)
            except PrometheusError as exc:  # each metric fails alone; the collector logs it
                collected = [replace(MetricSeries.failed(request, self.name, str(exc)), clock_offset_s=offset)]
            for series in collected:
                if series.status == "ok":
                    logger.info(
                        "Prometheus %s: %d point(s)%s", request.name, len(series.points),
                        f" {dict(series.labels)}" if series.labels else "",
                    )
            results.extend(collected)
        return results

    def _collect_one(
        self, request: MetricRequest, server_window: TimeWindow, offset: float, late: str | None
    ) -> list[MetricSeries]:
        source = self._source(request)
        expr = self._expr(source.query, server_window)
        step = max(self.step, server_window.duration / (MAX_POINTS - 1))
        parts = matrix(self.client.query_range(expr, server_window.start, server_window.end, step))
        if not parts:
            return [self._empty(request, f"Prometheus has no series for {expr}", offset)]
        parts = [
            (labels, [p for p in points if server_window.start <= p[0] <= server_window.end]) for labels, points in parts
        ]
        if request.well_known and len(parts) > 1:
            # The built-in names sum the containers of the service (section 5.5); counters before differentiating.
            parts = [({"summed": str(len(parts))}, sum_by_time([p for _, p in parts]))]
        elif request.well_known:
            parts = [({k: v for k, v in parts[0][0].items() if k in KEPT_LABELS}, parts[0][1])]
        results = []
        for labels, points in parts:
            spacing = median_step(points)
            if source.counter:
                points = counter_rates(points)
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
                    f"Prometheus has not {needed} inside the window of {server_window.duration:.0f}s"
                    + f" (step {spacing or step:g}s)"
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
