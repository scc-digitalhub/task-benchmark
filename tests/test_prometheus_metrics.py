# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The ``prometheus`` metrics manager against a fake Prometheus HTTP API."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from task_benchmark.core.deployment import Deployment, Target
from task_benchmark.core.metrics_manager import MetricRequest, MetricsCollector, TimeWindow
from task_benchmark.core.registry import create
from task_benchmark.impl.metrics_manager.prometheus import (
    DISCOVERY,
    SERIES_SETS,
    PrometheusMetricsManager,
    fill,
    parse_duration,
)
from task_benchmark.impl.metrics_manager.series import counter_rates

FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "json" / "prometheus_metrics.json"
RUN = "3d7fb75aebb3489d867457fb102bbb3e"
DEPLOYMENT = Deployment(
    endpoint="http://localhost:8080",
    protocol="http",
    model_name="m",
    target=Target("rpi5", arch="arm64_pi5"),
    provider="digitalhub",
    handle={"project": "test-xinet", "run_id": RUN},
)


def series(labels: dict, points: list[tuple[float, float]]) -> dict:
    return {"metric": labels, "values": [[t, str(v)] for t, v in points]}


class FakePrometheus:
    """Answers ``time()`` with its clock and other queries from ``answers`` (expr -> result list or error)."""

    def __init__(self, answers: dict[str, Any], *, ahead_s: float = 0.0) -> None:
        self.answers = answers
        self.ahead_s = ahead_s
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, request: Any, timeout: float) -> Any:
        url = urlsplit(request.full_url)
        params = {k: v[0] for k, v in parse_qs(url.query).items()}
        path = url.path.rsplit("/", 1)[-1]
        self.headers.append(dict(request.header_items()))
        if params["query"] == "time()":
            now = time.time() + self.ahead_s
            return self._ok({"resultType": "scalar", "result": [now, str(now)]})
        self.calls.append((path, params))
        answer = self.answers.get(params["query"], [])
        if isinstance(answer, HTTPError):
            raise answer
        return self._ok({"resultType": "matrix" if path == "query_range" else "vector", "result": answer})

    @staticmethod
    def _ok(data: dict) -> Any:
        body = json.dumps({"status": "success", "data": data}).encode()

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Response(body)


def manager(fake: FakePrometheus, **options: Any) -> PrometheusMetricsManager:
    options.setdefault("sleep", lambda s: None)
    return PrometheusMetricsManager(deployment=DEPLOYMENT, url="https://prom.example", opener=fake, **options)


def request(name: str, **kw: Any) -> MetricRequest:
    return MetricRequest.parse(name) if not kw else MetricRequest.parse({"name": name, **kw})


def builtin(name: str, series: str = "kubernetes") -> str:
    return fill(SERIES_SETS[series][name].query, {"run_id": RUN})


CPU = builtin("cpu")
MEMORY = builtin("memory")


def test_the_repository_fixture_gives_a_cpu_rate() -> None:
    answer = json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]["result"]
    values = answer[0]["values"]
    window = TimeWindow(values[0][0], values[-1][0])
    # The development platform labels its copies of the cAdvisor series with the run.
    fake = FakePrometheus({builtin("cpu", "dhcore"): answer})
    cpu, = manager(fake, series="dhcore").collect(window, [request("cpu")])
    assert cpu.status == "ok" and cpu.unit == "cores" and cpu.source == "prometheus"
    assert cpu.labels == {"namespace": "dev-platform", "pod": answer[0]["metric"]["pod"],
                          "container": answer[0]["metric"]["container"], "node": "rg4321b"}
    # One rate per counter update, not per step: the mean matches the increase over the window.
    assert len(cpu.points) == 60
    increase = (float(values[-1][1]) - float(values[0][1])) / (values[-1][0] - values[0][0])
    mean = sum(v for _, v in cpu.points) / len(cpu.points)
    assert mean == pytest.approx(increase, rel=0.05) and all(v >= 0 for _, v in cpu.points)
    path, params = fake.calls[0]
    assert path == "query_range" and params["step"] == "15" and float(params["start"]) == pytest.approx(window.start)


def test_counter_rates_between_updates() -> None:
    grid = [(0, 10.0), (15, 10.0), (30, 10.0), (45, 13.0), (60, 13.0), (75, 16.0)]
    assert counter_rates(grid) == [(45, 3 / 45), (75, 0.1)]
    assert counter_rates([(0, 5.0), (15, 5.0), (30, 5.0)]) == [(30, 0.0)]  # idle: zero, not empty
    assert counter_rates([(0, 9.0), (15, 2.0), (30, 5.0)]) == [(30, 0.2)]  # reset skipped


def test_memory_sums_the_containers_and_custom_metrics_stay_apart() -> None:
    gpu = 'DCGM_FI_DEV_GPU_UTIL{node="rg4321b"}'
    fake = FakePrometheus({
        MEMORY: [series({"container": "server", "pod": "p"}, [(1000, 1e6), (1015, 2e6)]),
                 series({"container": "sidecar", "pod": "p"}, [(1000, 5e5), (1015, 5e5)])],
        gpu: [series({"gpu": "0"}, [(1000, 40), (1015, 60)]), series({"gpu": "1"}, [(1000, 0), (1015, 10)])],
    })
    m = manager(fake)
    custom = request("gpu_util", query=gpu, unit="%")
    assert m.accepts(custom) and m.accepts(request("memory")) and not m.accepts(request("power"))
    memory, g0, g1 = m.collect(TimeWindow(1000, 1015), [request("memory"), custom])
    assert memory.labels == {"summed": "2"} and memory.points == [(1000, 1.5e6), (1015, 2.5e6)]
    assert (g0.labels, g1.labels) == ({"gpu": "0"}, {"gpu": "1"}) and g1.points == [(1000, 0.0), (1015, 10.0)]
    # ``combine`` still reduces them in the collector.
    combined = MetricsCollector([m], [request("gpu_util", query=gpu, unit="%", combine="avg")]).collect(
        TimeWindow(1000, 1015)
    )
    assert combined[0].points == [(1000, 20.0), (1015, 35.0)]


def test_clock_offset_moves_the_window_and_back() -> None:
    now = time.time()
    fake = FakePrometheus({MEMORY: [series({"pod": "p"}, [(now + 60 + d, 1.0) for d in (-90, -75, -60, -45, -30)])]},
                          ahead_s=60)
    memory, = manager(fake).collect(TimeWindow(now - 100, now - 20), [request("memory")])
    assert memory.clock_offset_s == pytest.approx(60, abs=0.5)
    _, params = fake.calls[0]
    assert float(params["start"]) == pytest.approx(now - 40, abs=0.5)
    assert [round(t - now) for t, _ in memory.points] == [-90, -75, -60, -45, -30]


def test_waits_for_the_window_to_settle() -> None:
    sleeps: list[float] = []
    now = time.time()
    fake = FakePrometheus({MEMORY: [series({"pod": "p"}, [(now - 30, 1.0), (now - 15, 1.0)])]})
    m = manager(fake, sleep=sleeps.append, now=lambda: now, step="15s")
    m.collect(TimeWindow(now - 30, now - 5), [request("memory")])
    assert len(sleeps) == 1 and sleeps[0] == pytest.approx(10, abs=0.6)  # end + one step
    sleeps.clear()
    late, = manager(fake, sleep=sleeps.append, now=lambda: now, wait_timeout_s=3).collect(
        TimeWindow(now - 30, now + 30), [request("memory")]
    )
    assert sleeps == [3] and "before the end of the window had settled" in late.reason


def test_placeholders_and_discovery() -> None:
    assert fill('x{run="$run_id", p="${project}"}', {"run_id": 'a"b', "project": "p"}) == 'x{run="a\\"b", p="p"}'
    with pytest.raises(KeyError, match=r"\$node, \$pod"):
        fill("$pod $node", {})
    discovery = fill(DISCOVERY["kubernetes"], {"run_id": RUN})
    power = 'meter_watts{device="rg4321b", profile="rpi5"}'
    temp = 'node_temp{pod=~"pod\\\\-a|pod\\\\-b"}'
    fake = FakePrometheus({
        discovery: [{"metric": {"namespace": "ns", "pod": "pod-a", "node": "rg4321b"}, "value": [1015, "1"]},
                    {"metric": {"namespace": "ns", "pod": "pod-b", "node": "rg4321b"}, "value": [1015, "1"]}],
        power: [series({}, [(1000, 5.0), (1015, 6.0)])],
        temp: [series({}, [(1000, 50.0)])],
    })
    m = manager(fake, queries={"power": 'meter_watts{device="$node", profile="$profile"}'})
    assert m.supports("power")
    p, t = m.collect(TimeWindow(1000, 1015), [request("power"), request("t", query='node_temp{pod=~"$pod"}', unit="C")])
    assert p.status == "ok" and p.unit == "W" and t.status == "ok"
    assert [c[0] for c in fake.calls].count("query") == 1  # discovery ran once, as an instant query at the end
    assert m.variables["pod"] == "pod\\-a|pod\\-b"


def test_failures_stay_per_metric() -> None:
    bad = HTTPError("u", 400, "Bad Request", {}, io.BytesIO(b'{"status":"error","error":"parse error at char 5"}'))
    fake = FakePrometheus({"broken(": bad, MEMORY: [series({"pod": "p"}, [(1000, 1.0)])]})
    no_discovery = manager(fake, discovery=None)
    broken, missing, memory, empty = no_discovery.collect(
        TimeWindow(1000, 1015),
        [request("x", query="broken(", unit="u"), request("y", query='up{pod="$pod"}', unit="u"),
         request("memory"), request("z", query="nothing", unit="u")],
    )
    assert broken.status == "failed" and "HTTP 400" in broken.reason and "parse error at char 5" in broken.reason
    assert missing.status == "failed" and "no value for $pod (discovery is off)" in missing.reason
    assert memory.status == "ok"
    assert empty.status == "empty" and "no series for nothing" in empty.reason


def test_credentials_are_references(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakePrometheus({})
    monkeypatch.setenv("PROM_TOKEN", "tok")
    manager(fake, credentials={"secret": "PROM_TOKEN"}).collect(TimeWindow(1000, 1015), [request("memory")])
    assert fake.headers[0]["Authorization"] == "Bearer tok"

    class SDK:
        def get_secret(self, name: str, project: str | None = None) -> Any:
            assert (name, project) == ("PROM_PASSWORD", "test-xinet")
            return type("Secret", (), {"read_secret_value": lambda self: "pw"})()

    fake = FakePrometheus({})
    manager(fake, credentials="PROM_PASSWORD", username="bench", sdk=SDK()).collect(
        TimeWindow(1000, 1015), [request("memory")]
    )
    assert fake.headers[0]["Authorization"] == "Basic YmVuY2g6cHc="
    # A Grafana or ingress token is already the encoded user:password.
    monkeypatch.setenv("PROM_BASIC", "YmVuY2g6cHc=")
    fake = FakePrometheus({})
    manager(fake, credentials={"env": "PROM_BASIC"}, auth="basic").collect(TimeWindow(1000, 1015), [request("memory")])
    assert fake.headers[0]["Authorization"] == "Basic YmVuY2g6cHc="
    with pytest.raises(RuntimeError, match="PROM_MISSING is not set"):
        manager(FakePrometheus({}), credentials={"env": "PROM_MISSING"})._auth_headers()


def test_options_and_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert [parse_duration(v) for v in (15, "15s", "500ms", "1m", "1h")] == [15, 15, 0.5, 60, 3600]
    with pytest.raises(ValueError, match="Invalid step"):
        PrometheusMetricsManager(url="http://p", step="fast")
    with pytest.raises(ValueError, match="queries.gpu_util: only well-known names"):
        PrometheusMetricsManager(url="http://p", queries={"gpu_util": "x"})
    monkeypatch.delenv("PROMETHEUS_URL", raising=False)
    with pytest.raises(ValueError, match="needs a 'url'"):
        create("metrics_manager", "prometheus", deployment=DEPLOYMENT)
    m = create("metrics_manager", "prometheus", deployment=DEPLOYMENT, url="https://prom.example/", step="30s")
    assert m.client.url == "https://prom.example" and m.step == 30
    assert m.variables == {"run_id": RUN, "project": "test-xinet", "profile": "rpi5", "arch": "arm64_pi5"}
    with pytest.raises(ValueError, match="Unknown series"):
        PrometheusMetricsManager(url="http://p", series="openshift")
    with pytest.raises(ValueError, match="Unknown auth"):
        PrometheusMetricsManager(url="http://p", auth="digest")


def test_builtin_queries_find_the_run_and_merge_copies() -> None:
    # Testbed: standard cAdvisor names, the run in the pod name, each series scraped by two jobs.
    for name in ("cpu", "memory", "network_rx", "network_tx"):
        query = builtin(name)
        assert f'pod=~".*{RUN}.*"' in query and query.startswith("max by (namespace, pod, ")
        assert ('container!=""' in query) == (name in ("cpu", "memory"))  # the network is counted per pod
    assert f'dhcore_run="{RUN}"' in builtin("memory", "dhcore") and "dhcore_container_" in builtin("cpu", "dhcore")
    assert [n for n, q in SERIES_SETS["kubernetes"].items() if q.counter] == ["cpu", "network_rx", "network_tx"]
    fake = FakePrometheus({builtin("network_rx"): [series({"interface": "eth0", "pod": "p"}, [(1000, 10.0), (1015, 10.0)])]})
    rx, = manager(fake).collect(TimeWindow(1000, 1015), [request("network_rx")])
    assert rx.points == [(1015, 0.0)] and rx.labels == {"interface": "eth0", "pod": "p"}  # idle: rate zero


def test_problems_are_logged(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging

    caplog.set_level(logging.INFO)
    unauthorized = HTTPError("u", 401, "Unauthorized", {}, io.BytesIO(b""))
    fake = FakePrometheus({MEMORY: unauthorized, CPU: []})
    monkeypatch.setenv("PROM_TOKEN", "tok")
    m = manager(fake, credentials={"env": "PROM_TOKEN"})
    memory, cpu = MetricsCollector([m], [request("memory"), request("cpu")]).collect(TimeWindow(1000, 1015))
    assert "sent Bearer authorization: check 'credentials' and 'auth'" in memory.reason
    assert "Metric 'memory' from prometheus is failed: HTTP 401 Unauthorized from https://prom.example" in caplog.text
    assert "Metric 'cpu' from prometheus is empty: Prometheus has no series for" in caplog.text
    fake = FakePrometheus({MEMORY: unauthorized})
    monkeypatch.delenv("PROMETHEUS_TOKEN", raising=False)
    no_token, = manager(fake).collect(TimeWindow(1000, 1015), [request("memory")])
    assert "no credentials sent" in no_token.reason
