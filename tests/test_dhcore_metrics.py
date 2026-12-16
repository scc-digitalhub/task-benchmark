# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The ``dhcore`` metrics manager against a fake Core and the SDK configuration."""

from __future__ import annotations

import io
import json
from email.utils import formatdate
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from task_benchmark.core.deployment import Deployment, Target
from task_benchmark.core.metrics_manager import MetricRequest, MetricsCollector, TimeWindow
from task_benchmark.core.registry import create
from task_benchmark.impl.metrics_manager.dhcore import DHCoreClient, DHCoreMetricsManager, rates

RUN = "d8cdf159fc8f4dac8adaf5f15e78336d"
FIXTURE = Path(__file__).resolve().parents[1] / "examples" / "json" / "dh_core_metrics.json"
DEPLOYMENT = Deployment(
    endpoint="http://localhost:8080",
    protocol="http",
    model_name="m",
    target=Target("cpu"),
    provider="digitalhub",
    handle={"project": "test-deploy", "run_id": RUN},
)


def entry(container: str | None, name: str, unit: str, points: list[tuple[int, float]], run: str = RUN) -> dict:
    labels = [f"dhcore_run:{run}", "pod:pod-1", "node:rg4321a"]
    if container:
        labels.append(f"container:{container}")
    return {
        "id": f"pod-1/{container or 'pod'}-{name}",
        "metadata": {"labels": labels},
        "metrics": [
            {
                "name": name,
                "unit": unit,
                "metrics": [{"timestamp": t, "value": v} for t, v in points],
                "summary": [],
            }
        ],
    }


class FakeSDK:
    def __init__(self) -> None:
        self.token = "old"
        self.refreshes = 0

    def get_credentials_and_config(self) -> dict:
        return {"DHCORE_ENDPOINT": "https://core.example/", "DHCORE_ACCESS_TOKEN": self.token}

    def refresh_token(self) -> None:
        self.refreshes += 1
        self.token = "new"


class FakeCore:
    """Answers each request with the next entry list; ``401`` while the token is old, if asked."""

    def __init__(self, answers: list[list[dict]], *, server_ahead_s: float = 0.0, reject_old_token: bool = False):
        self.answers = answers
        self.server_ahead_s = server_ahead_s
        self.reject_old_token = reject_old_token
        self.requests: list[Any] = []

    def __call__(self, request: Any, timeout: float) -> Any:
        import time

        self.requests.append(request)
        if self.reject_old_token and request.headers.get("Authorization") == "Bearer old":
            raise HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))
        body = self.answers[min(len(self.requests) - 1, len(self.answers) - 1)]

        class Response(io.BytesIO):
            headers = {"Date": formatdate(time.time() + self.server_ahead_s, usegmt=True)}

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Response(json.dumps(body).encode())


def manager(core: FakeCore, sdk: FakeSDK | None = None, **options: Any) -> DHCoreMetricsManager:
    client = DHCoreClient(opener=core, sdk=sdk or FakeSDK())
    options.setdefault("wait_timeout_s", 0)
    return DHCoreMetricsManager(deployment=DEPLOYMENT, client=client, sleep=lambda s: None, **options)


def request(name: str, **kw: Any) -> MetricRequest:
    return MetricRequest.parse(name) if not kw else MetricRequest.parse({"name": name, **kw})


def test_cpu_and_memory_sum_the_containers_inside_the_window() -> None:
    points = [(t, 0.25) for t in range(1000, 1100, 15)]  # 1000 ... 1090
    core = FakeCore([[
        entry("server", "cpu", "seconds", points),
        entry("sidecar", "cpu", "seconds", [(t, 0.5) for t, _ in points]),
        entry("server", "memory", "bytes", [(t, 1e6) for t, _ in points]),
        entry("other", "cpu", "seconds", [(t, 9.0) for t, _ in points], run="another-run"),
    ]])
    m = manager(core)
    cpu, memory = m.collect(TimeWindow(1010, 1080), [request("cpu"), request("memory")])
    assert cpu.unit == "cores" and cpu.source == "dhcore" and cpu.status == "ok"
    assert [t for t, _ in cpu.points] == [1015, 1030, 1045, 1060, 1075]
    assert {v for _, v in cpu.points} == {0.75}  # summed; the other run is left out
    assert cpu.labels == {"summed": "2"}
    assert memory.labels == {"pod": "pod-1", "container": "server", "node": "rg4321a"}
    assert memory.unit == "bytes" and memory.clock_offset_s == 0.0
    assert core.requests[0].full_url == f"https://core.example/api/v1/-/test-deploy/resource_metrics/runs/{RUN}"
    assert core.requests[0].headers["Authorization"] == "Bearer old"


def test_the_window_moves_to_core_clock() -> None:
    import time

    now = int(time.time())
    # Core's clock is 60 s ahead: its points carry later timestamps.
    core = FakeCore([[entry("server", "cpu", "seconds", [(now + 60 + d, 0.5) for d in range(-90, 31, 15)])]],
                    server_ahead_s=60)
    # The window edges sit between Core points even with the header's 1 s resolution.
    cpu, = manager(core).collect(TimeWindow(now - 52, now - 8), [request("cpu")])
    assert cpu.clock_offset_s == pytest.approx(60, abs=1.5)
    # Points are reported in the driver's clock, inside the driver's window.
    assert all(now - 52 <= t <= now - 8 for t, _ in cpu.points) and len(cpu.points) == 3


def test_waits_for_a_point_after_the_window_end() -> None:
    early = [entry("server", "cpu", "seconds", [(1000, 0.1), (1015, 0.1)])]
    late = [entry("server", "cpu", "seconds", [(1000, 0.1), (1015, 0.1), (1030, 0.2), (1045, 0.2)])]
    sleeps: list[float] = []
    core = FakeCore([early, late])
    m = DHCoreMetricsManager(
        deployment=DEPLOYMENT, client=DHCoreClient(opener=core, sdk=FakeSDK()), wait_timeout_s=60,
        poll_interval_s=5, sleep=sleeps.append,
    )
    cpu, = m.collect(TimeWindow(1000, 1040), [request("cpu")])
    assert sleeps == [5] and len(core.requests) == 2
    assert [t for t, _ in cpu.points] == [1000, 1015, 1030] and cpu.reason is None


def test_a_late_source_is_reported_not_hidden() -> None:
    core = FakeCore([[entry("server", "cpu", "seconds", [(1000, 0.1), (1015, 0.1)])]])
    cpu, = manager(core).collect(TimeWindow(1000, 1100), [request("cpu")])
    assert cpu.status == "ok" and len(cpu.points) == 2
    assert "no point at or after the end of the window" in cpu.reason and "85s earlier" in cpu.reason


def test_an_empty_window_states_the_core_step() -> None:
    core = FakeCore([[entry("server", "cpu", "seconds", [(1000, 0.1), (1015, 0.1), (1030, 0.1)])]])
    cpu, = manager(core).collect(TimeWindow(1001, 1014), [request("cpu")])
    assert cpu.status == "empty" and "one point every 15s" in cpu.reason


def test_token_refreshed_once_on_401() -> None:
    sdk = FakeSDK()
    core = FakeCore([[entry("server", "cpu", "seconds", [(1000, 0.1), (1015, 0.1)])]], reject_old_token=True)
    cpu, = manager(core, sdk).collect(TimeWindow(1000, 1015), [request("cpu")])
    assert sdk.refreshes == 1 and cpu.status == "ok"
    assert [r.headers["Authorization"] for r in core.requests] == ["Bearer old", "Bearer new"]


def test_network_rates_summed_over_interfaces() -> None:
    # Core sends rate(...[2m]) of the network counters: already bytes/s, summed as they are.
    core = FakeCore([[
        entry(None, "eth0-receive", "bytes", [(1000, 100.0), (1015, 1500.0), (1030, 300.0)]),
        entry(None, "eth1-receive", "bytes", [(1000, 10.0), (1015, 0.0), (1030, 30.0)]),
        entry(None, "eth0-send", "bytes", [(1000, 2.0), (1015, 4.0), (1030, 2.0)]),
    ]])
    rx, tx = manager(core).collect(TimeWindow(1000, 1030), [request("network_rx"), request("network_tx")])
    assert rx.unit == "bytes/s" and rx.points == [(1000, 110.0), (1015, 1500.0), (1030, 330.0)]
    assert tx.points == [(1000, 2.0), (1015, 4.0), (1030, 2.0)]


def test_counter_rates_skip_resets() -> None:
    assert rates([(0, 100), (10, 300), (20, 50), (30, 150)]) == [(10, 20.0), (30, 10.0)]


def test_custom_core_series_only_when_addressed_to_dhcore() -> None:
    m = manager(FakeCore([[entry("server", "cpu-requested", "seconds", [(1000, 1.0), (1015, 1.0)])]]))
    asked = request("cpu_requested", query="cpu-requested", unit="cores", manager="dhcore")
    unaddressed = request("cpu_requested", query="cpu-requested", unit="cores")
    assert m.accepts(asked) and not m.accepts(unaddressed)
    assert m.accepts(request("cpu")) and not m.accepts(request("power"))
    series, = m.collect(TimeWindow(1000, 1015), [asked])
    assert series.labels["series"] == "cpu-requested" and series.points == [(1000, 1.0), (1015, 1.0)]
    missing, = m.collect(TimeWindow(1000, 1015), [request("x", query="nothing", unit="u", manager="dhcore")])
    assert missing.status == "empty" and "no series for 'nothing'" in missing.reason


def test_a_run_without_metrics_fails_each_metric_alone() -> None:
    collector = MetricsCollector([manager(FakeCore([[]]))], [request("cpu"), request("memory")])
    series = collector.collect(TimeWindow(1000, 1015))
    assert [s.status for s in series] == ["failed", "failed"] and "no resource metrics" in series[0].reason


def test_the_repository_fixture() -> None:
    entries = json.loads(FIXTURE.read_text(encoding="utf-8"))
    run = "949c8a888235496f875a1992bab1b32b"
    m = DHCoreMetricsManager(
        project="test-early-exit", run_id=run, client=DHCoreClient(opener=FakeCore([entries]), sdk=FakeSDK()),
        wait_timeout_s=0, sleep=lambda s: None,
    )
    cpu, memory = m.collect(TimeWindow(1791007803, 1791011643), [request("cpu"), request("memory")])
    assert cpu.unit == "cores" and len(cpu.points) == 5 and cpu.points[0][1] == pytest.approx(0.00010648192288012657)
    assert memory.unit == "bytes" and memory.points[0][1] == 1700163584.0


def test_created_by_name_from_a_deployment() -> None:
    m = create("metrics_manager", "dhcore", deployment=DEPLOYMENT, wait_timeout_s=5)
    assert (m.project, m.run_id, m.wait_timeout_s) == ("test-deploy", RUN, 5.0)
    with pytest.raises(ValueError, match="needs a project and a run"):
        create("metrics_manager", "dhcore", deployment=Deployment("x", "http", "m", Target("cpu"), "static"))
