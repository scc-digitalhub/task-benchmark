# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The ``digitalhub`` sink against a fake SDK, and ``Sinks`` from ``output.sinks``."""

from __future__ import annotations

import json
from typing import Any

import pytest
import yaml

from task_benchmark.core.evaluator import MetricValue
from task_benchmark.core.result import CaseResult, LatencyStats, RunResult, RuntimeMetric
from task_benchmark.core.spec import BenchmarkSpec, ComponentRef, SpecError
from task_benchmark.core.store import Sinks
from task_benchmark.impl.sink.digitalhub import DigitalHubSink, metric_key, scalar_metrics

MODEL = "store://bench/model/resnet18:abc"


class FakeEntity:
    def __init__(self, id: str) -> None:
        self.id = id
        self.key = f"store://bench/x/{id}"
        self.logged: list[tuple[dict, bool]] = []

    def log_metrics(self, metrics: dict, overwrite: bool = False) -> None:
        self.logged.append((metrics, overwrite))


class FakeSDK:
    def __init__(self, fail: str | None = None) -> None:
        self.fail = fail
        self.runs: dict[str, FakeEntity] = {}
        self.models: dict[str, FakeEntity] = {}
        self.artifacts: list[dict] = []

    def log_artifact(self, **kw: Any) -> FakeEntity:
        if self.fail == "artifact":
            raise RuntimeError("store down")
        with open(kw["source"], encoding="utf-8") as fh:
            kw["content"] = json.load(fh)
        self.artifacts.append(kw)
        return FakeEntity(kw["name"])

    def get_run(self, identifier: str, project: str | None = None) -> FakeEntity:
        if self.fail == "run":
            raise RuntimeError("no such run")
        return self.runs.setdefault(identifier, FakeEntity(identifier))

    def get_model(self, key: str) -> FakeEntity:
        return self.models.setdefault(key, FakeEntity(key))


def run_result() -> RunResult:
    def metric(name: str, labels: dict | None = None, status: str = "ok") -> RuntimeMetric:
        return RuntimeMetric(name, "cores", "service", "dhcore", status, labels or {}, 5, {"mean": 0.5, "max": 0.75})

    return RunResult(
        task="image-classification", requests=100, scored_samples=100,
        quality={"top1/accuracy": MetricValue(0.7, 100)},
        latency={"end_to_end": LatencyStats(100, 0.02, 0.019, 0.03, 0.04), "request": LatencyStats(100, 0.015)},
        time_per_unit={"value": 0.02, "unit": "s/image"}, throughput=50.0, work_rate={}, client_share=0.2,
        errors=[], error_rate=0.0, rounds=[], spread={},
        runtime_metrics=[metric("cpu"), metric("gpu_util", {"gpu": "0"}), metric("gpu_util", {"gpu": "1"}),
                         metric("memory", status="failed")],
    )


def case_result(status: str = "ok", provider: str = "digitalhub", source: str = MODEL) -> CaseResult:
    return CaseResult(
        campaign="cmp", case_id="c1", status=status,  # type: ignore[arg-type]
        case={"model": {"name": "resnet18", "source": source}, "target": {"profile": "rpi5"},
              "runtime": {"name": "tvm"}},
        deployment={"provider": provider, "handle": {"project": "bench", "run_id": "serve-1"}},
        lifecycle={"deploy_s": 42.0, "first_request_s": 0.3},
        run=run_result() if status == "ok" else None,
    )


def test_scalar_metrics_are_flat_and_url_safe() -> None:
    metrics = scalar_metrics(case_result())
    assert metrics["top1_accuracy"] == 0.7
    assert metrics["latency_end_to_end_p95_s"] == 0.03 and metrics["latency_request_mean_s"] == 0.015
    assert "latency_request_p95_s" not in metrics  # None is left out
    assert metrics["throughput_rps"] == 50.0 and metrics["time_per_unit_s"] == 0.02
    assert metrics["cpu_mean"] == 0.5 and metrics["cpu_max"] == 0.75
    assert not any(k.startswith(("gpu_util", "memory")) for k in metrics)  # several series, or failed
    assert metrics["deploy_s"] == 42.0 and metrics["first_request_s"] == 0.3


def test_first_request_from_the_run_without_lifecycle() -> None:
    # examples/run_spec.py builds the result without lifecycle timings.
    result = case_result()
    run = RunResult(**{**result.run.__dict__, "first_request_s": 0.8})
    bare = CaseResult(**{**result.__dict__, "lifecycle": {}, "run": run})
    metrics = scalar_metrics(bare)
    assert metrics["first_request_s"] == 0.8 and "deploy_s" not in metrics
    with_lifecycle = CaseResult(**{**result.__dict__, "run": run})
    assert scalar_metrics(with_lifecycle)["first_request_s"] == 0.3  # the lifecycle wins
    assert metric_key("top1/acc uracy") == "top1_acc_uracy"


def test_writes_artifact_serve_run_and_model() -> None:
    sdk = FakeSDK()
    sink = DigitalHubSink(sdk=sdk)
    sink.write(case_result())
    artifact, = sdk.artifacts
    assert artifact["project"] == "bench" and artifact["name"] == "benchmark-cmp-c1"
    assert "task-benchmark/case=c1" in artifact["labels"] and "task-benchmark/status=ok" in artifact["labels"]
    assert artifact["content"]["case_id"] == "c1"
    (run_metrics, overwrite), = sdk.runs["serve-1"].logged
    assert overwrite and run_metrics["throughput_rps"] == 50.0
    (model_metrics, _), = sdk.models[MODEL].logged
    assert model_metrics["rpi5.top1_accuracy"] == 0.7 and set(model_metrics) == {f"rpi5.{k}" for k in run_metrics}
    assert sink.last["run_metrics"].endswith("on run serve-1")


def test_a_failed_case_gets_only_its_artifact() -> None:
    sdk = FakeSDK()
    sink = DigitalHubSink(sdk=sdk)
    sink.write(case_result("failed"))
    assert len(sdk.artifacts) == 1 and "task-benchmark/status=failed" in sdk.artifacts[0]["labels"]
    assert not sdk.runs and not sdk.models
    assert sink.last["run_metrics"] == "skipped: status failed"


def test_each_channel_fails_alone() -> None:
    sdk = FakeSDK(fail="artifact")
    sink = DigitalHubSink(sdk=sdk)
    sink.write(case_result())
    assert sink.last["artifact"].startswith("failed: RuntimeError: store down")
    assert sdk.runs["serve-1"].logged and sdk.models[MODEL].logged
    sdk = FakeSDK(fail="run")
    sink = DigitalHubSink(sdk=sdk)
    sink.write(case_result())
    assert sink.last["run_metrics"].startswith("failed") and sdk.artifacts and sdk.models[MODEL].logged


def test_options_choose_run_project_and_channels() -> None:
    sdk = FakeSDK()
    job = FakeEntity("job-7")
    sink = DigitalHubSink(sdk=sdk, run=job, project="other", model_metrics=False,
                          artifact_name="{campaign}/{case_id}", model_key="{runtime}.{profile}.{name}")
    sink.write(case_result(provider="static", source="hf://microsoft/resnet-18"))
    assert job.logged and not sdk.runs and not sdk.models
    assert sdk.artifacts[0]["project"] == "other" and sdk.artifacts[0]["name"] == "cmp_c1"
    sink = DigitalHubSink(sdk=sdk, model_key="{runtime}.{profile}.{name}", run_metrics=False, artifact=False)
    sink.write(case_result())
    assert "tvm.rpi5.top1_accuracy" in sdk.models[MODEL].logged[0][0]


def test_a_result_without_project_writes_nothing() -> None:
    sdk = FakeSDK()
    sink = DigitalHubSink(sdk=sdk)
    result = case_result(provider="static", source="hf://x")
    result = CaseResult(**{**result.__dict__, "deployment": {"provider": "static", "handle": {}}})
    sink.write(result)
    assert not sdk.artifacts and sink.last == {"all": "skipped: no DigitalHub project for this result"}


def test_sinks_from_output_skip_file_and_never_raise(caplog: Any) -> None:
    sinks = Sinks(["file", ComponentRef("digitalhub", {"project": "bench", "sdk": FakeSDK(fail="artifact")})])
    assert len(sinks.sinks) == 1 and sinks
    assert not Sinks(["file"])

    class Broken:
        name = "broken"

        def write(self, result: Any) -> None:
            raise ValueError("boom")

    sinks.sinks.append(Broken())
    sinks.write(case_result())  # neither the failing channel nor the broken sink raises
    assert "Sink broken failed" in caplog.text


def test_sink_entries_in_the_spec() -> None:
    data = yaml.safe_load(open("examples/digitalhub/tvm_image_classification.yaml", encoding="utf-8"))

    def sinks(entries: Any) -> Any:
        return BenchmarkSpec.from_dict({**data, "output": {"dir": "results", "sinks": entries}}).output.sinks

    assert sinks(["digitalhub"]) == (ComponentRef("digitalhub"),)
    expected = (ComponentRef("digitalhub", {"project": "p", "artifact": False}),)
    assert sinks([{"name": "digitalhub", "project": "p", "artifact": False}]) == expected
    assert sinks([{"name": "digitalhub", "options": {"project": "p", "artifact": False}}]) == expected
    for entries, message in (
        (["digitalhb"], r"output.sinks\[0\]: unknown sink 'digitalhb'"),
        ([42], r"output.sinks\[0\]: a sink is a name or a mapping"),
        ([{"project": "p"}], r"output.sinks\[0\]: A component entry needs a name"),
    ):
        with pytest.raises(SpecError, match=message):
            sinks(entries)
    with pytest.raises(TypeError, match="projet"):
        DigitalHubSink(projet="p")  # type: ignore[call-arg]
