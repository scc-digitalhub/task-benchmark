# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Case runner and lifecycle: teardown runs whatever fails (M3.7, M3.8)."""

from __future__ import annotations

import json
from typing import Any

import pytest

import fakes
from fakes import FakeProvisioner
from task_benchmark.core.deployment import Target
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.result import validate_document
from task_benchmark.core.runner import BenchmarkCase, ComponentRef, DatasetSpec, ModelSpec, RuntimeSpec, run_case


def _case(**dataset_options: Any) -> BenchmarkCase:
    return BenchmarkCase(
        campaign="test",
        task="image-classification",
        parameters={"top_k": 5},
        model=ModelSpec(name="m1", source="store://p/model/m1", format="onnx", adapter="fakes:FakeAdapter",
                        transport="fakes:FakeTransport"),
        runtime=RuntimeSpec(name="fake", provisioner="fakes:FakeProvisioner"),
        target=Target(profile="edge-a", arch="arm64"),
        dataset=DatasetSpec(loader="fakes:FakeLoader", source="fake", options={"n": 10, **dataset_options}),
        load=LoadConfig(warmup=1, min_requests_before_abort=3),
        evaluators=(ComponentRef("top-k"),),
    )


@pytest.fixture(autouse=True)
def _reset() -> None:
    fakes.reset()


def _events(kind: str) -> list[tuple]:
    return [e for e in fakes.EVENTS if e[0] == kind]


def test_successful_case() -> None:
    result = run_case(_case(), FakeProvisioner())
    assert result.status == "ok", result.reason
    assert result.run is not None and result.run.quality["top1_accuracy"].value == 1.0
    assert result.deployment is not None and result.deployment["handle"]["run_id"] == "run-m1-edge-a"
    assert {"dataset_prepare_s", "prepare_s", "deploy_s", "first_request_s", "total_s"} <= set(result.lifecycle)
    assert [m.name for m in result.run.runtime_metrics] == ["cpu", "memory"]  # provisioner default source
    deploy = _events("deploy")[0]
    assert deploy[4]["task-benchmark/case"] == result.case_id
    assert len(_events("teardown")) == 1 and _events("transport-closed")


def test_result_validates_against_the_schema() -> None:
    result = run_case(_case(), FakeProvisioner())
    validate_document(json.loads(result.to_json()))
    failed = run_case(_case(fail_prepare=True), FakeProvisioner())
    validate_document(json.loads(failed.to_json()))


def test_missing_dataset_fails_before_any_deployment() -> None:
    result = run_case(_case(fail_prepare=True), FakeProvisioner())
    assert result.status == "failed" and result.failed_phase == "dataset"
    assert "dataset missing" in (result.reason or "")
    assert not _events("prepare") and not _events("deploy")


@pytest.mark.parametrize(
    ("fail_in", "phase", "status"),
    [
        ("prepare", "prepare", "failed"),
        ("deploy", "deploy", "failed"),
        ("ready", "run:ready", "failed"),
        ("measure", "measure", "failed"),
        ("collect", None, "ok"),
    ],
)
def test_teardown_runs_whatever_phase_fails(fail_in: str, phase: str | None, status: str) -> None:
    result = run_case(_case(), FakeProvisioner(fail_in=fail_in))
    assert result.status == status, result.reason
    assert result.failed_phase == phase
    deployed = len(_events("deploy"))
    assert len(_events("teardown")) == deployed  # every started service was stopped
    if fail_in == "collect":
        statuses = {m.name: m.status for m in result.run.runtime_metrics}
        assert statuses == {"cpu": "failed", "memory": "failed"}


def test_exception_in_measurement_still_tears_down(monkeypatch: pytest.MonkeyPatch) -> None:
    from task_benchmark import benchmark_manager

    def explode(self: Any, *args: Any) -> None:
        raise RuntimeError("driver crashed")

    monkeypatch.setattr(benchmark_manager.BenchmarkManager, "_measure", explode)
    result = run_case(_case(), FakeProvisioner())
    assert result.status == "failed" and result.failed_phase == "run:measure"
    assert len(_events("teardown")) == 1


def test_case_identifier_is_stable_and_covers_the_case() -> None:
    case = _case()
    assert case.case_id == _case().case_id
    assert BenchmarkCase.from_dict(case.to_dict()).case_id == case.case_id
    other = BenchmarkCase.from_dict({**case.to_dict(), "parameters": {"top_k": 3}})
    assert other.case_id != case.case_id
    renamed = BenchmarkCase.from_dict({**case.to_dict(), "campaign": "another"})
    assert renamed.case_id == case.case_id  # the campaign is not part of the identity
    secret = BenchmarkCase.from_dict(
        {**case.to_dict(), "runtime": {"name": "fake", "provisioner": "fakes:FakeProvisioner", "options": {"token": "x"}}}
    )
    assert secret.case_id == case.case_id  # credentials cannot change a result
