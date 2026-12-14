# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Spec, matrix, plan, local orchestrator contract, store, reports and CLI (M4 parts)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

import fakes
from task_benchmark.cli import main as cli_main
from task_benchmark.core.executor import SubprocessExecutor
from task_benchmark.core.matrix import expand
from task_benchmark.core.plan import build_plan
from task_benchmark.core.report import write_reports
from task_benchmark.core.spec import BenchmarkSpec, SpecError
from task_benchmark.core.store import ResultStore
from task_benchmark.impl.orchestrator.local import LocalOrchestrator

ROOT = Path(__file__).resolve().parents[1]


def _spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "name": "contract",
        "task": "image-classification",
        "parameters": {"top_k": 5},
        "dataset": {"loader": "fakes:FakeLoader", "source": "fake", "n": 6},
        "models": [
            {"name": "m1", "source": "store://p/model/m1", "format": "onnx",
             "adapter": "fakes:FakeAdapter", "transport": "fakes:FakeTransport"},
            {"name": "m2", "source": "store://p/model/m2", "format": "onnx",
             "adapter": "fakes:FakeAdapter", "transport": "fakes:FakeTransport"},
        ],
        "targets": [{"profile": "edge-a", "arch": "arm64"}, {"profile": "edge-b", "arch": "arm64"}],
        "load": {"warmup": 1},
        "runtimes": {"fake": {"provisioner": "fakes:FakeProvisioner", "delay": 0.005}},
        "orchestrator": {"kind": "local", "max_parallel": 2},
    }
    spec.update(overrides)
    return spec


@pytest.fixture(autouse=True)
def _reset() -> None:
    fakes.reset()


# ----------------------------------------------------------------------
# Spec and matrix (M4.2, M4.3)
# ----------------------------------------------------------------------


def test_spec_errors_name_the_offending_field() -> None:
    bad = _spec()
    bad["models"][1]["adapter"] = "no-such-adapter"
    with pytest.raises(SpecError) as error:
        BenchmarkSpec.from_dict(bad)
    assert error.value.path == "models[1].adapter"
    with pytest.raises(SpecError, match="parameters"):
        BenchmarkSpec.from_dict(_spec(parameters={"thershold": 1}))
    with pytest.raises(SpecError) as error:
        BenchmarkSpec.from_dict(_spec(load={"pattern": "burst"}))
    assert error.value.path == "load"
    with pytest.raises(SpecError) as error:
        BenchmarkSpec.from_dict(_spec(orchestrator={"driver_profile": "edge-a"}))
    assert error.value.path == "orchestrator.driver_profile"


def test_matrix_product_and_stable_identifiers() -> None:
    spec = _spec(
        targets=[{"profile": p, "arch": "arm64"} for p in ("a", "b", "c")],
        runtimes={"r1": {"provisioner": "fakes:FakeProvisioner"}, "r2": {"provisioner": "fakes:FakeProvisioner", "x": 1}},
        load=[{"warmup": 1}, {"pattern": "concurrent", "concurrency": 4}],
    )
    cases = expand(BenchmarkSpec.from_dict(spec))
    assert len(cases) == 24
    assert [c.case_id for c in cases] == [c.case_id for c in expand(BenchmarkSpec.from_dict(spec))]
    changed = json.loads(json.dumps(spec))
    changed["models"][0]["adapter_options"] = {"mean": [0.5]}
    assert {c.case_id for c in expand(BenchmarkSpec.from_dict(changed))} != {c.case_id for c in cases}
    excluded = dict(spec, matrix={"exclude": [{"model": "m2", "runtime": "r2"}]})
    assert len(expand(BenchmarkSpec.from_dict(excluded))) == 18


def test_cluster_check_rejects_unknown_profiles() -> None:
    cluster = {"file": str(ROOT / "json" / "cluster.json"), "profiles": {"edge-a": "JetsonOrin"},
               "targets": {"arm64": "arm"}}
    with pytest.raises(SpecError, match="edge-b"):
        BenchmarkSpec.from_dict(_spec(cluster=cluster))
    cluster["profiles"]["edge-b"] = "RaspberryPi5"
    assert BenchmarkSpec.from_dict(_spec(cluster=cluster)).cluster


# ----------------------------------------------------------------------
# Orchestrator contract (M4.4)
# ----------------------------------------------------------------------


def _run(tmp_path: Path, spec: dict[str, Any], *, done: set[str] | None = None) -> tuple[ResultStore, list]:
    parsed = BenchmarkSpec.from_dict(spec)
    cases = expand(parsed)
    store = ResultStore(tmp_path, parsed.name)
    plan = build_plan(parsed.name, cases, done=done or set(), max_parallel=parsed.orchestrator.max_parallel)
    orchestrator = LocalOrchestrator(store=store, executor="inline")
    handle = orchestrator.submit(plan)
    assert orchestrator.wait(handle).done
    return store, list(orchestrator.collect(handle))


def test_local_orchestrator_honours_the_contract(tmp_path: Path) -> None:
    runtimes = {"fake": {"provisioner": "fakes:FakeProvisioner", "delay": 0.005, "fail_prepare_for": "m2"}}
    store, results = _run(tmp_path, _spec(runtimes=runtimes))
    # 1 and 6: each case once, every result readable
    assert len(results) == 4 and len({r.case_id for r in results}) == 4
    # 5: a failed preparation fails its cases only
    by_model = {(r.case["model"]["name"], r.case["target"]["profile"]): r.status for r in results}
    assert by_model == {("m1", "edge-a"): "ok", ("m1", "edge-b"): "ok", ("m2", "edge-a"): "failed", ("m2", "edge-b"): "failed"}
    # 3: one preparation per model, runtime and architecture before any case
    prepares = [e for e in fakes.EVENTS if e[0] == "prepare"]
    assert prepares[:2] == [("prepare", "m1", "arm64"), ("prepare", "m2", "arm64")]
    assert len(prepares) == 2 + 2  # then one lookup per case that runs


def test_cases_of_one_device_never_overlap(tmp_path: Path) -> None:
    spec = _spec(runtimes={"fake": {"provisioner": "fakes:FakeProvisioner", "delay": 0.01}},
                 orchestrator={"kind": "local", "max_parallel": 4})
    store, results = _run(tmp_path, spec)
    assert all(r.status == "ok" for r in results)
    spans: dict[str, list[tuple[float, float]]] = {}
    starts = {}
    for event in fakes.EVENTS:
        if event[0] == "deploy":
            starts[(event[1], event[2])] = event[3]
        elif event[0] == "teardown":
            spans.setdefault(event[2], []).append((starts[(event[1], event[2])], event[3]))
    for profile, intervals in spans.items():
        intervals.sort()
        assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), profile
    # different devices did run side by side
    assert max(r.driver["parallel_cases"] for r in results) == 2


def test_resume_skips_finished_cases(tmp_path: Path) -> None:
    store, first = _run(tmp_path, _spec())
    assert store.completed() == {r.case_id for r in first}
    fakes.reset()
    parsed = BenchmarkSpec.from_dict(_spec())
    plan = build_plan(parsed.name, expand(parsed), done=store.completed())
    assert not plan.cases and len(plan.skipped) == 4


def test_reports_produce_a_valid_model_json(tmp_path: Path) -> None:
    store, results = _run(tmp_path, _spec())
    paths = write_reports(results, store.reports_dir)
    names = {p.name for p in paths}
    assert names == {"results.csv", "model-m1.json", "model-m2.json", "comparison.md"}
    schema = json.loads((ROOT / "json" / "model_schema.json").read_text())
    document = json.loads((store.reports_dir / "model-m1.json").read_text())
    jsonschema.validate(document, schema)
    assert document["type"] == "ONNX" and len(document["testbed"]) == 2
    assert document["testbed"][0]["avgAccuracy"] == 1.0
    assert document["testbed"][0]["quality"]["name"] == "top1_accuracy"
    rows = (store.reports_dir / "results.csv").read_text().splitlines()
    assert len(rows) == 5 and rows[0].startswith("campaign,case_id,status")


# ----------------------------------------------------------------------
# Subprocess executor and command line (M4.7)
# ----------------------------------------------------------------------


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "tests"), str(ROOT), env.get("PYTHONPATH", "")])
    return env


def test_subprocess_executor_runs_a_case_in_a_fresh_process() -> None:
    case = expand(BenchmarkSpec.from_dict(_spec()))[0]
    result = SubprocessExecutor(env=_env(), timeout=120).run(case, driver={"orchestrator": "local"})
    assert result.status == "ok", result.reason
    assert result.case_id == case.case_id and result.run is not None
    assert result.driver["orchestrator"] == "local"


def test_subprocess_executor_reports_a_crashed_process() -> None:
    case = expand(BenchmarkSpec.from_dict(_spec()))[0]
    executor = SubprocessExecutor(python=sys.executable, env={**_env(), "PYTHONPATH": ""}, timeout=120)
    result = executor.run(case)
    assert result.status == "failed" and result.failed_phase in ("executor", "dataset", "provisioner")


def test_cli_run_resume_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(yaml.safe_dump(_spec(output={"dir": str(tmp_path / "results")})))
    assert cli_main(["run", str(spec_file), "--executor", "inline"]) == 0
    out = capsys.readouterr().out
    assert "4 to run" in out and "4 ok" in out
    assert cli_main(["run", str(spec_file), "--executor", "inline"]) == 0
    assert "0 to run, 4 already done" in capsys.readouterr().out
    assert cli_main(["cases", str(spec_file)]) == 0
    assert capsys.readouterr().out.count(" ok ") == 4
    assert cli_main(["cleanup", str(spec_file)]) == 0
    assert ("sweep", "contract") in fakes.EVENTS
    index = json.loads((tmp_path / "results" / "contract" / "campaign.json").read_text())
    assert index["handles"][0]["orchestrator"] == "local" and len(index["current"]) == 4
