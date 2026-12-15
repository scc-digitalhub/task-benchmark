# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The ``digitalhub-tvm`` provisioner against a fake DigitalHub SDK.

The fake keeps functions, runs and models like Core does, so a second
provisioner (a new process) sees what the first one published.
"""

from __future__ import annotations

import io
import itertools
import sys
from collections.abc import Iterator
from concurrent import futures
from types import SimpleNamespace
from typing import Any

import grpc
import numpy as np
import pytest
from PIL import Image
from tritonclient.grpc import service_pb2, service_pb2_grpc

from task_benchmark.core.deployment import ModelRef, Target
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.provisioner import deployment_labels
from task_benchmark.core.registry import create
from task_benchmark.core.result import validate_document
from task_benchmark.core.runner import BenchmarkCase, DatasetSpec, ModelSpec, RuntimeSpec, run_case
from task_benchmark.impl.provisioner import digitalhub_common
from task_benchmark.impl.provisioner.digitalhub_common import decode_labels, rewrite_host

PROJECT = "test-deploy"
SOURCE = f"store://{PROJECT}/model/onnx/yolo26n-cls:abc"

# ----------------------------------------------------------------------
# Fake SDK
# ----------------------------------------------------------------------


class FakeRun:
    def __init__(self, platform: FakePlatform, function: FakeFunction, action: str, labels: list[str], spec: dict):
        self.platform = platform
        self.id = f"run{next(platform.ids)}"
        self.kind = f"tvm+{action}:run"
        self.action = action
        self.function = function
        self.spec = spec
        self.metadata = SimpleNamespace(labels=list(labels))
        self.outputs: dict[str, str] = {}
        self.status = SimpleNamespace(state="RUNNING", service=None, message=None, to_dict=lambda: {"outputs": self.outputs})
        self.stopped = False

    def wait(self, log_info: bool = True, timeout: float | None = None) -> FakeRun:
        fail = self.platform.fail.get(self.action)
        if fail:
            self.status.state, self.status.message = "ERROR", fail
            return self
        if self.action == "build":
            key = f"store://{PROJECT}/model/tvm-ir/{self.function.name}-ir:{self.id}"
            self.platform.models[key] = FakeModel(key, "tvm-ir")
            if self.platform.ir_output:
                self.outputs = {"ir_module": key}
            self.status.state = "COMPLETED"
        elif self.action == "compile":
            key = f"store://{PROJECT}/model/tvm-so/{self.function.name}-so:{self.id}"
            self.platform.models[key] = FakeModel(key, "tvm-so")
            if self.platform.so_where == "function":
                # Core records the compiled model on the function, keyed by the compile run.
                self.function.pending[self.id] = {"compiled_so": key, "target_architecture": self.spec.get("target_architecture")}
            elif self.platform.so_where == "output":
                self.outputs = {"compiled_so": key}
            self.status.state = "COMPLETED"
        else:
            self.status.service = {"url": self.platform.service_url.format(id=self.id)}
        return self

    def refresh(self) -> FakeRun:
        return self

    def stop(self) -> None:
        self.stopped = True
        self.status.state = "STOPPED"


class FakeFunction:
    def __init__(self, platform: FakePlatform, name: str, kind: str, model: str, format: str | None = None):
        self.platform = platform
        self.name = name
        self.kind = kind
        self.key = f"store://{PROJECT}/function/tvm/{name}:{next(platform.ids)}"
        self.spec = SimpleNamespace(model=model, format=format)
        self.status = SimpleNamespace(compiled_models={})
        self.pending: dict[str, dict] = {}  # what a refresh reads from Core
        self.refreshes = 0

    def refresh(self) -> FakeFunction:
        self.refreshes += 1
        self.status.compiled_models.update(self.pending)
        return self

    def run(self, action: str, wait: bool = False, log_info: bool = True, labels: list[str] | None = None, **spec):
        run = FakeRun(self.platform, self, action, labels or [], spec)
        self.platform.runs.append(run)
        return run


class FakeModel:
    def __init__(self, key: str, kind: str):
        self.key = key
        self.kind = kind
        self.metadata = SimpleNamespace(labels=[], updated=key)
        self.saved = 0

    def add_labels(self, values: list[str]) -> None:
        self.metadata.labels.extend(v for v in values if v not in self.metadata.labels)

    def save(self, update: bool = False) -> FakeModel:
        self.saved += 1
        return self


class FakePlatform:
    """What Core stores, shared by every provisioner of a test."""

    def __init__(self, service_url: str = "s-tvmserve-{id}.digitalhub:8080") -> None:
        self.ids = itertools.count(1)
        self.functions: dict[str, FakeFunction] = {}
        self.runs: list[FakeRun] = []
        self.models: dict[str, FakeModel] = {}
        self.fail: dict[str, str] = {}
        self.service_url = service_url
        self.ir_output = True  # the build run names its IR model
        self.so_where = "function"  # "function": status.compiled_models; "output": run output

    # The SDK functions the provisioner uses.
    def get_function(self, name: str, project: str) -> FakeFunction:
        assert project == PROJECT
        if name not in self.functions:
            raise LookupError(f"function {name} does not exist")
        return self.functions[name]

    def new_function(self, project: str, name: str, kind: str, **spec: Any) -> FakeFunction:
        assert project == PROJECT
        self.functions[name] = FakeFunction(self, name, kind, **spec)
        return self.functions[name]

    def list_models(self, project: str, kind: str, labels: list[str], versions: str) -> list[FakeModel]:
        return [m for m in self.models.values() if m.kind == kind and set(labels) <= set(m.metadata.labels)]

    def get_model(self, key: str) -> FakeModel:
        return self.models[key]

    def list_runs(self, project: str, kind: str) -> list[FakeRun]:
        return [r for r in self.runs if r.kind == kind]

    def actions(self) -> list[str]:
        return [r.action for r in self.runs]


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> FakePlatform:
    fake = FakePlatform()
    monkeypatch.setitem(sys.modules, "digitalhub", fake)
    return fake


def provisioner(**options: Any) -> Any:
    options.setdefault("project", PROJECT)
    options.setdefault("access", "direct")
    return create("provisioner", "digitalhub-tvm", **options)


MODEL = ModelRef(name="yolo26n-cls", source=SOURCE, task="image-classification", format="onnx")
PI = Target(profile="raspberrypi5", arch="arm64_pi5", resources={"cpu": "1", "mem": "512Mi"})
JETSON = Target(profile="jetson-orin", arch="arm64")

# ----------------------------------------------------------------------
# Preparation
# ----------------------------------------------------------------------


def test_prepare_builds_and_compiles_once_across_processes(platform: FakePlatform) -> None:
    first = provisioner(build={"resources": {"cpu": 1, "mem": "2Gi"}}, compile={"opt_level": 3})
    prepared = first.prepare(MODEL, PI)
    assert platform.actions() == ["build", "compile"]
    assert not prepared.reused and prepared.reference.startswith(f"store://{PROJECT}/model/tvm-so/")
    build, compile_run = platform.runs
    assert build.spec == {"resources": {"cpu": 1, "mem": "2Gi"}}
    assert compile_run.spec["ir_model_path"] == build.outputs["ir_module"]
    assert compile_run.spec["target_architecture"] == "arm64_pi5" and compile_run.spec["opt_level"] == 3
    assert compile_run.spec["tag"] == "arm64_pi5"
    assert decode_labels(build.metadata.labels) == {"task-benchmark/tool": "task-benchmark"}
    assert platform.functions["yolo26n-cls"].spec.model == SOURCE

    # A new process: nothing is built or compiled again.
    second = provisioner(build={"resources": {"cpu": 2}}, compile={"opt_level": 3})  # resources do not count
    again = second.prepare(MODEL, PI)
    assert again.reused and again.reference == prepared.reference
    assert platform.actions() == ["build", "compile"]

    # Another architecture compiles the same IR again; other compile settings too.
    second.prepare(MODEL, JETSON)
    assert platform.actions() == ["build", "compile", "compile"]
    provisioner(compile={"opt_level": 2}).prepare(MODEL, PI)
    assert platform.actions() == ["build", "compile", "compile", "compile"]
    assert len({r.spec["ir_model_path"] for r in platform.runs if r.action == "compile"}) == 1
    # Other build settings mean another IR.
    provisioner(build={"simplify": True}).prepare(MODEL, PI)
    assert platform.actions()[-2:] == ["build", "compile"]


def test_the_compiled_model_comes_from_the_function_status(platform: FakePlatform) -> None:
    p = provisioner()
    prepared = p.prepare(MODEL, PI)
    compile_run = platform.runs[-1]
    function = platform.functions["yolo26n-cls"]
    assert compile_run.outputs == {} and function.refreshes >= 1
    assert prepared.reference == function.status.compiled_models[compile_run.id]["compiled_so"]
    assert prepared.info["compile_run"] == compile_run.id


def test_a_build_without_an_ir_output_fails_before_compiling(platform: FakePlatform) -> None:
    platform.ir_output = False
    with pytest.raises(RuntimeError, match="published no 'ir_module' output"):
        provisioner().prepare(MODEL, PI)
    assert platform.actions() == ["build"]


def test_compile_gets_the_ir_of_the_build(platform: FakePlatform) -> None:
    provisioner().prepare(MODEL, PI)
    build, compile_run = platform.runs
    assert compile_run.spec["ir_model_path"] == build.outputs["ir_module"]


def test_the_run_output_is_a_fallback(platform: FakePlatform) -> None:
    platform.so_where = "output"
    prepared = provisioner().prepare(MODEL, PI)
    assert prepared.reference == platform.runs[-1].outputs["compiled_so"]


def test_a_compile_without_a_compiled_model_fails(platform: FakePlatform) -> None:
    platform.so_where = "nowhere"
    with pytest.raises(RuntimeError, match="compiled_models has no 'compiled_so'"):
        provisioner().prepare(MODEL, PI)


def test_per_architecture_compile_settings(platform: FakePlatform) -> None:
    p = provisioner(compile={"opt_level": 3, "by_arch": {"arm64": {"opt_level": 1, "target_num_cores": 6}}})
    p.prepare(MODEL, PI)
    p.prepare(MODEL, JETSON)
    pi_run, jetson_run = [r for r in platform.runs if r.action == "compile"]
    assert pi_run.spec["opt_level"] == 3 and "target_num_cores" not in pi_run.spec
    assert jetson_run.spec["opt_level"] == 1 and jetson_run.spec["target_num_cores"] == 6


def test_reuse_can_be_turned_off(platform: FakePlatform) -> None:
    provisioner().prepare(MODEL, PI)
    provisioner(reuse=False).prepare(MODEL, PI)
    assert platform.actions() == ["build", "compile", "build", "compile"]


def test_a_compiled_model_is_served_as_it_is(platform: FakePlatform) -> None:
    so = f"store://{PROJECT}/model/tvm-so/yolo-so:xyz"
    prepared = provisioner().prepare(ModelRef(name="yolo", source=so, task="image-classification"), PI)
    assert prepared.reference == so and prepared.reused and platform.runs == []


def test_failures_in_preparation(platform: FakePlatform) -> None:
    with pytest.raises(ValueError, match="give 'arch'"):
        provisioner().prepare(MODEL, Target(profile="cpu"))
    platform.fail["build"] = "unsupported operator"
    with pytest.raises(RuntimeError, match="tvm\\+build run .* ERROR: unsupported operator"):
        provisioner().prepare(MODEL, PI)
    assert platform.actions() == ["build"]


# ----------------------------------------------------------------------
# Deployment
# ----------------------------------------------------------------------


def test_deploy_serves_on_the_profile_and_stops_on_exit(platform: FakePlatform) -> None:
    p = provisioner(serve={"resources": {"cpu": "2", "disk": "1Gi"}, "replicas": 1})
    prepared = p.prepare(MODEL, PI)
    labels = deployment_labels("edge", "case1")
    with p.deploy(prepared, PI, labels=labels) as deployment:
        serve = platform.runs[-1]
        assert serve.action == "serve" and not serve.stopped
        assert serve.spec["profile"] == "raspberrypi5"
        assert serve.spec["served_name"] == "yolo26n-cls"
        assert serve.spec["so_model_path"] == prepared.reference
        assert serve.spec["resources"] == {"cpu": "1", "mem": "512Mi", "disk": "1Gi"}  # the target's win
        assert serve.spec["replicas"] == 1 and serve.spec["target_architecture"] == "arm64_pi5"
        assert decode_labels(serve.metadata.labels) == {"task-benchmark/tool": "task-benchmark", **labels}
        assert deployment.endpoint == f"http://s-tvmserve-{serve.id}.digitalhub:8080"
        assert deployment.protocol == "http" and deployment.model_name == "yolo26n-cls"
        assert deployment.provider == "digitalhub"
        assert deployment.handle["run_id"] == serve.id and deployment.handle["project"] == PROJECT
        assert deployment.handle["so_model"] == prepared.reference and deployment.handle["access"] == "direct"
    assert serve.stopped


def test_deploy_stops_the_service_on_an_error(platform: FakePlatform) -> None:
    p = provisioner()
    prepared = p.prepare(MODEL, PI)
    with pytest.raises(KeyError), p.deploy(prepared, PI, labels={}):
        raise KeyError("benchmark failed")
    assert platform.runs[-1].stopped


def test_a_failed_serve_run_is_reported(platform: FakePlatform) -> None:
    p = provisioner()
    prepared = p.prepare(MODEL, PI)
    platform.fail["serve"] = "no node with profile raspberrypi5"
    with pytest.raises(RuntimeError, match="no node with profile"), p.deploy(prepared, PI, labels={}):
        pass
    assert not platform.runs[-1].stopped  # it had already ended


def test_grpc_and_host_rewrite(platform: FakePlatform) -> None:
    p = provisioner(access="host-rewrite", domain="ipcei-testbed.internal", protocol="grpc", grpc_port=9000)
    prepared = p.prepare(MODEL, PI)
    with p.deploy(prepared, PI, labels={}) as deployment:
        run_id = platform.runs[-1].id
        assert deployment.endpoint == f"grpc://s-tvmserve-{run_id}.digitalhub.ipcei-testbed.internal:9000"
        assert deployment.protocol == "grpc" and deployment.handle["domain"] == "ipcei-testbed.internal"
    assert rewrite_host("svc.digitalhub", domain="lab.example", cluster_domain="digitalhub") == "svc.lab.example"
    with pytest.raises(ValueError, match="needs a 'domain'"):
        provisioner(access="host-rewrite")


def test_port_forward_with_dhcli(platform: FakePlatform, monkeypatch: pytest.MonkeyPatch) -> None:
    processes: list[Any] = []

    class Process:
        def __init__(self, command, **kwargs):
            self.command = command
            self.terminated = False
            processes.append(self)

        def poll(self):
            return 0 if self.terminated else None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    waited: list[tuple[str, int]] = []
    monkeypatch.setattr(digitalhub_common, "find_dhcli", lambda path=None: "dhcli")
    monkeypatch.setattr(digitalhub_common, "wait_for_port", lambda host, port, timeout, alive=None: waited.append((host, port)))
    # Popen is bound as the default argument of port_forward: pass the fake explicitly.
    original = digitalhub_common.port_forward

    def port_forward(*args, **kwargs):
        kwargs["popen"] = Process
        return original(*args, **kwargs)

    monkeypatch.setattr(digitalhub_common, "port_forward", port_forward)
    p = provisioner(access="port-forward", local_port=18080)
    prepared = p.prepare(MODEL, PI)
    with p.deploy(prepared, PI, labels={}) as deployment:
        run_id = platform.runs[-1].id
        assert deployment.endpoint == "http://localhost:18080"
        assert processes[0].command == ["dhcli", "port-forward", "-p", PROJECT, run_id, "-l", "18080"]
        assert not processes[0].terminated
    assert processes[0].terminated and platform.runs[-1].stopped
    assert waited == [("127.0.0.1", 18080)]


def test_port_forward_fails_with_the_dhcli_output(monkeypatch: pytest.MonkeyPatch) -> None:
    class Exited:
        def __init__(self, command, stdout, **kwargs):
            stdout.write("error: run not found\n")

        def poll(self):
            return 1

    monkeypatch.setattr(digitalhub_common, "find_dhcli", lambda path=None: "dhcli")
    with pytest.raises(RuntimeError, match="exited with code 1: error: run not found"):
        with digitalhub_common.port_forward(PROJECT, "run1", 18081, popen=Exited, timeout=1):
            pass


def test_sweep_stops_only_orphans_of_the_campaign(platform: FakePlatform) -> None:
    p = provisioner()
    prepared = p.prepare(MODEL, PI)
    function = platform.functions["yolo26n-cls"]
    orphan = function.run("serve", labels=[f"{k}={v}" for k, v in deployment_labels("edge", "old").items()])
    other = function.run("serve", labels=[f"{k}={v}" for k, v in deployment_labels("other", "x").items()])
    ended = function.run("serve", labels=[f"{k}={v}" for k, v in deployment_labels("edge", "done").items()])
    ended.status.state = "STOPPED"
    with p.deploy(prepared, PI, labels=deployment_labels("edge", "live")):
        live = platform.runs[-1]
        stopped = p.sweep("edge")
        assert [s["run_id"] for s in stopped] == [orphan.id]
        assert stopped[0]["task-benchmark/case"] == "old"
        assert not live.stopped and not other.stopped
    assert live.stopped


# ----------------------------------------------------------------------
# A whole case: TVM-like service over gRPC, tensor-level adapter
# ----------------------------------------------------------------------


class Classifier(service_pb2_grpc.GRPCInferenceServiceServicer):
    """A 1000-class model: class 0 for red images, class 1 for green ones."""

    def ModelReady(self, request, context):  # noqa: N802
        return service_pb2.ModelReadyResponse(ready=request.name == "yolo26n-cls")

    def ModelMetadata(self, request, context):  # noqa: N802
        tensor = service_pb2.ModelMetadataResponse.TensorMetadata
        return service_pb2.ModelMetadataResponse(
            name="yolo26n-cls",
            platform="tvm",
            inputs=[tensor(name="images", datatype="FP32", shape=[1, 3, 224, 224])],
            outputs=[tensor(name="output0", datatype="FP32", shape=[1, 1000])],
        )

    def ModelInfer(self, request, context):  # noqa: N802
        x = np.frombuffer(request.raw_input_contents[0], dtype="<f4").reshape(1, 3, 224, 224)
        scores = np.zeros((1, 1000), dtype=np.float32)
        scores[0, 0], scores[0, 1] = x[0, 0].mean(), x[0, 1].mean()
        out = service_pb2.ModelInferResponse.InferOutputTensor(name="output0", datatype="FP32", shape=[1, 1000])
        return service_pb2.ModelInferResponse(model_name="yolo26n-cls", outputs=[out], raw_output_contents=[scores.tobytes()])


@pytest.fixture
def classifier() -> Iterator[int]:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(Classifier(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield port
    finally:
        server.stop(None)


def test_run_case_on_a_tvm_service_over_grpc(monkeypatch: pytest.MonkeyPatch, tmp_path, classifier: int) -> None:
    platform = FakePlatform(service_url=f"127.0.0.1:{classifier}")
    monkeypatch.setitem(sys.modules, "digitalhub", platform)
    for folder, color in (("n01440764", (220, 30, 30)), ("n01443537", (30, 220, 30))):
        (tmp_path / folder).mkdir()
        for i in range(2):
            buffer = io.BytesIO()
            Image.new("RGB", (300, 200), color).save(buffer, format="PNG")
            (tmp_path / folder / f"{i}.png").write_bytes(buffer.getvalue())
    case = BenchmarkCase(
        campaign="edge",
        task="image-classification",
        parameters={"top_k": 5},
        model=ModelSpec(name="yolo26n-cls", source=SOURCE, format="onnx", adapter="imagenet-224"),
        runtime=RuntimeSpec(
            name="tvm", provisioner="digitalhub-tvm", options={"project": PROJECT, "access": "direct", "protocol": "grpc"}
        ),
        target=PI,
        dataset=DatasetSpec(
            loader="image-folder",
            source=str(tmp_path),
            options={"classes": {"n01440764": 0, "n01443537": 1}, "label_space": "imagenet-1k"},
        ),
        load=LoadConfig(warmup=1),
    )
    result = run_case(case, case.runtime.create_provisioner())
    assert result.status == "ok", result.reason
    assert result.run.quality["top1_accuracy"].value == 1.0
    assert result.run.adapter_level == "tensor"
    assert result.deployment["endpoint"] == f"grpc://127.0.0.1:{classifier}"
    assert result.deployment["handle"]["run_id"] == platform.runs[-1].id
    assert platform.actions() == ["build", "compile", "serve"] and platform.runs[-1].stopped
    validate_document(result.to_dict())
