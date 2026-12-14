# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Task-level adapter, local and HTTP transports, local provisioner (M1.3, M2.4, M3.3)."""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from fakes import fake_task_inference_factory
from task_benchmark.core.deployment import Deployment, ModelRef, PreparedModel, Target
from task_benchmark.core.invoker import ComposedInvoker, InferRequest, ModelMetadata, ParameterSpec
from task_benchmark.core.metrics_manager import MetricRequest, TimeWindow
from task_benchmark.impl.invoker.local import LocalTaskInferenceTransport
from task_benchmark.impl.invoker.open_inference_http import OpenInferenceHttpTransport
from task_benchmark.impl.invoker.task_inference import TaskInferenceAdapter
from task_benchmark.impl.metrics_manager.local_process import LocalProcessMetricsManager
from task_benchmark.impl.provisioner.local import LocalProvisioner
from task_benchmark.impl.tasks.types import ImageInput

TARGET = Target(profile="local")


def _local_deployment() -> Deployment:
    task = fake_task_inference_factory(task="image-classification", model_name="fake")
    return Deployment(endpoint="local://fake", protocol="local", model_name="fake", target=TARGET,
                      provider="local", resource=task)


def test_task_level_adapter_round_trip_through_task_inference() -> None:
    adapter = TaskInferenceAdapter(task="image-classification", parameters={"top_k": 2}, label_space="imagenet-1k")
    invoker = ComposedInvoker(adapter, LocalTaskInferenceTransport(deployment=_local_deployment()))
    invoker.ready()
    assert invoker.level == "task" and invoker.label_space == "imagenet-1k"
    invocation = invoker.invoke(ImageInput(data=b"tench:image-bytes"))
    labels = invocation.prediction
    assert [(l.index, l.label) for l in labels] == [(0, "tench"), (1, "goldfish")]
    assert set(invocation.timings) == {"preprocess", "request", "postprocess"}
    assert invocation.request_bytes == len(b"tench:image-bytes")


def test_unresolved_label_keeps_an_empty_index() -> None:
    adapter = TaskInferenceAdapter(task="image-classification", parameters={"top_k": 1}, label_space="imagenet-1k")
    invoker = ComposedInvoker(adapter, LocalTaskInferenceTransport(deployment=_local_deployment()))
    invoker.ready()
    [label] = invoker.invoke(ImageInput(data=b"zebra crossing:x")).prediction
    assert label.index is None and label.label == "zebra crossing"


def test_adapter_rejects_parameters_the_model_does_not_accept() -> None:
    adapter = TaskInferenceAdapter(task="image-classification", parameters={"top_k": 5, "threshold": 0.1})
    metadata = ModelMetadata(name="m", parameters=(ParameterSpec("top_k", "int64"),))
    with pytest.raises(ValueError, match="threshold"):
        adapter.bind(metadata)


def test_adapter_request_carries_task_parameters() -> None:
    adapter = TaskInferenceAdapter(task="image-classification", parameters={"top_k": 3})
    request = adapter.preprocess(ImageInput(data=b"abc"))
    assert request.parameters == {"top_k": 3}
    assert request.inputs["image"].dtype == object and request.inputs["image"].shape == (1,)


def test_local_provisioner_loads_and_releases_the_task() -> None:
    provisioner = LocalProvisioner(factory="fakes:fake_task_inference_factory", device="cpu")
    model = ModelRef(name="m", source="org/model", task="image-classification")
    prepared = provisioner.prepare(model, TARGET)
    with provisioner.deploy(prepared, TARGET, labels={}) as deployment:
        assert deployment.protocol == "local" and deployment.resource is not None
        assert "resource" not in deployment.to_dict()
        manager = provisioner.metrics_manager(deployment)
        assert isinstance(manager, LocalProcessMetricsManager)


def test_local_process_metrics_sample_cpu_and_memory() -> None:
    manager = LocalProcessMetricsManager(interval_s=0.02)
    requests = [MetricRequest.parse("cpu"), MetricRequest.parse("memory")]
    manager.start(requests)
    start = time.time()
    sum(i * i for i in range(200_000))
    time.sleep(0.15)
    series = {s.name: s for s in manager.collect(TimeWindow(start, time.time()), requests)}
    manager.stop()
    assert series["memory"].status == "ok" and series["memory"].summary["avg"] > 1e6
    assert series["cpu"].status == "ok" and series["cpu"].unit == "cores"
    assert len(series["cpu"].points) >= 3


# ----------------------------------------------------------------------
# Open Inference over HTTP
# ----------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    connections: list[int] = []
    bodies: list[dict] = []

    def setup(self) -> None:
        super().setup()
        _Handler.connections.append(id(self.connection))

    def log_message(self, *args: object) -> None:
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.endswith("/ready"):
            self._send({"ready": True})
        else:
            self._send({"name": "resnet", "inputs": [{"name": "image", "datatype": "BYTES", "shape": [-1]}],
                        "outputs": [], "parameters": [{"name": "top_k", "datatype": "int64"}]})

    def do_POST(self) -> None:  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.bodies.append(request)
        image = base64.b64decode(request["inputs"][0]["data"][0]).decode()
        self._send({"model_name": "resnet", "outputs": [
            {"name": "label", "datatype": "BYTES", "shape": [1, 1], "data": [[image]]},
            {"name": "score", "datatype": "FP32", "shape": [1, 1], "data": [[0.75]]},
        ]})


@pytest.fixture()
def server() -> Iterator[str]:
    _Handler.connections.clear()
    _Handler.bodies.clear()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def test_http_transport_keeps_one_connection(server: str) -> None:
    deployment = Deployment(endpoint=server, protocol="http", model_name="resnet", target=TARGET, provider="static")
    transport = OpenInferenceHttpTransport(deployment=deployment, timeout=5)
    adapter = TaskInferenceAdapter(task="image-classification", parameters={"top_k": 1}, label_space="imagenet-1k")
    invoker = ComposedInvoker(adapter, transport)
    invoker.ready(timeout=5)
    predictions = [invoker.invoke(ImageInput(data=b"goldfish")).prediction for _ in range(10)]
    invoker.close()
    assert all(p[0].index == 1 and p[0].score == pytest.approx(0.75) for p in predictions)
    assert transport.connections_opened == 1
    assert len(set(_Handler.connections)) == 1
    assert _Handler.bodies[0]["parameters"] == {"top_k": 1}


def test_http_transport_sends_numeric_tensors(server: str) -> None:
    deployment = Deployment(endpoint=server, protocol="http", model_name="resnet", target=TARGET, provider="static")
    transport = OpenInferenceHttpTransport(deployment=deployment, timeout=5)
    with pytest.raises(Exception):
        transport.infer(InferRequest(inputs={"x": np.zeros((1, 3), dtype=np.float32)}))
    body = _Handler.bodies[-1]["inputs"][0]
    assert body["datatype"] == "FP32" and body["shape"] == [1, 3] and body["data"] == [0.0, 0.0, 0.0]
    transport.close()
