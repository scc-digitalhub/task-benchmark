# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The gRPC transport against an in-process Open Inference v2 gRPC server."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent import futures
from typing import Any

import grpc
import numpy as np
import pytest
from tritonclient.grpc import service_pb2, service_pb2_grpc

from task_benchmark.core.deployment import Deployment, Target
from task_benchmark.core.invoker import InferRequest
from task_benchmark.core.registry import create
from task_benchmark.impl.invoker.open_inference_grpc import (
    OpenInferenceGrpcError,
    decode_output,
    encode_tensor,
    parse_grpc_endpoint,
)


class Servicer(service_pb2_grpc.GRPCInferenceServiceServicer):
    """A model that echoes its input, sums it and reports the parameters it got.

    With ``typed`` the outputs come back as typed contents, not raw.
    """

    def __init__(self, *, typed: bool = False, ready_after: int = 0) -> None:
        self.typed = typed
        self.ready_calls = 0
        self.ready_after = ready_after
        self.requests: list[Any] = []
        self.metadata: list[Any] = []

    def ModelReady(self, request, context):  # noqa: N802 - gRPC method name
        self.ready_calls += 1
        return service_pb2.ModelReadyResponse(ready=self.ready_calls > self.ready_after)

    def ModelMetadata(self, request, context):  # noqa: N802
        if request.name != "echo":
            context.abort(grpc.StatusCode.NOT_FOUND, f"no model {request.name}")
        tensor = service_pb2.ModelMetadataResponse.TensorMetadata
        return service_pb2.ModelMetadataResponse(
            name="echo",
            platform="tvm",
            versions=["1"],
            inputs=[tensor(name="x", datatype="FP32", shape=[1, 3])],
            outputs=[tensor(name="y", datatype="FP32", shape=[-1, 3]), tensor(name="text", datatype="BYTES", shape=[1])],
        )

    def ModelInfer(self, request, context):  # noqa: N802
        self.requests.append(request)
        self.metadata.append(dict(context.invocation_metadata()))
        tensor = request.inputs[0]
        if request.raw_input_contents:
            x = np.frombuffer(request.raw_input_contents[0], dtype="<f4")
        else:
            x = np.asarray(tensor.contents.fp32_contents, dtype=np.float32)
        x = x.reshape(list(tensor.shape))
        params = {k: v.WhichOneof("parameter_choice") for k, v in request.parameters.items()}
        text = f"sum={x.sum():g} params={sorted(params.items())}".encode()
        out = service_pb2.ModelInferResponse.InferOutputTensor
        response = service_pb2.ModelInferResponse(model_name="echo", id=request.id)
        y = out(name="y", datatype="FP32", shape=list(x.shape))
        t = out(name="text", datatype="BYTES", shape=[1])
        if self.typed:
            y.contents.fp32_contents.extend(x.ravel().tolist())
            t.contents.bytes_contents.append(text)
            response.outputs.extend([y, t])
        else:
            response.outputs.extend([y, t])
            response.raw_output_contents.append(x.astype("<f4").tobytes())
            response.raw_output_contents.append(len(text).to_bytes(4, "little") + text)
        return response


@pytest.fixture
def server(request: pytest.FixtureRequest) -> Iterator[tuple[Servicer, int]]:
    servicer = Servicer(**getattr(request, "param", {}))
    grpc_server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    service_pb2_grpc.add_GRPCInferenceServiceServicer_to_server(servicer, grpc_server)
    port = grpc_server.add_insecure_port("127.0.0.1:0")
    grpc_server.start()
    try:
        yield servicer, port
    finally:
        grpc_server.stop(None)


def transport(port: int, model: str = "echo", **options: Any) -> Any:
    deployment = Deployment(
        endpoint=f"grpc://127.0.0.1:{port}", protocol="grpc", model_name=model, target=Target("local"), provider="static"
    )
    return create("transport", "open-inference-grpc", deployment=deployment, timeout=5.0, **options)


def test_endpoints() -> None:
    assert parse_grpc_endpoint("grpc://svc:8081") == ("svc:8081", False)
    assert parse_grpc_endpoint("grpcs://svc") == ("svc:443", True)
    assert parse_grpc_endpoint("svc.digitalhub:9000") == ("svc.digitalhub:9000", False)


def test_ready_waits_for_the_model_and_reads_integer_shapes(server: tuple[Servicer, int]) -> None:
    servicer, port = server
    servicer.ready_after = 2
    with transport(port) as t:
        metadata = t.ready(timeout=10)
    assert servicer.ready_calls == 3
    assert metadata.name == "echo" and metadata.platform == "tvm"
    assert metadata.inputs[0].shape == (1, 3) and metadata.outputs[0].shape == (-1, 3)
    assert metadata.parameters is None


def test_an_unknown_model_is_not_ready(server: tuple[Servicer, int]) -> None:
    _, port = server
    with transport(port, model="missing") as t, pytest.raises(TimeoutError, match="NOT_FOUND"):
        t.ready(timeout=0.5)


@pytest.mark.parametrize("server", [{}, {"typed": True}], indirect=True, ids=["raw-outputs", "typed-outputs"])
@pytest.mark.parametrize("raw", [True, False], ids=["raw-inputs", "typed-inputs"])
def test_infer_round_trip(server: tuple[Servicer, int], raw: bool) -> None:
    servicer, port = server
    x = np.array([[1.5, -2.0, 3.25]], dtype=np.float32)
    with transport(port, raw=raw, token="secret") as t:
        outputs = t.infer(InferRequest({"x": x}, {"top_k": 3, "language": "en", "flag": True, "skip": None}))
        t.infer(InferRequest({"x": x}))
        assert t.channels_opened == 1  # one channel for every request
    np.testing.assert_array_equal(outputs["y"], x)
    assert outputs["y"].dtype == np.float32
    assert outputs["text"].dtype == object and outputs["text"].shape == (1,)
    assert outputs["text"][0].startswith(b"sum=2.75")
    assert b"('flag', 'bool_param')" in outputs["text"][0] and b"skip" not in outputs["text"][0]
    assert b"('top_k', 'int64_param')" in outputs["text"][0]
    request = servicer.requests[0]
    assert bool(request.raw_input_contents) is raw
    assert servicer.metadata[0]["authorization"] == "Bearer secret"


def test_errors_carry_the_status_code(server: tuple[Servicer, int]) -> None:
    _, port = server
    with transport(port, model="missing") as t, pytest.raises(OpenInferenceGrpcError, match="NOT_FOUND"):
        t._call("ModelMetadata", service_pb2.ModelMetadataRequest(name="missing"))


def test_bytes_tensors_and_unsupported_parameters() -> None:
    texts = np.array([b"ab", "cé"], dtype=object)
    tensor, raw = encode_tensor("t", texts, raw=True)
    assert tensor.datatype == "BYTES" and list(tensor.shape) == [2]
    out = service_pb2.ModelInferResponse.InferOutputTensor(name="t", datatype="BYTES", shape=[2])
    assert list(decode_output(out, raw)) == [b"ab", "cé".encode()]
    with pytest.raises(ValueError, match="bool, int, float or str"):
        from task_benchmark.impl.invoker.open_inference_grpc import set_parameter

        set_parameter(service_pb2.ModelInferRequest().parameters, "bad", [1, 2])
