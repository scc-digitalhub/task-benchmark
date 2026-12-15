# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Open Inference Protocol v2 over gRPC (design section 5.3, roadmap M1.4).

The transport talks to the ``inference.GRPCInferenceService`` of the KServe
v2 protocol through the protobuf stubs shipped with ``tritonclient[grpc]``.
It builds the messages itself rather than use the Triton client, so that:

- tensors travel as ``raw_input_contents``, the binary form of the protocol;
- outputs are decoded from either raw or typed contents, whichever the server
  sends;
- model metadata is read as a message and normalised, with integer shapes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar
from urllib.parse import urlsplit

import numpy as np

from task_benchmark.core.deployment import Deployment
from task_benchmark.core.invoker import InferRequest, ModelMetadata, TensorSpec, Transport, wait_until_ready
from task_benchmark.impl.invoker.oip import datatype_of

try:
    import grpc
    from tritonclient.grpc import service_pb2, service_pb2_grpc
    from tritonclient.utils import deserialize_bytes_tensor, serialize_byte_tensor
except ImportError as exc:  # pragma: no cover - depends on the installed extras
    raise ImportError("The gRPC transport needs 'tritonclient[grpc]'") from exc

_NUMPY_OF = {
    "BOOL": np.bool_,
    "UINT8": np.uint8,
    "UINT16": np.uint16,
    "UINT32": np.uint32,
    "UINT64": np.uint64,
    "INT8": np.int8,
    "INT16": np.int16,
    "INT32": np.int32,
    "INT64": np.int64,
    "FP16": np.float16,
    "FP32": np.float32,
    "FP64": np.float64,
}

#: Field of ``InferTensorContents`` that holds each datatype; FP16 has none.
_CONTENTS_FIELD = {
    "BOOL": "bool_contents",
    "INT8": "int_contents",
    "INT16": "int_contents",
    "INT32": "int_contents",
    "INT64": "int64_contents",
    "UINT8": "uint_contents",
    "UINT16": "uint_contents",
    "UINT32": "uint_contents",
    "UINT64": "uint64_contents",
    "FP32": "fp32_contents",
    "FP64": "fp64_contents",
    "BYTES": "bytes_contents",
}


class OpenInferenceGrpcError(RuntimeError):
    def __init__(self, code: str, details: str) -> None:
        super().__init__(f"gRPC {code}: {details[:300]}")
        self.code = code


def parse_grpc_endpoint(endpoint: str) -> tuple[str, bool]:
    """``host:port`` and whether to use TLS, from ``grpc://``, ``grpcs://`` or a bare address."""
    if "://" not in endpoint:
        return endpoint.rstrip("/"), False
    parts = urlsplit(endpoint)
    if parts.scheme not in ("grpc", "grpcs", "http", "https") or not parts.hostname:
        raise ValueError(f"Not a gRPC endpoint: {endpoint}")
    port = parts.port or (443 if parts.scheme in ("grpcs", "https") else 80)
    return f"{parts.hostname}:{port}", parts.scheme in ("grpcs", "https")


def set_parameter(target: Any, name: str, value: Any) -> None:
    """One request parameter in an ``InferParameter`` map."""
    if isinstance(value, bool):
        target[name].bool_param = value
    elif isinstance(value, int):
        target[name].int64_param = value
    elif isinstance(value, float):
        target[name].double_param = value
    elif isinstance(value, str):
        target[name].string_param = value
    else:
        raise ValueError(
            f"Request parameter '{name}' has type {type(value).__name__}; "
            "Open Inference gRPC parameters are bool, int, float or str"
        )


def encode_tensor(name: str, array: np.ndarray, *, raw: bool) -> tuple[Any, bytes | None]:
    """An ``InferInputTensor`` and, in raw mode, its binary contents."""
    array = np.asarray(array)
    datatype = datatype_of(array)
    tensor = service_pb2.ModelInferRequest.InferInputTensor(name=name, datatype=datatype, shape=list(array.shape))
    if datatype == "BYTES":
        items = [item.encode("utf-8") if isinstance(item, str) else bytes(item) for item in array.ravel().tolist()]
        if raw:
            flat = np.empty(len(items), dtype=object)
            flat[:] = items
            serialized = serialize_byte_tensor(flat)
            return tensor, serialized.item() if serialized.size else b""
        tensor.contents.bytes_contents.extend(items)
        return tensor, None
    if raw:
        return tensor, np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")).tobytes()
    field = _CONTENTS_FIELD.get(datatype)
    if field is None:
        raise ValueError(f"{datatype} tensors can only be sent as raw contents")
    getattr(tensor.contents, field).extend(array.ravel().tolist())
    return tensor, None


def decode_output(output: Any, raw: bytes | None) -> np.ndarray:
    """One output tensor, from raw contents when present, else typed contents."""
    datatype = output.datatype
    shape = [int(d) for d in output.shape]
    if raw is not None:
        if datatype == "BYTES":
            values = deserialize_bytes_tensor(raw)
            array = np.empty(len(values), dtype=object)
            array[:] = [bytes(v) for v in values]
        else:
            array = np.frombuffer(raw, dtype=np.dtype(_NUMPY_OF[datatype]).newbyteorder("<")).astype(_NUMPY_OF[datatype])
    else:
        field = _CONTENTS_FIELD.get(datatype)
        if field is None:
            raise ValueError(f"Output '{output.name}' is {datatype} without raw contents")
        values = list(getattr(output.contents, field))
        if datatype == "BYTES":
            array = np.empty(len(values), dtype=object)
            array[:] = [bytes(v) for v in values]
        else:
            array = np.asarray(values, dtype=_NUMPY_OF[datatype])
    return array.reshape(shape) if shape else array


def decode_response(response: Any) -> dict[str, np.ndarray]:
    raw = list(response.raw_output_contents)
    if raw and len(raw) != len(response.outputs):
        raise ValueError(f"{len(response.outputs)} outputs but {len(raw)} raw contents in the response")
    return {
        output.name: decode_output(output, raw[i] if raw else None) for i, output in enumerate(response.outputs)
    }


def metadata_from_message(message: Any) -> ModelMetadata:
    def tensors(items: Sequence[Any]) -> tuple[TensorSpec, ...]:
        return tuple(TensorSpec(name=t.name, datatype=t.datatype, shape=tuple(int(d) for d in t.shape)) for t in items)

    return ModelMetadata(
        name=message.name,
        inputs=tensors(message.inputs),
        outputs=tensors(message.outputs),
        parameters=None,  # the gRPC metadata message does not list request parameters
        platform=message.platform,
        versions=tuple(message.versions),
    )


class OpenInferenceGrpcTransport(Transport):
    """Open Inference requests over one gRPC channel.

    Options: ``timeout`` in seconds for each call, ``token`` for a bearer
    authorization header, ``headers`` (gRPC metadata), ``raw`` (send tensors
    as ``raw_input_contents``; true by default, false sends typed contents),
    ``model_version`` and ``max_message_mb``.
    """

    protocols: ClassVar[frozenset[str]] = frozenset({"grpc"})

    def __init__(
        self,
        *,
        deployment: Deployment,
        timeout: float = 60.0,
        token: str | None = None,
        headers: Mapping[str, str] | None = None,
        raw: bool = True,
        model_version: str = "",
        max_message_mb: int = 256,
        **options: Any,
    ) -> None:
        self.target, self.tls = parse_grpc_endpoint(deployment.endpoint)
        self.model = deployment.model_name
        self.model_version = model_version
        self.timeout = float(timeout)
        self.raw = bool(raw)
        metadata = [(str(k).lower(), str(v)) for k, v in (headers or {}).items()]
        if token:
            metadata.append(("authorization", f"Bearer {token}"))
        self.metadata = tuple(metadata)
        size = int(max_message_mb) * 1024 * 1024
        self.channel_options = [("grpc.max_send_message_length", size), ("grpc.max_receive_message_length", size)]
        self.channels_opened = 0
        self._channel: Any = None
        self._stub: Any = None

    def _client(self) -> Any:
        if self._stub is None:
            if self.tls:
                self._channel = grpc.secure_channel(self.target, grpc.ssl_channel_credentials(), self.channel_options)
            else:
                self._channel = grpc.insecure_channel(self.target, self.channel_options)
            self._stub = service_pb2_grpc.GRPCInferenceServiceStub(self._channel)
            self.channels_opened += 1
        return self._stub

    def _call(self, method: str, request: Any, timeout: float | None = None) -> Any:
        try:
            return getattr(self._client(), method)(
                request, timeout=timeout or self.timeout, metadata=self.metadata or None
            )
        except grpc.RpcError as exc:
            code = exc.code().name if hasattr(exc, "code") and exc.code() else "UNKNOWN"
            details = exc.details() if hasattr(exc, "details") else str(exc)
            raise OpenInferenceGrpcError(code, details or "") from exc

    # ------------------------------------------------------------------

    def ready(self, timeout: float) -> ModelMetadata:
        def probe() -> ModelMetadata:
            answer = self._call(
                "ModelReady",
                service_pb2.ModelReadyRequest(name=self.model, version=self.model_version),
                timeout=min(self.timeout, 5.0),
            )
            if not answer.ready:
                raise OpenInferenceGrpcError("UNAVAILABLE", f"model '{self.model}' is not ready")
            return metadata_from_message(
                self._call(
                    "ModelMetadata", service_pb2.ModelMetadataRequest(name=self.model, version=self.model_version)
                )
            )

        return wait_until_ready(probe, timeout)

    def build_request(self, request: InferRequest) -> Any:
        message = service_pb2.ModelInferRequest(model_name=self.model, model_version=self.model_version)
        for name, array in request.inputs.items():
            tensor, content = encode_tensor(name, array, raw=self.raw)
            message.inputs.append(tensor)
            if content is not None:
                message.raw_input_contents.append(content)
        for name, value in request.parameters.items():
            if value is not None:
                set_parameter(message.parameters, name, value)
        return message

    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]:
        return decode_response(self._call("ModelInfer", self.build_request(request)))

    def close(self) -> None:
        if self._channel is not None:
            self._channel.close()
        self._channel = None
        self._stub = None
