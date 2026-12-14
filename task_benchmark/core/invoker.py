# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Invoker, model adapter and transport (design section 5.3)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Generic, Literal, TypeVar

import numpy as np

InputT = TypeVar("InputT")
PredT = TypeVar("PredT")


@dataclass(frozen=True)
class Invocation(Generic[PredT]):
    """The prediction of one execution and the time spent in each phase."""

    prediction: PredT
    timings: Mapping[str, float]  # seconds: preprocess, request, postprocess
    request_bytes: int | None = None
    response_bytes: int | None = None


@dataclass(frozen=True)
class TensorSpec:
    name: str
    datatype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    datatype: str
    required: bool = False
    default: Any = None


@dataclass(frozen=True)
class ModelMetadata:
    """What a served model declares: tensors and accepted request parameters."""

    name: str
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[TensorSpec, ...] = ()
    parameters: tuple[ParameterSpec, ...] | None = None
    platform: str = ""
    versions: tuple[str, ...] = ()


@dataclass(frozen=True)
class InferRequest:
    """Tensors and a parameter map for one request."""

    inputs: Mapping[str, np.ndarray]
    parameters: Mapping[str, Any] = field(default_factory=dict)


def array_nbytes(arrays: Mapping[str, np.ndarray]) -> int:
    """Payload size of a tensor map; ``BYTES`` elements count their length."""
    total = 0
    for array in arrays.values():
        if array.dtype == object:
            for item in array.ravel():
                if isinstance(item, (bytes, bytearray)):
                    total += len(item)
                elif isinstance(item, str):
                    total += len(item.encode("utf-8"))
        else:
            total += int(array.nbytes)
    return total


class Invoker(ABC, Generic[InputT, PredT]):
    """What the benchmark calls for one execution."""

    #: Adapter level, recorded in the result: "task", "tensor" or None.
    level: str | None = None

    def ready(self, timeout: float = 60.0) -> None:
        """Wait until the model answers. Nothing lazy happens in ``invoke``."""

    @abstractmethod
    def invoke(self, input: InputT) -> Invocation[PredT]: ...

    def close(self) -> None:
        """Release connections or models."""

    def __enter__(self) -> Invoker[InputT, PredT]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ModelAdapter(ABC, Generic[InputT, PredT]):
    """Model-specific conversion between sample input, request and prediction."""

    tasks: ClassVar[frozenset[str]] = frozenset()
    level: ClassVar[Literal["task", "tensor"]] = "tensor"

    def __init__(self, *, task: str, parameters: Mapping[str, Any] | None = None, **options: Any) -> None:
        self.task = task
        self.parameters = dict(parameters or {})
        self.options = dict(options)
        self.label_space: str | None = options.get("label_space")

    def bind(self, metadata: ModelMetadata) -> None:
        """Called once from ``ready``: check tensor names, shapes and parameters."""

    @abstractmethod
    def preprocess(self, input: InputT) -> InferRequest: ...

    @abstractmethod
    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> PredT: ...


class Transport(ABC):
    """Sends a request to a model and returns its output tensors."""

    #: Protocols of a Deployment this transport can talk to.
    protocols: ClassVar[frozenset[str]] = frozenset()

    @abstractmethod
    def ready(self, timeout: float) -> ModelMetadata:
        """Wait until the model answers and return its metadata."""

    @abstractmethod
    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]: ...

    def close(self) -> None:
        """Release the connection."""

    def __enter__(self) -> Transport:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ComposedInvoker(Invoker[InputT, PredT]):
    """The standard invoker: a model adapter plus a transport.

    The three phases are timed separately; ``request`` covers
    ``Transport.infer`` only.
    """

    def __init__(self, adapter: ModelAdapter[InputT, PredT], transport: Transport) -> None:
        self.adapter = adapter
        self.transport = transport
        self.metadata: ModelMetadata | None = None

    @property
    def tasks(self) -> frozenset[str]:
        return self.adapter.tasks

    @property
    def level(self) -> str:  # type: ignore[override]
        return self.adapter.level

    @property
    def label_space(self) -> str | None:
        return self.adapter.label_space

    def ready(self, timeout: float = 60.0) -> None:
        self.metadata = self.transport.ready(timeout)
        self.adapter.bind(self.metadata)

    def invoke(self, input: InputT) -> Invocation[PredT]:
        clock = time.perf_counter
        t0 = clock()
        request = self.adapter.preprocess(input)
        t1 = clock()
        outputs = self.transport.infer(request)
        t2 = clock()
        prediction = self.adapter.postprocess(outputs)
        t3 = clock()
        return Invocation(
            prediction=prediction,
            timings={"preprocess": t1 - t0, "request": t2 - t1, "postprocess": t3 - t2},
            request_bytes=array_nbytes(request.inputs),
            response_bytes=array_nbytes(outputs),
        )

    def close(self) -> None:
        self.transport.close()


def wait_until_ready(probe: Any, timeout: float, *, interval: float = 0.5, sleep: Any = time.sleep) -> Any:
    """Call ``probe`` until it returns without raising, or ``timeout`` expires."""
    deadline = time.monotonic() + timeout
    last_error: BaseException | None = None
    while True:
        try:
            return probe()
        except Exception as exc:  # noqa: BLE001 - any failure means not ready yet
            last_error = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Model not ready after {timeout:.1f}s: {last_error}") from last_error
        sleep(interval)


def metadata_parameter_names(metadata: ModelMetadata) -> Sequence[str] | None:
    if metadata.parameters is None:
        return None
    return [p.name for p in metadata.parameters]
