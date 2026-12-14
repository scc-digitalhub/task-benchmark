# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Fake components for tests, created by import path (``fakes:FakeLoader``).

``EVENTS`` records what the fakes did, so tests can check the lifecycle.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar

import numpy as np

from task_benchmark.core.data_loader import DataLoader, DatasetInfo, Sample
from task_benchmark.core.deployment import Deployment, ModelRef, PreparedModel, Target
from task_benchmark.core.invoker import InferRequest, Invocation, Invoker, ModelAdapter, ModelMetadata, Transport
from task_benchmark.core.labels import ScoredLabel
from task_benchmark.core.metrics_manager import (
    MetricRequest,
    MetricSeries,
    MetricsManager,
    TimeWindow,
    summarize,
)
from task_benchmark.core.provisioner import Provisioner

EVENTS: list[tuple[Any, ...]] = []
_LOCK = threading.Lock()


def record(*event: Any) -> None:
    with _LOCK:
        EVENTS.append(event)


def reset() -> None:
    with _LOCK:
        EVENTS.clear()


class FakeLoader(DataLoader[int, tuple]):
    """Samples ``s0``..``s<n-1>`` with input ``i`` and reference ``(i % classes,)``."""

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})

    def __init__(self, source: str, *, split=None, max_samples=None, seed=0, n: int = 10, classes: int = 5,
                 fail_prepare: bool = False, label_space: str | None = None, **options: Any) -> None:
        super().__init__(source, split=split, max_samples=max_samples, seed=seed, **options)
        self.n = min(n, max_samples) if max_samples else n
        self.classes = classes
        self.fail_prepare = fail_prepare
        self.label_space = label_space
        self.prepared = False

    def prepare(self) -> None:
        if self.fail_prepare:
            raise FileNotFoundError(f"dataset missing at {self.source}")
        self.prepared = True

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(id="fake", split=self.split, size=self.n, revision="r1", label_space=self.label_space,
                           seed=self.seed, max_samples=self.max_samples)

    def __iter__(self) -> Iterator[Sample[int, tuple]]:
        return iter([Sample(id=f"s{i}", input=i, reference=(i % self.classes,)) for i in range(self.n)])


class FakeService:
    """What a fake deployment serves: predicts the class of an input."""

    def __init__(self, *, delay: float = 0.0, fail_ids: Sequence[int] = (), dead: bool = False,
                 fail_ready: bool = False, classes: int = 5, wrong_every: int = 0) -> None:
        self.delay = delay
        self.fail_ids = set(fail_ids)
        self.dead = dead
        self.fail_ready = fail_ready
        self.classes = classes
        self.wrong_every = wrong_every
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def ready(self) -> None:
        if self.fail_ready:
            raise ConnectionError("service never became ready")

    def __call__(self, value: int) -> int:
        with self._lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.dead:
                raise ConnectionError("service is down")
            if value in self.fail_ids:
                raise ValueError(f"cannot process {value}")
            prediction = value % self.classes
            if self.wrong_every and value % self.wrong_every == 0:
                prediction = (prediction + 1) % self.classes
            return prediction
        finally:
            with self._lock:
                self.active -= 1


class FakeInvoker(Invoker[int, list]):
    """An invoker without adapter or transport, timed as the design says."""

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})
    level = "tensor"

    def __init__(self, service: FakeService | None = None, *, deployment: Deployment | None = None, **options: Any):
        self.service = service or (deployment.resource if deployment is not None else FakeService())
        self.ready_calls = 0
        self.closed = False

    def ready(self, timeout: float = 60.0) -> None:
        self.ready_calls += 1
        self.service.ready()

    def invoke(self, input: int) -> Invocation[list]:
        started = time.perf_counter()
        index = self.service(input)
        elapsed = time.perf_counter() - started
        return Invocation(prediction=[ScoredLabel(index=index, score=1.0)],
                          timings={"preprocess": 0.0, "request": elapsed, "postprocess": 0.0})

    def close(self) -> None:
        self.closed = True


class FakeAdapter(ModelAdapter[int, list]):
    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})
    level: ClassVar[str] = "tensor"  # type: ignore[assignment]

    def preprocess(self, input: int) -> InferRequest:
        return InferRequest(inputs={"x": np.asarray([input], dtype=np.int64)}, parameters=self.parameters)

    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> list:
        return [ScoredLabel(index=int(outputs["y"][0]), score=1.0)]


class FakeTransport(Transport):
    protocols: ClassVar[frozenset[str]] = frozenset({"local"})

    def __init__(self, *, deployment: Deployment, timeout: float | None = None, **options: Any) -> None:
        self.service: FakeService = deployment.resource

    def ready(self, timeout: float) -> ModelMetadata:
        self.service.ready()
        return ModelMetadata(name="fake")

    def infer(self, request: InferRequest) -> Mapping[str, np.ndarray]:
        return {"y": np.asarray([self.service(int(request.inputs["x"][0]))], dtype=np.int64)}

    def close(self) -> None:
        record("transport-closed")


class FakeMetricsManager(MetricsManager):
    name: ClassVar[str] = "fake"

    def __init__(self, *, deployment: Deployment | None = None, fail: bool = False, value: float = 1.0,
                 custom: bool = False, series_per_metric: int = 1, step: float = 0.01, **options: Any) -> None:
        self.fail = fail
        self.value = value
        self.custom = custom
        self.series_per_metric = series_per_metric
        self.step = step
        self.started = False
        self.stopped = False

    def supports(self, name: str) -> bool:
        return name in ("cpu", "memory", "power")

    def start(self, metrics: Sequence[MetricRequest]) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def collect(self, window: TimeWindow, metrics: Sequence[MetricRequest]) -> Sequence[MetricSeries]:
        if self.fail:
            raise PermissionError("401 Unauthorized")
        series = []
        for request in metrics:
            for position in range(self.series_per_metric):
                n = 4
                points = [(window.start + i * window.duration / (n - 1), self.value + position) for i in range(n)]
                series.append(MetricSeries(
                    name=request.name, unit=request.resolved_unit, scope=request.scope, source=self.name,
                    labels={"gpu": str(position)} if self.series_per_metric > 1 else {},
                    points=points, summary=summarize([v for _, v in points], request.summary),
                ))
        return series


class FakeProvisioner(Provisioner):
    """Fails in the phase named by ``fail_in``; records every lifecycle event."""

    name: ClassVar[str] = "fake"

    def __init__(self, *, fail_in: str | None = None, delay: float = 0.0, fail_ids: Sequence[int] = (),
                 wrong_every: int = 0, metrics_fail: bool = False, **options: Any) -> None:
        super().__init__(**options)
        self.fail_in = fail_in
        self.delay = delay
        self.fail_ids = fail_ids
        self.wrong_every = wrong_every
        self.metrics_fail = metrics_fail or fail_in == "collect"

    def prepare(self, model: ModelRef, target: Target) -> PreparedModel:
        record("prepare", model.name, target.arch)
        if self.fail_in == "prepare" or self.options.get("fail_prepare_for") == model.name:
            raise RuntimeError("compile failed")
        return PreparedModel(model=model, target=target, reference=model.source)

    @contextmanager
    def deploy(self, prepared: PreparedModel, target: Target, *, labels: Mapping[str, str]) -> Iterator[Deployment]:
        if self.fail_in == "deploy":
            record("deploy-failed", prepared.model.name, target.profile)
            raise RuntimeError("no capacity on the node")
        service = FakeService(delay=self.delay, fail_ids=self.fail_ids, dead=self.fail_in == "measure",
                              fail_ready=self.fail_in == "ready", wrong_every=self.wrong_every)
        record("deploy", prepared.model.name, target.profile, time.monotonic(), dict(labels))
        try:
            yield Deployment(endpoint="fake://", protocol="local", model_name=prepared.model.name, target=target,
                             provider="fake", handle={"run_id": f"run-{prepared.model.name}-{target.profile}"},
                             resource=service)
        finally:
            record("teardown", prepared.model.name, target.profile, time.monotonic())

    def metrics_manager(self, deployment: Deployment) -> MetricsManager | None:
        return FakeMetricsManager(deployment=deployment, fail=self.metrics_fail)

    def sweep(self, campaign: str) -> Sequence[Mapping[str, str]]:
        record("sweep", campaign)
        return []


def fake_task_inference_factory(*, task: str, model_name: str, **params: Any) -> Any:
    """A ``factory`` for the local provisioner: a task-inference task without a model."""
    from task_inference.tasks.vision.image_classification import (
        ClassificationResult,
        ImageClassificationInput,
        ImageClassificationOutput,
        ImageClassificationTask,
    )

    class Task(ImageClassificationTask):
        def process(self, inputs: ImageClassificationInput) -> ImageClassificationOutput:
            results = []
            for image in inputs.images:
                label = image.decode("ascii", errors="replace").split(":", 1)[0]
                ranked = [ClassificationResult(label=label, score=0.9), ClassificationResult(label="goldfish", score=0.05)]
                results.append(ranked[: inputs.top_k])
            return ImageClassificationOutput(results=results)

    record("factory", task, model_name, params)
    return Task()


#: Requests seen by the fake speech recognition task: (chunks, sample_rate, language, samples per chunk).
ASR_CALLS: list[tuple[int, int, str | None, list[int]]] = []


def fake_asr_factory(*, task: str, model_name: str, **params: Any) -> Any:
    """A ``factory`` for the local provisioner: a speech recognition task without a model.

    The first chunk of every request is transcribed as "hello world", later
    chunks as "again".
    """
    from task_inference.tasks.audio.speech_recognition import ASRInput, ASROutput, ASRTask

    class Task(ASRTask):
        def process(self, inputs: ASRInput) -> ASROutput:
            ASR_CALLS.append((len(inputs.audio), inputs.sample_rate, inputs.language, [len(a) // 4 for a in inputs.audio]))
            return ASROutput(texts=["hello world"] + ["again"] * (len(inputs.audio) - 1))

    record("factory", task, model_name, params)
    return Task()
