# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Benchmark cases and the case runner (design section 6.3).

A case is one model, served by one runtime, on one target, with one dataset
and one load setting. ``run_case`` prepares the dataset and the model before
anything is deployed, deploys, builds the invoker and the metrics managers
from the ``Deployment``, runs the benchmark and tears down. It always returns
a :class:`CaseResult` and never raises for a failed case.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import socket
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from task_benchmark.core import registry
from task_benchmark.core.data_loader import DataLoader, DatasetInfo
from task_benchmark.core.deployment import Deployment, ModelRef, Target
from task_benchmark.core.evaluator import Evaluator
from task_benchmark.core.invoker import ComposedInvoker, Invoker
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.metrics_manager import MetricRequest, MetricsManager
from task_benchmark.core.provisioner import Provisioner, deployment_labels
from task_benchmark.core.result import CaseResult, RunResult, json_safe
from task_benchmark.core.task import Task, get_task

logger = logging.getLogger(__name__)

#: Option keys left out of a case identifier: they cannot change a result.
SECRET_KEYS = frozenset({"credentials", "token", "password", "secret", "secrets", "api_key", "auth", "headers"})

DEFAULT_METRICS = ("cpu", "memory")


class CaseSkipped(Exception):
    """Raised by a component when a case cannot run on its target."""


# ----------------------------------------------------------------------
# Resolved case
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentRef:
    """A component named in a spec, with its constructor options."""

    name: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name}
        if self.options:
            data["options"] = dict(self.options)
        return data

    @classmethod
    def parse(cls, entry: str | Mapping[str, Any] | ComponentRef) -> ComponentRef:
        if isinstance(entry, ComponentRef):
            return entry
        if isinstance(entry, str):
            return cls(entry)
        data = dict(entry)
        name = data.pop("name", None) or data.pop("kind", None)
        if not isinstance(name, str):
            raise ValueError("A component entry needs a name")
        options = dict(data.pop("options", {}) or {})
        options.update(data)
        return cls(name, options)


@dataclass(frozen=True)
class DatasetSpec:
    loader: str
    source: str
    split: str | None = None
    max_samples: int | None = None
    seed: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"loader": self.loader, "source": self.source, "seed": self.seed}
        if self.split is not None:
            data["split"] = self.split
        if self.max_samples is not None:
            data["max_samples"] = self.max_samples
        if self.options:
            data["options"] = dict(self.options)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetSpec:
        data = dict(data)
        options = dict(data.pop("options", {}) or {})
        known = {k: data.pop(k) for k in ("loader", "source", "split", "max_samples", "seed") if k in data}
        options.update(data)
        return cls(options=options, **known)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    source: str
    format: str | None = None
    adapter: str | None = None
    adapter_options: Mapping[str, Any] = field(default_factory=dict)
    transport: str | None = None
    transport_options: Mapping[str, Any] = field(default_factory=dict)
    invoker: str | None = None
    invoker_options: Mapping[str, Any] = field(default_factory=dict)
    served_name: str | None = None

    def __post_init__(self) -> None:
        if (self.adapter is None) == (self.invoker is None):
            raise ValueError(f"Model '{self.name}' needs either an adapter or an invoker")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "source": self.source}
        for key in ("format", "adapter", "transport", "invoker", "served_name"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        for key in ("adapter_options", "transport_options", "invoker_options"):
            value = getattr(self, key)
            if value:
                data[key] = dict(value)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        return cls(**{k: v for k, v in data.items() if k != "runtimes"})


@dataclass(frozen=True)
class RuntimeSpec:
    """A named way to serve a model: a provisioner and its settings."""

    name: str
    provisioner: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"name": self.name, "provisioner": self.provisioner}
        if self.options:
            data["options"] = dict(self.options)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RuntimeSpec:
        return cls(name=data["name"], provisioner=data["provisioner"], options=data.get("options", {}))

    def create_provisioner(self) -> Provisioner:
        return registry.create("provisioner", self.provisioner, **dict(self.options))


@dataclass(frozen=True)
class BenchmarkCase:
    """A fully resolved case: defaults filled in, components named with options."""

    campaign: str
    task: str
    parameters: Mapping[str, Any]
    model: ModelSpec
    runtime: RuntimeSpec
    target: Target
    dataset: DatasetSpec
    load: LoadConfig = LoadConfig()
    evaluators: tuple[ComponentRef, ...] = ()
    metrics: tuple[MetricRequest, ...] = ()
    metrics_managers: tuple[ComponentRef, ...] = ()

    def identity(self) -> dict[str, Any]:
        """Everything that can change a result; the input of the identifier."""
        data = self.to_dict()
        data.pop("campaign")
        return _without_secrets(data)

    @property
    def case_id(self) -> str:
        canonical = json.dumps(json_safe(self.identity()), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def model_ref(self) -> ModelRef:
        """The model as given to ``Provisioner.prepare`` and ``deploy``."""
        return ModelRef(
            name=self.model.name,
            source=self.model.source,
            task=self.task,
            format=self.model.format,
            options={"served_name": self.model.served_name} if self.model.served_name else {},
        )

    @property
    def device_key(self) -> str:
        """Cases with the same key must not overlap: one profile is one device."""
        return self.target.profile

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign": self.campaign,
            "task": self.task,
            "parameters": dict(self.parameters),
            "model": self.model.to_dict(),
            "runtime": self.runtime.to_dict(),
            "target": self.target.to_dict(),
            "dataset": self.dataset.to_dict(),
            "load": self.load.to_dict(),
            "evaluators": [e.to_dict() for e in self.evaluators],
            "metrics": [m.to_dict() for m in self.metrics],
            "metrics_managers": [m.to_dict() for m in self.metrics_managers],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkCase:
        return cls(
            campaign=data["campaign"],
            task=data["task"],
            parameters=dict(data.get("parameters", {})),
            model=ModelSpec.from_dict(data["model"]),
            runtime=RuntimeSpec.from_dict(data["runtime"]),
            target=Target.from_dict(data["target"]),
            dataset=DatasetSpec.from_dict(data["dataset"]),
            load=LoadConfig.from_dict(data.get("load")),
            evaluators=tuple(ComponentRef.parse(e) for e in data.get("evaluators", ())),
            metrics=tuple(MetricRequest.parse(m) for m in data.get("metrics", ())),
            metrics_managers=tuple(ComponentRef.parse(m) for m in data.get("metrics_managers", ())),
        )


def _without_secrets(value: Any) -> Any:
    """Drop credentials; an empty mapping counts as absent."""
    if isinstance(value, Mapping):
        cleaned = {k: _without_secrets(v) for k, v in value.items() if str(k).lower() not in SECRET_KEYS}
        return {k: v for k, v in cleaned.items() if v != {}}
    if isinstance(value, (list, tuple)):
        return [_without_secrets(v) for v in value]
    return value


# ----------------------------------------------------------------------
# Building components
# ----------------------------------------------------------------------


def create_loader(case: BenchmarkCase, task: Task) -> DataLoader:
    spec = case.dataset
    return registry.create(
        "data_loader",
        spec.loader,
        for_task=task.name,
        source=spec.source,
        split=spec.split,
        max_samples=spec.max_samples,
        seed=spec.seed,
        **dict(spec.options),
    )


def create_evaluators(
    case: BenchmarkCase, task: Task, parameters: Mapping[str, Any], dataset: DatasetInfo
) -> list[Evaluator]:
    refs = case.evaluators or tuple(ComponentRef(name) for name in task.default_evaluators)
    return [
        registry.create(
            "evaluator", ref.name, for_task=task.name, dataset=dataset, parameters=parameters, **dict(ref.options)
        )
        for ref in refs
    ]


def create_invoker(
    case: BenchmarkCase, task: Task, parameters: Mapping[str, Any], deployment: Deployment, dataset: DatasetInfo
) -> Invoker:
    """The invoker of a case, created with the deployment (design section 6.3)."""
    model = case.model
    if model.invoker is not None:
        return registry.create(
            "invoker",
            model.invoker,
            for_task=task.name,
            deployment=deployment,
            task=task.name,
            parameters=parameters,
            **dict(model.invoker_options),
        )
    adapter_options = dict(model.adapter_options)
    if dataset.label_space is not None:
        adapter_options.setdefault("label_space", dataset.label_space)
    adapter = registry.create(
        "model_adapter", model.adapter or "", for_task=task.name, task=task.name, parameters=parameters, **adapter_options
    )
    transport_name = model.transport or registry.DEFAULT_TRANSPORTS.get(deployment.protocol)
    if transport_name is None:
        raise ValueError(f"No default transport for protocol '{deployment.protocol}'; name one in the model entry")
    transport_options = dict(model.transport_options)
    transport_options.setdefault("timeout", case.load.request_timeout_s)
    transport = registry.create("transport", transport_name, deployment=deployment, **transport_options)
    return ComposedInvoker(adapter, transport)


def create_metrics_managers(
    case: BenchmarkCase, provisioner: Provisioner, deployment: Deployment
) -> list[MetricsManager]:
    managers: list[MetricsManager] = [
        registry.create("metrics_manager", ref.name, deployment=deployment, **dict(ref.options))
        for ref in case.metrics_managers
    ]
    default = provisioner.metrics_manager(deployment)
    if default is not None:
        managers.append(default)
    return managers


# ----------------------------------------------------------------------
# Case runner
# ----------------------------------------------------------------------


def environment() -> dict[str, Any]:
    from task_benchmark import __version__

    return {
        "task_benchmark": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    }


def run_case(
    case: BenchmarkCase,
    provisioner: Provisioner,
    *,
    driver: Mapping[str, Any] | None = None,
    keep_series: bool = False,
) -> CaseResult:
    """Run one case and return its result, with status ``ok``, ``failed`` or ``skipped``."""
    case_id = case.case_id
    env = environment()
    lifecycle: dict[str, float] = {}
    driver_info = {"location": "external", "orchestrator": None, "node": socket.gethostname(), "parallel_cases": 1}
    driver_info.update(driver or {})
    phase = "dataset"
    dataset_info: DatasetInfo | None = None
    deployment_info: dict[str, Any] | None = None
    run: RunResult | None = None
    status = "ok"
    reason: str | None = None
    failed_phase: str | None = None
    started = time.perf_counter()

    try:
        task = get_task(case.task)
        parameters = task.resolve_parameters(case.parameters)

        # 1. Dataset first: a dataset problem is found before anything is deployed.
        loader = create_loader(case, task)
        t0 = time.perf_counter()
        loader.prepare()
        lifecycle["dataset_prepare_s"] = time.perf_counter() - t0
        dataset_info = loader.info
        evaluators = create_evaluators(case, task, parameters, dataset_info)

        # 2. Model preparation for the target.
        phase = "prepare"
        model_ref = case.model_ref()
        t0 = time.perf_counter()
        prepared = provisioner.prepare(model_ref, case.target)
        lifecycle["prepare_s"] = time.perf_counter() - t0

        # 3. Deploy; the context manager stops the service on every exit.
        phase = "deploy"
        t0 = time.perf_counter()
        with provisioner.deploy(prepared, case.target, labels=deployment_labels(case.campaign, case_id)) as deployment:
            lifecycle["deploy_s"] = time.perf_counter() - t0
            deployment_info = deployment.to_dict()

            # 4. The first moment an endpoint exists.
            phase = "build"
            invoker = create_invoker(case, task, parameters, deployment, dataset_info)
            try:
                managers = create_metrics_managers(case, provisioner, deployment)
                metrics = case.metrics or (
                    tuple(MetricRequest.parse(name) for name in DEFAULT_METRICS) if managers else ()
                )
                from task_benchmark.benchmark_manager import BenchmarkManager

                manager = BenchmarkManager(
                    task,
                    loader,
                    invoker,
                    evaluators,
                    metrics_managers=managers,
                    metrics=metrics,
                    load=case.load,
                    keep_series=keep_series,
                )
                # 5. Run the benchmark.
                phase = "run"
                run = manager.run()
            finally:
                invoker.close()
            phase = "teardown"
        if run is not None:
            if run.first_request_s is not None:
                lifecycle["first_request_s"] = run.first_request_s
            if run.aborted:
                status, failed_phase, reason = "failed", "measure", run.abort_reason
    except CaseSkipped as exc:
        status, failed_phase, reason = "skipped", phase, str(exc) or type(exc).__name__
    except Exception as exc:  # noqa: BLE001 - a failed case is data
        cause_phase = getattr(exc, "phase", None)
        failed_phase = f"run:{cause_phase}" if phase == "run" and cause_phase else phase
        status, reason = "failed", f"{type(exc).__name__}: {exc}"
        logger.warning("Case %s failed in phase %s: %s", case_id, failed_phase, reason)
    lifecycle["total_s"] = time.perf_counter() - started

    return CaseResult(
        campaign=case.campaign,
        case_id=case_id,
        status=status,  # type: ignore[arg-type]
        reason=reason,
        failed_phase=failed_phase,
        case=case.to_dict(),
        dataset=dataset_info.to_dict() if dataset_info is not None else None,
        deployment=deployment_info,
        driver=driver_info,
        lifecycle=lifecycle,
        run=run,
        environment=env,
    )


def failed_result(
    case: BenchmarkCase,
    phase: str,
    reason: str,
    *,
    driver: Mapping[str, Any] | None = None,
    status: str = "failed",
) -> CaseResult:
    """A result for a case that failed before or outside ``run_case``."""
    return CaseResult(
        campaign=case.campaign,
        case_id=case.case_id,
        status=status,  # type: ignore[arg-type]
        reason=reason,
        failed_phase=phase,
        case=case.to_dict(),
        driver=dict(driver or {}),
        environment=environment(),
    )
