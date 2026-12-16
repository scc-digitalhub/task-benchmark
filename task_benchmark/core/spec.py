# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The declarative description of a campaign (design section 7.1).

The spec is validated before anything is deployed; errors name the path of
the offending field, such as ``models[1].adapter``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from task_benchmark.core import registry
from task_benchmark.core.deployment import Target
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.metrics_manager import MetricRequest
from task_benchmark.core.runner import ComponentRef, DatasetSpec, ModelSpec, RuntimeSpec


class SpecError(ValueError):
    """An invalid spec; ``path`` names the offending field."""

    def __init__(self, path: str, message: str) -> None:
        super().__init__(f"{path}: {message}" if path else message)
        self.path = path


_TOP_LEVEL = {
    "name", "task", "parameters", "dataset", "models", "targets", "load", "evaluators", "metrics",
    "runtimes", "orchestrator", "cluster", "matrix", "output",
}
_MODEL_KEYS = {
    "name", "source", "format", "adapter", "adapter_options", "transport", "transport_options",
    "invoker", "invoker_options", "served_name", "runtimes",
}


@dataclass(frozen=True)
class ModelEntry:
    spec: ModelSpec
    runtimes: tuple[str, ...] = ()  # empty: every runtime of the spec


@dataclass(frozen=True)
class OrchestratorSpec:
    kind: str = "local"
    max_parallel: int = 1
    driver_profile: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OutputSpec:
    dir: str = "results"
    sinks: tuple[ComponentRef, ...] = ()
    keep_series: bool = False


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    task: str
    dataset: DatasetSpec
    models: tuple[ModelEntry, ...]
    targets: tuple[Target, ...]
    runtimes: Mapping[str, RuntimeSpec]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    load: tuple[LoadConfig, ...] = (LoadConfig(),)
    evaluators: tuple[ComponentRef, ...] = ()
    metrics: tuple[MetricRequest, ...] = ()
    metrics_managers: tuple[ComponentRef, ...] = ()
    orchestrator: OrchestratorSpec = OrchestratorSpec()
    cluster: Mapping[str, Any] | None = None
    exclude: tuple[Mapping[str, Any], ...] = ()
    output: OutputSpec = OutputSpec()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def load_file(cls, path: str | Path) -> BenchmarkSpec:
        import yaml

        path = Path(path)
        with path.open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        if not isinstance(data, Mapping):
            raise SpecError("", f"{path} does not hold a mapping")
        return cls.from_dict(data, base_dir=path.parent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, base_dir: Path | None = None) -> BenchmarkSpec:
        return _parse(data, base_dir)


# ----------------------------------------------------------------------
# Parsing and validation
# ----------------------------------------------------------------------


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SpecError(path, "must be a mapping")
    return dict(value)


def _list(value: Any, path: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, Mapping)) or not isinstance(value, Sequence):
        return [value]
    return list(value)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise SpecError(path, "must be a non-empty string")
    return value


def _check_name(kind: str, name: str, path: str) -> None:
    if ":" in name:
        return
    names = registry.available(kind)
    if name not in names and (kind != "task" or registry.task_alias(name) not in names):
        raise SpecError(path, f"unknown {kind} '{name}'. Available: {', '.join(names) or 'none'}")


def _parse(data: Mapping[str, Any], base_dir: Path | None) -> BenchmarkSpec:
    from task_benchmark.core.task import get_task

    unknown = sorted(set(data) - _TOP_LEVEL)
    if unknown:
        raise SpecError(unknown[0], f"unknown field. Fields: {', '.join(sorted(_TOP_LEVEL))}")

    name = _string(data.get("name"), "name")
    task_name = _string(data.get("task"), "task")
    try:
        task = get_task(task_name)
    except LookupError as exc:
        raise SpecError("task", str(exc)) from None
    parameters = _mapping(data.get("parameters"), "parameters")
    try:
        task.resolve_parameters(parameters)
    except ValueError as exc:
        raise SpecError("parameters", str(exc)) from None

    # dataset
    dataset_data = _mapping(data.get("dataset"), "dataset")
    loader = _string(dataset_data.get("loader"), "dataset.loader")
    _check_name("data_loader", loader, "dataset.loader")
    # A relative source is kept as written, relative to the working directory:
    # it is part of the case identifier, which must not depend on the machine.
    dataset_data.setdefault("source", "")
    if not dataset_data["source"]:
        raise SpecError("dataset.source", "must name a dataset identifier, path or store:// reference")
    try:
        dataset = DatasetSpec.from_dict(dataset_data)
    except TypeError as exc:
        raise SpecError("dataset", str(exc)) from None

    # runtimes
    runtimes_data = _mapping(data.get("runtimes"), "runtimes")
    if not runtimes_data:
        raise SpecError("runtimes", "at least one serving runtime is needed")
    runtimes: dict[str, RuntimeSpec] = {}
    for runtime_name, runtime_data in runtimes_data.items():
        path = f"runtimes.{runtime_name}"
        runtime_data = _mapping(runtime_data, path)
        provisioner = _string(runtime_data.pop("provisioner", None), f"{path}.provisioner")
        _check_name("provisioner", provisioner, f"{path}.provisioner")
        runtimes[runtime_name] = RuntimeSpec(name=runtime_name, provisioner=provisioner, options=runtime_data)

    # models
    models_data = _list(data.get("models"), "models")
    if not models_data:
        raise SpecError("models", "at least one model is needed")
    models: list[ModelEntry] = []
    seen: set[str] = set()
    for index, model_data in enumerate(models_data):
        path = f"models[{index}]"
        model_data = _mapping(model_data, path)
        unknown = sorted(set(model_data) - _MODEL_KEYS)
        if unknown:
            raise SpecError(f"{path}.{unknown[0]}", "unknown field")
        model_name = _string(model_data.get("name"), f"{path}.name")
        if model_name in seen:
            raise SpecError(f"{path}.name", f"duplicate model name '{model_name}'")
        seen.add(model_name)
        _string(model_data.get("source"), f"{path}.source")
        if model_data.get("adapter") is None and model_data.get("invoker") is None:
            raise SpecError(path, "name an adapter or an invoker")
        if model_data.get("adapter") is not None and model_data.get("invoker") is not None:
            raise SpecError(path, "name an adapter or an invoker, not both")
        for key, kind in (("adapter", "model_adapter"), ("transport", "transport"), ("invoker", "invoker")):
            if model_data.get(key) is not None:
                _check_name(kind, _string(model_data[key], f"{path}.{key}"), f"{path}.{key}")
        model_runtimes = []
        for position, entry in enumerate(_list(model_data.get("runtimes"), f"{path}.runtimes")):
            runtime_name = entry if isinstance(entry, str) else _mapping(entry, f"{path}.runtimes[{position}]").get("name")
            if runtime_name not in runtimes:
                raise SpecError(f"{path}.runtimes[{position}]", f"unknown runtime '{runtime_name}'")
            model_runtimes.append(runtime_name)
        models.append(ModelEntry(spec=ModelSpec.from_dict(model_data), runtimes=tuple(model_runtimes)))

    # targets
    targets_data = _list(data.get("targets"), "targets")
    if not targets_data:
        raise SpecError("targets", "at least one target is needed")
    targets = []
    for index, target_data in enumerate(targets_data):
        path = f"targets[{index}]"
        target_data = _mapping(target_data, path)
        unknown = sorted(set(target_data) - {"profile", "arch", "resources"})
        if unknown:
            raise SpecError(f"{path}.{unknown[0]}", "unknown field")
        targets.append(
            Target(
                profile=_string(target_data.get("profile"), f"{path}.profile"),
                arch=target_data.get("arch"),
                resources=_mapping(target_data.get("resources"), f"{path}.resources") or None,
            )
        )

    # load
    loads = []
    for index, load_data in enumerate(_list(data.get("load"), "load") or [{}]):
        path = f"load[{index}]" if isinstance(data.get("load"), list) else "load"
        try:
            loads.append(LoadConfig.from_dict(_mapping(load_data, path)))
        except (TypeError, ValueError) as exc:
            raise SpecError(path, str(exc)) from None

    # evaluators
    evaluators = []
    for index, entry in enumerate(_list(data.get("evaluators"), "evaluators")):
        path = f"evaluators[{index}]"
        try:
            ref = ComponentRef.parse(entry)
        except ValueError as exc:
            raise SpecError(path, str(exc)) from None
        _check_name("evaluator", ref.name, path)
        evaluators.append(ref)

    # metrics
    metrics_data = _mapping(data.get("metrics"), "metrics")
    unknown = sorted(set(metrics_data) - {"managers", "collect"})
    if unknown:
        raise SpecError(f"metrics.{unknown[0]}", "unknown field")
    managers = []
    for index, entry in enumerate(_list(metrics_data.get("managers"), "metrics.managers")):
        path = f"metrics.managers[{index}]"
        try:
            ref = ComponentRef.parse(entry)
        except ValueError as exc:
            raise SpecError(path, str(exc)) from None
        _check_name("metrics_manager", ref.name, path)
        managers.append(ref)
    requests = []
    for index, entry in enumerate(_list(metrics_data.get("collect"), "metrics.collect")):
        try:
            requests.append(MetricRequest.parse(entry))
        except (TypeError, ValueError) as exc:
            raise SpecError(f"metrics.collect[{index}]", str(exc)) from None

    # orchestrator
    orchestrator_data = _mapping(data.get("orchestrator"), "orchestrator")
    kind = str(orchestrator_data.pop("kind", "local"))
    _check_name("orchestrator", kind, "orchestrator.kind")
    max_parallel = orchestrator_data.pop("max_parallel", 1)
    if type(max_parallel) is not int or max_parallel < 1:
        raise SpecError("orchestrator.max_parallel", "must be a positive integer")
    driver_profile = orchestrator_data.pop("driver_profile", None)
    allow_colocated = bool(orchestrator_data.pop("allow_colocated_driver", False))
    if driver_profile and not allow_colocated and any(t.profile == driver_profile for t in targets):
        raise SpecError(
            "orchestrator.driver_profile",
            "the driver must not run on a measured profile; set allow_colocated_driver to accept it",
        )
    orchestrator = OrchestratorSpec(
        kind=kind, max_parallel=max_parallel, driver_profile=driver_profile, options=orchestrator_data
    )

    # matrix
    matrix_data = _mapping(data.get("matrix"), "matrix")
    unknown = sorted(set(matrix_data) - {"exclude"})
    if unknown:
        raise SpecError(f"matrix.{unknown[0]}", "unknown field")
    exclude = []
    for index, rule in enumerate(_list(matrix_data.get("exclude"), "matrix.exclude")):
        rule = _mapping(rule, f"matrix.exclude[{index}]")
        unknown = sorted(set(rule) - {"model", "runtime", "profile", "arch", "pattern", "concurrency"})
        if unknown:
            raise SpecError(f"matrix.exclude[{index}].{unknown[0]}", "unknown field")
        exclude.append(rule)

    # output
    output_data = _mapping(data.get("output"), "output")
    sinks = []
    for index, entry in enumerate(_list(output_data.get("sinks"), "output.sinks")):
        path = f"output.sinks[{index}]"
        if not isinstance(entry, (str, Mapping)):
            raise SpecError(path, "a sink is a name or a mapping with 'name' and its options")
        try:
            ref = ComponentRef.parse(entry)
        except (ValueError, TypeError) as exc:
            raise SpecError(path, str(exc)) from None
        _check_name("sink", ref.name, path)
        sinks.append(ref)
    output = OutputSpec(
        dir=str(output_data.get("dir", "results")),
        sinks=tuple(sinks),
        keep_series=bool(output_data.get("keep_series", False)),
    )

    cluster = _mapping(data.get("cluster"), "cluster") or None
    if cluster and base_dir is not None and "file" in cluster and _looks_relative_path(cluster["file"]):
        candidate = base_dir / cluster["file"]
        if candidate.exists():
            cluster["file"] = str(candidate.resolve())

    spec = BenchmarkSpec(
        name=name,
        task=task.name,
        parameters=parameters,
        dataset=dataset,
        models=tuple(models),
        targets=tuple(targets),
        runtimes=runtimes,
        load=tuple(loads),
        evaluators=tuple(evaluators),
        metrics=tuple(requests),
        metrics_managers=tuple(managers),
        orchestrator=orchestrator,
        cluster=cluster,
        exclude=tuple(exclude),
        output=output,
        raw=dict(data),
    )
    if cluster:
        from task_benchmark.core.cluster import check_spec

        problems = check_spec(spec)
        if problems:
            raise SpecError("cluster", "; ".join(problems))
    return spec


def _looks_relative_path(value: Any) -> bool:
    return isinstance(value, str) and "://" not in value and not Path(value).is_absolute() and (
        value.startswith(".") or "/" in value or "\\" in value
    )
