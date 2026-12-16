# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Create components by name (design section 9).

The registry is a table per component kind, from a name to the import path of
a class. Wherever a name is expected, an import path ``package.module:Class``
is accepted too. A class is imported only when it is created, so heavy
dependencies load only for the components in use.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

KINDS = (
    "task",
    "data_loader",
    "model_adapter",
    "transport",
    "invoker",
    "evaluator",
    "metrics_manager",
    "provisioner",
    "orchestrator",
    "executor",
    "sink",
)


class UnknownComponentError(LookupError):
    """No component of that kind has that name."""


class MissingExtraError(ImportError):
    """A component needs an optional dependency that is not installed."""


@dataclass(frozen=True)
class Entry:
    path: str  # "package.module:attribute"
    extra: str | None = None  # the extra that provides its dependencies


_IMPL = "task_benchmark.impl"

_TABLES: dict[str, dict[str, Entry]] = {
    "task": {
        "image-classification": Entry(f"{_IMPL}.tasks.image_classification:IMAGE_CLASSIFICATION"),
        "automatic-speech-recognition": Entry(f"{_IMPL}.tasks.speech_recognition:AUTOMATIC_SPEECH_RECOGNITION"),
    },
    "data_loader": {
        "cifar10": Entry(f"{_IMPL}.data_loader.cifar10:Cifar10DataLoader", "huggingface"),
        "huggingface-asr": Entry(f"{_IMPL}.data_loader.huggingface_asr:HuggingFaceASRDataLoader", "text-transcription"),
        "image-folder": Entry(f"{_IMPL}.data_loader.image_folder:ImageFolderDataLoader"),
        "imagenette160": Entry(f"{_IMPL}.data_loader.imagenette160:ImageNette160DataLoader"),
    },
    "model_adapter": {
        "imagenet-224": Entry(f"{_IMPL}.invoker.imagenet:ImageNetAdapter"),
        "task-inference": Entry(f"{_IMPL}.invoker.task_inference:TaskInferenceAdapter", "task-inference"),
    },
    "transport": {
        "local-task-inference": Entry(f"{_IMPL}.invoker.local:LocalTaskInferenceTransport", "task-inference"),
        "open-inference-grpc": Entry(f"{_IMPL}.invoker.open_inference_grpc:OpenInferenceGrpcTransport"),
        "open-inference-http": Entry(f"{_IMPL}.invoker.open_inference_http:OpenInferenceHttpTransport"),
    },
    "invoker": {},
    "evaluator": {
        "top-k": Entry(f"{_IMPL}.evaluator.top_k:TopKEvaluator"),
        "wer": Entry(f"{_IMPL}.evaluator.wer:WEREvaluator"),
    },
    "metrics_manager": {
        "dhcore": Entry(f"{_IMPL}.metrics_manager.dhcore:DHCoreMetricsManager", "digitalhub"),
        "local-process": Entry(f"{_IMPL}.metrics_manager.local_process:LocalProcessMetricsManager"),
        "prometheus": Entry(f"{_IMPL}.metrics_manager.prometheus:PrometheusMetricsManager"),
    },
    "provisioner": {
        "digitalhub-tvm": Entry(f"{_IMPL}.provisioner.digitalhub_tvm:DigitalHubTvmProvisioner", "digitalhub"),
        "local": Entry(f"{_IMPL}.provisioner.local:LocalProvisioner", "task-inference"),
        "static": Entry(f"{_IMPL}.provisioner.static:StaticProvisioner"),
    },
    "orchestrator": {
        "local": Entry(f"{_IMPL}.orchestrator.local:LocalOrchestrator"),
    },
    "executor": {
        "inline": Entry("task_benchmark.core.executor:InlineExecutor"),
        "subprocess": Entry("task_benchmark.core.executor:SubprocessExecutor"),
    },
    "sink": {
        "digitalhub": Entry(f"{_IMPL}.sink.digitalhub:DigitalHubSink", "digitalhub"),
        "file": Entry("task_benchmark.core.store:ResultStore"),
    },
}

#: Older task names that still resolve.
_TASK_ALIASES: dict[str, str] = {"text-transcription": "automatic-speech-recognition"}

#: The transport used when a case names none, by deployment protocol.
DEFAULT_TRANSPORTS: Mapping[str, str] = {
    "local": "local-task-inference",
    "http": "open-inference-http",
    "grpc": "open-inference-grpc",
}

_LOCK = threading.Lock()


def _table(kind: str) -> dict[str, Entry]:
    if kind not in _TABLES:
        raise ValueError(f"Unknown component kind '{kind}'. Kinds: {', '.join(KINDS)}")
    return _TABLES[kind]


def register(kind: str, name: str, path: str, *, extra: str | None = None, aliases: tuple[str, ...] = ()) -> None:
    """Add or replace a short name. ``path`` is ``package.module:attribute``."""
    if ":" not in path:
        raise ValueError("path must have the form 'package.module:attribute'")
    with _LOCK:
        _table(kind)[name] = Entry(path, extra)
        if kind == "task":
            for alias in aliases:
                _TASK_ALIASES[alias] = name


def available(kind: str) -> list[str]:
    return sorted(_table(kind))


def task_alias(name: str) -> str:
    return _TASK_ALIASES.get(name, name)


def _import(path: str, extra: str | None, what: str) -> Any:
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise ValueError(f"Import path '{path}' must have the form 'package.module:attribute'")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        if missing and not module_name.startswith(missing) and not missing.startswith("task_benchmark"):
            hint = f"; install the '{extra}' extra" if extra else ""
            raise MissingExtraError(f"{what} needs the package '{missing}'{hint}") from exc
        raise
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise UnknownComponentError(f"'{module_name}' has no attribute '{attribute}'") from exc


def resolve(kind: str, name: str) -> Any:
    """Return the class (or object) registered as ``name``, or at an import path."""
    if ":" in name:
        return _import(name, None, f"{kind} '{name}'")
    entry = _table(kind).get(task_alias(name) if kind == "task" else name)
    if entry is None:
        raise UnknownComponentError(
            f"Unknown {kind} '{name}'. Available: {', '.join(available(kind)) or 'none'}; "
            "or give an import path 'package.module:Class'"
        )
    return _import(entry.path, entry.extra, f"{kind} '{name}'")


def create(kind: str, name: str, *, for_task: str | None = None, **kwargs: Any) -> Any:
    """Create a component by name; ``kwargs`` go to its constructor.

    With ``for_task``, a component whose ``tasks`` do not include that task is
    rejected before it is constructed.
    """
    from task_benchmark.core.task import check_component

    cls = resolve(kind, name)
    if for_task is not None:
        check_component(cls, for_task, kind.replace("_", " ").capitalize())
    return cls(**kwargs)
