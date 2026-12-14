# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Task definition and task compatibility (design section 5.1)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


class TaskMismatchError(ValueError):
    """A component does not serve the task of the benchmark."""


@dataclass(frozen=True)
class Task:
    """A kind of problem with fixed input, reference and prediction types."""

    name: str
    domain: Literal["image", "audio"]
    input_type: type
    reference_type: type
    prediction_type: type
    default_evaluators: tuple[str, ...]
    primary_metric: str
    work_unit: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()

    @property
    def base_name(self) -> str:
        """The service contract in task-inference: the name without variant."""
        return self.name.split("/", 1)[0]

    @property
    def variant(self) -> str | None:
        parts = self.name.split("/", 1)
        return parts[1] if len(parts) == 2 else None

    def resolve_parameters(self, given: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return the task defaults overridden by ``given``.

        Unknown parameter names are rejected, so a typo does not silently
        produce a benchmark with default values.
        """
        given = dict(given or {})
        unknown = sorted(set(given) - set(self.parameters))
        if unknown:
            accepted = ", ".join(sorted(self.parameters)) or "none"
            raise ValueError(
                f"Unknown parameters for task '{self.name}': {', '.join(unknown)}. "
                f"Accepted: {accepted}"
            )
        resolved = dict(self.parameters)
        resolved.update(given)
        return resolved


def task_matches(served: Iterable[str], task_name: str) -> bool:
    """Whether a component serving ``served`` tasks serves ``task_name``.

    A name without a variant covers all its variants: a component listing
    ``image-segmentation`` serves ``image-segmentation/semantic``.
    """
    base = task_name.split("/", 1)[0]
    for name in served:
        if name == task_name or name == base:
            return True
    return False


def check_component(component: object, task_name: str, role: str) -> None:
    """Raise :class:`TaskMismatchError` if ``component`` does not list the task.

    A component without a ``tasks`` attribute, or with an empty one, is
    accepted: invokers written for one model may not declare tasks.
    """
    served = getattr(component, "tasks", None)
    if served is None or isinstance(served, property) or not served:
        return
    if not task_matches(served, task_name):
        name = type(component).__name__ if not isinstance(component, type) else component.__name__
        raise TaskMismatchError(
            f"{role} '{name}' serves {sorted(served)}, not task '{task_name}'"
        )


def get_task(name: str) -> Task:
    """Look a task up by name or alias in the ``task`` registry."""
    from task_benchmark.core import registry

    canonical = registry.task_alias(name)
    try:
        task = registry.resolve("task", canonical)
    except registry.UnknownComponentError:
        variants = [n for n in registry.available("task") if n.startswith(f"{name}/")]
        if variants:
            raise registry.UnknownComponentError(
                f"Task '{name}' has variants; name one of: {', '.join(sorted(variants))}"
            ) from None
        raise
    if not isinstance(task, Task):
        raise TypeError(f"Registry entry for task '{name}' is not a Task")
    return task
