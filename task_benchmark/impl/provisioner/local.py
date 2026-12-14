# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``local`` provisioner: a ``task-inference`` task loaded in process."""

from __future__ import annotations

import gc
import importlib
import os
import socket
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar

from task_benchmark.core.deployment import Deployment, PreparedModel, Target
from task_benchmark.core.metrics_manager import MetricsManager
from task_benchmark.core.provisioner import Provisioner


def _load_factory(path: str) -> Callable[..., Any]:
    module, _, attribute = path.partition(":")
    if not module or not attribute:
        raise ValueError("factory must have the form 'package.module:callable'")
    return getattr(importlib.import_module(module), attribute)


class LocalProvisioner(Provisioner):
    """Runs the model in the driver process.

    ``deploy`` creates the task with ``task_inference.create_task(backend,
    task, model_name=<model source>, model_params=...)`` and yields it as the
    ``resource`` of a ``local`` deployment. The default metrics source is
    ``local-process``, which samples this process.

    Options:

    - ``backend``: ``transformers`` (default) or ``onnxruntime``;
    - ``device``: passed in ``model_params``, ``cpu`` by default;
    - ``model_params``: other constructor arguments of the task;
    - ``factory``: an import path ``package.module:callable`` used in place of
      ``create_task``, called as ``factory(task=..., model_name=..., **model_params)``;
    - ``metrics_interval_s``: sampling interval of ``local-process``.
    """

    name: ClassVar[str] = "local"

    def __init__(
        self,
        *,
        backend: str = "transformers",
        device: str | int | None = "cpu",
        model_params: Mapping[str, Any] | None = None,
        factory: str | None = None,
        metrics_interval_s: float = 0.5,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.backend = backend
        self.model_params = dict(model_params or {})
        if device is not None:
            self.model_params.setdefault("device", device)
        self.factory = factory
        self.metrics_interval_s = metrics_interval_s

    def _load(self, task: str, model_name: str) -> Any:
        base_task = task.split("/", 1)[0]
        if self.factory is not None:
            return _load_factory(self.factory)(task=base_task, model_name=model_name, **self.model_params)
        from task_inference import create_task

        return create_task(
            backend=self.backend, task_name=base_task, model_name=model_name, model_params=dict(self.model_params)
        )

    @contextmanager
    def deploy(self, prepared: PreparedModel, target: Target, *, labels: Mapping[str, str]) -> Iterator[Deployment]:
        model = prepared.model
        resource = self._load(model.task, prepared.reference)
        try:
            yield Deployment(
                endpoint=f"local://{model.name}",
                protocol="local",
                model_name=str(model.options.get("served_name") or model.name),
                target=target,
                provider="local",
                handle={"pid": str(os.getpid()), "backend": self.backend},
                resource=resource,
                node=socket.gethostname(),
            )
        finally:
            close = getattr(resource, "close", None)
            if callable(close):
                close()
            del resource
            gc.collect()

    def metrics_manager(self, deployment: Deployment) -> MetricsManager | None:
        from task_benchmark.impl.metrics_manager.local_process import LocalProcessMetricsManager

        return LocalProcessMetricsManager(deployment=deployment, interval_s=self.metrics_interval_s)
