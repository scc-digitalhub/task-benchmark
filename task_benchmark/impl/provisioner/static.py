# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``static`` provisioner: a service that already runs at a known URL."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, ClassVar, Literal

from task_benchmark.core.deployment import Deployment, PreparedModel, Target
from task_benchmark.core.provisioner import Provisioner


class StaticProvisioner(Provisioner):
    """Yields a deployment for ``url`` and stops nothing.

    Options: ``url``, ``protocol`` (``http`` or ``grpc``), ``model_name`` (the
    served name; by default the model's ``served_name`` or name), ``handle``
    (identifiers written to the result) and ``node``.
    """

    name: ClassVar[str] = "static"

    def __init__(
        self,
        *,
        url: str,
        protocol: Literal["http", "grpc"] = "http",
        model_name: str | None = None,
        handle: Mapping[str, str] | None = None,
        node: str | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        if not url:
            raise ValueError("url must not be empty")
        self.url = url
        self.protocol = protocol
        self.model_name = model_name
        self.handle = dict(handle or {})
        self.node = node

    @contextmanager
    def deploy(self, prepared: PreparedModel, target: Target, *, labels: Mapping[str, str]) -> Iterator[Deployment]:
        model = prepared.model
        yield Deployment(
            endpoint=self.url,
            protocol=self.protocol,
            model_name=self.model_name or str(model.options.get("served_name") or model.name),
            target=target,
            provider="static",
            handle=self.handle,
            node=self.node,
        )
