# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Targets, model references and deployments (design section 6.1)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Target:
    """Where a model runs: a hardware profile, an architecture, resources."""

    profile: str
    arch: str | None = None
    resources: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"profile": self.profile}
        if self.arch is not None:
            data["arch"] = self.arch
        if self.resources:
            data["resources"] = dict(self.resources)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Target:
        return cls(profile=data["profile"], arch=data.get("arch"), resources=data.get("resources"))


@dataclass(frozen=True)
class ModelRef:
    """The model given to ``Provisioner.prepare``."""

    name: str
    source: str
    task: str
    format: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedModel:
    """What ``prepare`` produced or found: ready to deploy on a target."""

    model: ModelRef
    target: Target
    reference: str  # what deploy uses: the source, or a compiled model
    reused: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Deployment:
    """A running model service with every identifier later steps need."""

    endpoint: str  # where the invoker sends requests
    protocol: Literal["http", "grpc", "local"]
    model_name: str  # served model name
    target: Target
    provider: str  # "digitalhub", "static", "local"
    handle: Mapping[str, str] = field(default_factory=dict)  # provider identifiers: project, run_id
    resource: Any = field(default=None, repr=False, compare=False)  # in-process model; never written
    node: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The deployment as written to a result; ``resource`` is left out."""
        return {
            "endpoint": self.endpoint,
            "protocol": self.protocol,
            "model_name": self.model_name,
            "provider": self.provider,
            "handle": dict(self.handle),
            "target": self.target.to_dict(),
            "node": self.node,
        }
