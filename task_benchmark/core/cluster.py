# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Cluster descriptor check and name translation (design section 7.1, M4.8).

``json/cluster.json`` names profiles and compute targets as the deployment
indicator does (``JetsonOrin``, ``arm``); a spec names them as the platform
does (``jetson-orin``, ``arm64``). The ``cluster`` section of the spec maps
one vocabulary to the other.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from task_benchmark.core.spec import BenchmarkSpec


@dataclass(frozen=True)
class ClusterMap:
    nodes: Mapping[str, Mapping[str, Any]]  # cluster profile name -> node entry
    profiles: Mapping[str, str] = field(default_factory=dict)  # spec profile -> cluster profile
    targets: Mapping[str, str] = field(default_factory=dict)  # spec arch -> cluster target

    @classmethod
    def from_spec_section(cls, section: Mapping[str, Any]) -> ClusterMap:
        nodes: dict[str, Mapping[str, Any]] = {}
        if section.get("file"):
            document = json.loads(Path(section["file"]).read_text(encoding="utf-8"))
            nodes = {node["profile"]: node for node in document.get("nodes", [])}
        return cls(nodes=nodes, profiles=dict(section.get("profiles", {})), targets=dict(section.get("targets", {})))

    def profile(self, name: str) -> str:
        return self.profiles.get(name, name)

    def target(self, arch: str | None) -> str | None:
        return self.targets.get(arch, arch) if arch is not None else None


def check_spec(spec: BenchmarkSpec) -> list[str]:
    """Every target profile must map to a node, its architecture to a node target."""
    if not spec.cluster:
        return []
    try:
        cluster = ClusterMap.from_spec_section(spec.cluster)
    except (OSError, ValueError, KeyError) as exc:
        return [f"cannot read the cluster file: {exc}"]
    if not cluster.nodes:
        return []
    problems = []
    for index, target in enumerate(spec.targets):
        profile = cluster.profile(target.profile)
        node = cluster.nodes.get(profile)
        if node is None:
            problems.append(f"targets[{index}]: profile '{target.profile}' ({profile}) is not a node of the cluster")
            continue
        arch = cluster.target(target.arch)
        if arch is not None and arch not in node.get("target", []):
            problems.append(
                f"targets[{index}]: architecture '{target.arch}' ({arch}) is not a target of node '{profile}'"
            )
    return problems
