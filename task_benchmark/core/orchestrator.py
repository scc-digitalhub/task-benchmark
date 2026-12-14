# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The orchestrator interface (design section 7.3).

Every implementation honours the same contract, so results do not depend on
the orchestrator:

1. Each case of the plan runs once, through the case runner, unchanged.
2. Cases with the same device key never overlap.
3. Each preparation runs once and ends before the first case that needs it.
4. At most ``max_parallel`` cases run at once.
5. A failed case does not stop the others.
6. Every result can be read back through ``collect``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from task_benchmark.core.plan import CampaignPlan
from task_benchmark.core.result import CaseResult


@dataclass(frozen=True)
class CampaignHandle:
    """Plain data, kept in ``campaign.json``: what was submitted, and where."""

    orchestrator: str
    campaign: str
    ids: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"orchestrator": self.orchestrator, "campaign": self.campaign, "ids": dict(self.ids)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CampaignHandle:
        return cls(orchestrator=data["orchestrator"], campaign=data["campaign"], ids=data.get("ids", {}))


@dataclass(frozen=True)
class CampaignStatus:
    state: Literal["pending", "running", "finished", "cancelled"]
    total: int
    finished: int = 0
    ok: int = 0
    failed: int = 0
    skipped: int = 0

    @property
    def done(self) -> bool:
        return self.state in ("finished", "cancelled")


class Orchestrator(ABC):
    """Runs a plan: decides the order of the cases, how many at once, and where."""

    name: ClassVar[str] = "orchestrator"

    def check(self, plan: CampaignPlan) -> Sequence[str]:
        """Reasons this orchestrator cannot run the plan. Empty if it can."""
        return []

    @abstractmethod
    def submit(self, plan: CampaignPlan) -> CampaignHandle:
        """Start the campaign. May return before it ends."""

    @abstractmethod
    def wait(self, handle: CampaignHandle, timeout: float | None = None) -> CampaignStatus: ...

    @abstractmethod
    def collect(self, handle: CampaignHandle) -> Iterator[CaseResult]:
        """Results of the finished cases, wherever they were written."""

    def cancel(self, handle: CampaignHandle) -> None:
        """Stop submitting cases; running ones finish or are torn down."""
