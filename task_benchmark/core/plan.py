# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The plan of a campaign: what still has to run (design section 7.3)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from task_benchmark.core.deployment import ModelRef, Target
from task_benchmark.core.runner import BenchmarkCase


@dataclass(frozen=True)
class Preparation:
    key: str  # model, serving runtime, architecture
    model: ModelRef
    runtime: str  # name of the serving runtime
    target: Target
    needed_by: tuple[str, ...]  # case identifiers


@dataclass(frozen=True)
class CampaignPlan:
    campaign: str
    cases: tuple[BenchmarkCase, ...]  # resolved; only those still to run
    preparations: tuple[Preparation, ...]
    device_of: Mapping[str, str]  # case identifier -> device key
    max_parallel: int = 1
    driver_profile: str | None = None
    skipped: tuple[str, ...] = field(default=())  # identifiers left out by resume

    def case(self, case_id: str) -> BenchmarkCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(case_id)

    def preparation_of(self, case_id: str) -> Preparation | None:
        for preparation in self.preparations:
            if case_id in preparation.needed_by:
                return preparation
        return None


def preparation_key(case: BenchmarkCase) -> str:
    return f"{case.model.name}|{case.runtime.name}|{case.target.arch or '-'}"


def build_plan(
    campaign: str,
    cases: Sequence[BenchmarkCase],
    *,
    done: Iterable[str] = (),
    max_parallel: int = 1,
    driver_profile: str | None = None,
) -> CampaignPlan:
    """A plan of the cases whose identifier is not in ``done``."""
    done = set(done)
    remaining = tuple(c for c in cases if c.case_id not in done)
    preparations: dict[str, list[BenchmarkCase]] = {}
    for case in remaining:
        preparations.setdefault(preparation_key(case), []).append(case)
    return CampaignPlan(
        campaign=campaign,
        cases=remaining,
        preparations=tuple(
            Preparation(
                key=key,
                model=group[0].model_ref(),
                runtime=group[0].runtime.name,
                target=group[0].target,
                needed_by=tuple(c.case_id for c in group),
            )
            for key, group in preparations.items()
        ),
        device_of={c.case_id: c.device_key for c in remaining},
        max_parallel=max_parallel,
        driver_profile=driver_profile,
        skipped=tuple(c.case_id for c in cases if c.case_id in done),
    )
