# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``local`` orchestrator: the built-in scheduler on the driver machine."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any, ClassVar

from task_benchmark.core.executor import Executor, InlineExecutor, ProvisionerCache, SubprocessExecutor
from task_benchmark.core.orchestrator import CampaignHandle, CampaignStatus, Orchestrator
from task_benchmark.core.plan import CampaignPlan
from task_benchmark.core.result import CaseResult
from task_benchmark.core.scheduler import Scheduler
from task_benchmark.core.store import ResultStore


class LocalOrchestrator(Orchestrator):
    """Runs a plan on this machine and writes each result to the store.

    Options: ``executor`` (``subprocess``, the default, runs each case in a
    fresh process; ``inline`` runs it in this one), ``executor_options``, and
    ``keep_series``. ``submit`` returns when the plan has run.
    """

    name: ClassVar[str] = "local"

    def __init__(
        self,
        *,
        store: ResultStore,
        executor: str | Executor = "subprocess",
        executor_options: Mapping[str, Any] | None = None,
        keep_series: bool = False,
        on_result: Callable[[CaseResult], None] | None = None,
        **options: Any,
    ) -> None:
        self.store = store
        self.provisioners = ProvisionerCache()
        if isinstance(executor, Executor):
            self.executor = executor
        elif executor == "subprocess":
            self.executor = SubprocessExecutor(keep_series=keep_series, **dict(executor_options or {}))
        elif executor == "inline":
            self.executor = InlineExecutor(provisioners=self.provisioners, keep_series=keep_series)
        else:
            raise ValueError(f"Unknown executor '{executor}': use 'subprocess' or 'inline'")
        self.on_result = on_result
        self._scheduler: Scheduler | None = None
        self._status: dict[str, CampaignStatus] = {}

    def check(self, plan: CampaignPlan) -> list[str]:
        if plan.driver_profile is not None:
            return ["the local orchestrator runs cases on this machine; driver_profile does not apply"]
        return []

    def _write(self, result: CaseResult) -> None:
        self.store.write(result)
        if self.on_result is not None:
            self.on_result(result)

    def submit(self, plan: CampaignPlan) -> CampaignHandle:
        handle = CampaignHandle(
            orchestrator=self.name,
            campaign=plan.campaign,
            ids={"cases": [c.case_id for c in plan.cases], "store": str(self.store.directory)},
        )
        self._status[plan.campaign] = CampaignStatus(state="running", total=len(plan.cases))
        self._scheduler = Scheduler(
            self.executor, provisioners=self.provisioners, on_result=self._write, orchestrator=self.name
        )
        try:
            results = self._scheduler.run(plan)
        finally:
            self.executor.close()
            self.provisioners.close()
        self._status[plan.campaign] = CampaignStatus(
            state="cancelled" if self._scheduler.cancelled.is_set() else "finished",
            total=len(plan.cases),
            finished=len(results),
            ok=sum(r.status == "ok" for r in results),
            failed=sum(r.status == "failed" for r in results),
            skipped=sum(r.status == "skipped" for r in results),
        )
        return handle

    def wait(self, handle: CampaignHandle, timeout: float | None = None) -> CampaignStatus:
        status = self._status.get(handle.campaign)
        if status is not None:
            return status
        results = list(self.collect(handle))
        total = len(handle.ids.get("cases", []))
        return CampaignStatus(
            state="finished" if len(results) >= total else "running",
            total=total,
            finished=len(results),
            ok=sum(r.status == "ok" for r in results),
            failed=sum(r.status == "failed" for r in results),
            skipped=sum(r.status == "skipped" for r in results),
        )

    def collect(self, handle: CampaignHandle) -> Iterator[CaseResult]:
        return self.store.results(handle.ids.get("cases"))

    def cancel(self, handle: CampaignHandle) -> None:
        if self._scheduler is not None:
            self._scheduler.cancel()
