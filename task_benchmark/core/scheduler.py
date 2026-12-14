# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""The built-in scheduler, shared by the ``local`` and ``digitalhub-jobs`` orchestrators.

It runs each preparation once before the cases that need it, holds a lock per
device key, keeps at most ``max_parallel`` cases running, and records a failed
case without stopping the others.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from task_benchmark.core.executor import Executor, ProvisionerCache
from task_benchmark.core.plan import CampaignPlan
from task_benchmark.core.result import CaseResult
from task_benchmark.core.runner import BenchmarkCase, failed_result

logger = logging.getLogger(__name__)


class Scheduler:
    def __init__(
        self,
        executor: Executor,
        *,
        provisioners: ProvisionerCache | None = None,
        on_result: Callable[[CaseResult], None] | None = None,
        orchestrator: str = "local",
    ) -> None:
        self.executor = executor
        self.provisioners = provisioners or ProvisionerCache()
        self.on_result = on_result
        self.orchestrator = orchestrator
        self.cancelled = threading.Event()

    def cancel(self) -> None:
        self.cancelled.set()

    def _prepare(self, plan: CampaignPlan) -> dict[str, str]:
        """Run every preparation once; return the failure reason per case."""
        failures: dict[str, str] = {}
        for preparation in plan.preparations:
            case = plan.case(preparation.needed_by[0])
            try:
                provisioner = self.provisioners.get(case.runtime)
                provisioner.prepare(preparation.model, preparation.target)
            except Exception as exc:  # noqa: BLE001 - the cases that need it fail
                reason = f"preparation {preparation.key} failed: {type(exc).__name__}: {exc}"
                logger.warning(reason)
                for case_id in preparation.needed_by:
                    failures[case_id] = reason
        return failures

    def run(self, plan: CampaignPlan) -> list[CaseResult]:
        results: list[CaseResult] = []
        condition = threading.Condition()
        busy: set[str] = set()
        running = 0
        threads: list[threading.Thread] = []

        def record(result: CaseResult) -> None:
            results.append(result)
            if self.on_result is not None:
                try:
                    self.on_result(result)
                except Exception:  # noqa: BLE001 - a sink must not stop the campaign
                    logger.exception("Writing the result of case %s failed", result.case_id)

        failures = self._prepare(plan)
        pending: list[BenchmarkCase] = []
        for case in plan.cases:
            if case.case_id in failures:
                with condition:
                    record(failed_result(case, "prepare", failures[case.case_id], driver=self._driver(0)))
            else:
                pending.append(case)

        def work(case: BenchmarkCase, parallel: int) -> None:
            nonlocal running
            try:
                result = self.executor.run(case, driver=self._driver(parallel))
            except Exception as exc:  # noqa: BLE001 - rule 5: a failed case stops nothing
                result = failed_result(case, "executor", f"{type(exc).__name__}: {exc}", driver=self._driver(parallel))
            with condition:
                busy.discard(plan.device_of.get(case.case_id, case.device_key))
                running -= 1
                record(result)
                condition.notify_all()

        with condition:
            while True:
                while pending and not self.cancelled.is_set() and running < plan.max_parallel:
                    device_key = None
                    chosen = None
                    for case in pending:
                        device_key = plan.device_of.get(case.case_id, case.device_key)
                        if device_key not in busy:
                            chosen = case
                            break
                    if chosen is None or device_key is None:
                        break
                    pending.remove(chosen)
                    busy.add(device_key)
                    running += 1
                    thread = threading.Thread(
                        target=work, args=(chosen, running), name=f"case-{chosen.case_id}", daemon=True
                    )
                    threads.append(thread)
                    thread.start()
                if running == 0 and (not pending or self.cancelled.is_set()):
                    break
                condition.wait()
        for thread in threads:
            thread.join()
        return results

    def _driver(self, parallel: int) -> dict[str, object]:
        return {"orchestrator": self.orchestrator, "parallel_cases": parallel}
