# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Matrix expansion and case identity (design section 7.2).

Cases are the product of models, serving runtimes, targets and load
settings, minus exclusions. Each case is fully resolved before it gets an
identifier, a hash of everything that can change a result.
"""

from __future__ import annotations

from collections.abc import Mapping

from task_benchmark.core.load import LoadConfig
from task_benchmark.core.runner import BenchmarkCase
from task_benchmark.core.spec import BenchmarkSpec, ModelEntry
from task_benchmark.core.deployment import Target
from task_benchmark.core.task import get_task


def _excluded(rules: tuple[Mapping[str, object], ...], model: str, runtime: str, target: Target, load: LoadConfig) -> bool:
    values = {
        "model": model,
        "runtime": runtime,
        "profile": target.profile,
        "arch": target.arch,
        "pattern": load.pattern,
        "concurrency": load.concurrency,
    }
    return any(rule and all(values.get(key) == value for key, value in rule.items()) for rule in rules)


def expand(spec: BenchmarkSpec) -> list[BenchmarkCase]:
    """Every case of the spec, resolved, in a stable order without duplicates."""
    task = get_task(spec.task)
    parameters = task.resolve_parameters(spec.parameters)
    cases: dict[str, BenchmarkCase] = {}
    entry: ModelEntry
    for entry in spec.models:
        runtime_names = entry.runtimes or tuple(spec.runtimes)
        for runtime_name in runtime_names:
            runtime = spec.runtimes[runtime_name]
            for target in spec.targets:
                for load in spec.load:
                    if _excluded(spec.exclude, entry.spec.name, runtime_name, target, load):
                        continue
                    case = BenchmarkCase(
                        campaign=spec.name,
                        task=task.name,
                        parameters=parameters,
                        model=entry.spec,
                        runtime=runtime,
                        target=target,
                        dataset=spec.dataset,
                        load=load,
                        evaluators=spec.evaluators,
                        metrics=spec.metrics,
                        metrics_managers=spec.metrics_managers,
                    )
                    cases.setdefault(case.case_id, case)
    return list(cases.values())
