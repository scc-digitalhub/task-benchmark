# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Accumulating evaluators (design section 5.4)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, TypeVar

from task_benchmark.core.data_loader import DatasetInfo, Sample

PredT = TypeVar("PredT")
RefT = TypeVar("RefT")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    unit: str
    higher_is_better: bool


@dataclass(frozen=True)
class MetricValue:
    value: float
    n: int  # samples the value rests on
    interval: tuple[float, float] | None = None  # 95% confidence interval

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"value": self.value, "n": self.n}
        if self.interval is not None:
            data["interval"] = [self.interval[0], self.interval[1]]
        return data


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Wilson score interval of a share; None when nothing was counted."""
    if n <= 0:
        return None
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def share(successes: int, n: int) -> MetricValue:
    """A share of samples with its Wilson interval."""
    if n <= 0:
        return MetricValue(value=float("nan"), n=0)
    return MetricValue(value=successes / n, n=n, interval=wilson_interval(successes, n))


class Evaluator(ABC, Generic[PredT, RefT]):
    """Takes in predictions one at a time and computes metrics at the end.

    One instance per run, called from one thread in dataset order. Failed
    samples are not passed to ``update``.
    """

    #: Name in the result; by default the class name.
    name: ClassVar[str] = ""
    tasks: ClassVar[frozenset[str]] = frozenset()
    metrics: ClassVar[tuple[MetricSpec, ...]] = ()

    def __init__(self, *, dataset: DatasetInfo, parameters: Mapping[str, Any] | None = None, **options: Any) -> None:
        self.dataset = dataset
        self.parameters = dict(parameters or {})
        self.options = dict(options)

    def settings(self) -> Mapping[str, Any]:
        """Configuration the metrics depend on, recorded in the result.

        Defaults included: a result must say, for example, which text
        normalisation a word error rate was computed with, even when the spec
        did not name one.
        """
        return {}

    @abstractmethod
    def update(self, sample: Sample[Any, RefT], prediction: PredT) -> None:
        """Take in one sample and its prediction."""

    @abstractmethod
    def compute(self) -> Mapping[str, MetricValue]:
        """Final metrics over everything taken in."""

    @classmethod
    def metric_spec(cls, name: str) -> MetricSpec | None:
        for spec in cls.metrics:
            if spec.name == name:
                return spec
        return None
