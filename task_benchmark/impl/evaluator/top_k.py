# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``top-k`` evaluator: top-1 and top-5 accuracy of ranked labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from task_benchmark.core.data_loader import DatasetInfo, Sample
from task_benchmark.core.evaluator import Evaluator, MetricSpec, MetricValue, share
from task_benchmark.core.labels import ScoredLabel
from task_benchmark.impl.tasks.types import as_class_reference


class TopKEvaluator(Evaluator[Sequence[ScoredLabel], Any]):
    """Counts hits among the best labels of each prediction.

    The prediction is a list of scored labels, best first. A label whose index
    is unresolved counts as wrong, and the share of predictions whose best
    label is unresolved is reported as ``unmapped_label_rate``. Only counters
    are kept between updates.

    A prediction with fewer than five labels can still count as a top-5 hit
    among the labels it has; set the task parameter ``top_k`` to at least 5
    for a meaningful ``top5_accuracy``.
    """

    name: ClassVar[str] = "top-k"
    tasks: ClassVar[frozenset[str]] = frozenset(
        {"image-classification", "zero-shot-image-classification", "audio-classification"}
    )
    metrics: ClassVar[tuple[MetricSpec, ...]] = (
        MetricSpec("top1_accuracy", "ratio", True),
        MetricSpec("top5_accuracy", "ratio", True),
        MetricSpec("unmapped_label_rate", "ratio", False),
    )

    def __init__(self, *, dataset: DatasetInfo, parameters: Mapping[str, Any] | None = None, **options: Any) -> None:
        super().__init__(dataset=dataset, parameters=parameters, **options)
        self.samples = 0
        self.top1 = 0
        self.top5 = 0
        self.unmapped = 0

    def update(self, sample: Sample[Any, Any], prediction: Sequence[ScoredLabel]) -> None:
        references = set(as_class_reference(sample.reference))
        if not references:
            raise ValueError(f"Sample '{sample.id}' has no reference class")
        ranked = list(prediction)
        self.samples += 1
        if not ranked or ranked[0].index is None:
            self.unmapped += 1
        if ranked and ranked[0].index in references:
            self.top1 += 1
        if any(label.index in references for label in ranked[:5] if label.index is not None):
            self.top5 += 1

    def compute(self) -> Mapping[str, MetricValue]:
        return {
            "top1_accuracy": share(self.top1, self.samples),
            "top5_accuracy": share(self.top5, self.samples),
            "unmapped_label_rate": MetricValue(
                value=self.unmapped / self.samples if self.samples else float("nan"), n=self.samples
            ),
        }
