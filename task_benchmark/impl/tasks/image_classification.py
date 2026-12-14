# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``image-classification``: assign one class to an image (design section 15.3)."""

from __future__ import annotations

from task_benchmark.core.labels import ScoredLabel
from task_benchmark.core.task import Task
from task_benchmark.impl.tasks.types import ImageInput

IMAGE_CLASSIFICATION = Task(
    name="image-classification",
    domain="image",
    input_type=ImageInput,
    reference_type=tuple,  # ClassReference: class indices in a label space
    prediction_type=list,  # list[ScoredLabel], best first
    default_evaluators=("top-k",),
    primary_metric="top1_accuracy",
    work_unit="image",
    parameters={"top_k": 5},
)

__all__ = ["IMAGE_CLASSIFICATION", "ImageInput", "ScoredLabel"]
