# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from task_benchmark.core.invoker import ModelMetadata, TensorSpec
from task_benchmark.core.registry import create
from task_benchmark.impl.tasks.types import ImageInput

METADATA = ModelMetadata(
    name="m",
    inputs=(TensorSpec("images", "FP32", (1, 3, 224, 224)),),
    outputs=(TensorSpec("output0", "FP32", (1, 1000)),),
)


def adapter(**options):
    return create("model_adapter", "imagenet-224", for_task="image-classification", task="image-classification",
                  parameters={"top_k": 3}, **options)


def image(width: int, height: int) -> ImageInput:
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, : width // 2] = 255  # left half white
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return ImageInput(buffer.getvalue(), "png")


def test_preprocess_resizes_the_shorter_side_and_crops_the_centre() -> None:
    a = adapter()
    a.bind(METADATA)
    tensor = a.preprocess(image(448, 224)).inputs["images"]
    assert tensor.shape == (1, 3, 224, 224) and tensor.dtype == np.float32
    # 448x224 keeps its size; the centre crop holds the middle: white then black.
    assert tensor[0, :, :, :100].min() == 1.0 and tensor[0, :, :, 124:].max() == 0.0
    normalized = adapter(normalize="imagenet").pixels(image(224, 224))
    assert normalized[0, 0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, rel=1e-5)


def test_postprocess_ranks_scores_in_the_label_space() -> None:
    a = adapter()
    a.bind(METADATA)
    scores = np.zeros((1, 1000), dtype=np.float32)
    scores[0, [7, 3, 500]] = [0.5, 0.9, 0.7]
    ranked = a.postprocess({"output0": scores})
    assert [(s.index, s.label) for s in ranked] == [(3, ranked[0].label), (500, ranked[1].label), (7, ranked[2].label)]
    assert ranked[0].label == "tiger shark"


def test_mismatches_are_rejected() -> None:
    with pytest.raises(ValueError, match="dataset uses 'cifar10'"):
        adapter(label_space="cifar10")
    with pytest.raises(ValueError, match="10 classes"):
        adapter().bind(ModelMetadata(name="m", inputs=METADATA.inputs, outputs=(TensorSpec("o", "FP32", (1, 10)),)))
    with pytest.raises(ValueError, match="size is 256"):
        adapter(size=256).bind(METADATA)
