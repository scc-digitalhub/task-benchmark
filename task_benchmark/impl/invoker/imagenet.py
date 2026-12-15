# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``imagenet-224``: tensor-level adapter for ImageNet classifiers (design section 5.3).

A model compiled with TVM takes model-specific tensors, so preprocessing runs
in the benchmark client: resize the shorter side, crop the centre, scale to
``[0, 1]`` and optionally normalise, then send one ``FP32 [1, 3, H, W]``
tensor. The output is one row of class scores, whose position is the index in
the label space of the model output.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np

from task_benchmark.core.invoker import InferRequest, ModelAdapter, ModelMetadata, TensorSpec
from task_benchmark.core.labels import ScoredLabel, get_label_space


def _pick(tensors: Sequence[TensorSpec], name: str | None, what: str) -> TensorSpec | None:
    if not tensors:
        return None
    if name is not None:
        for tensor in tensors:
            if tensor.name == name:
                return tensor
        raise ValueError(f"The model has no {what} tensor '{name}'; it has {', '.join(t.name for t in tensors)}")
    if len(tensors) != 1:
        raise ValueError(f"The model has {len(tensors)} {what} tensors; name one with '{what}_name'")
    return tensors[0]


class ImageNetAdapter(ModelAdapter[Any, list]):
    """Resize, centre crop and NCHW tensor for an ImageNet-style classifier.

    Options:

    - ``size``: side of the square input; by default read from the model
      metadata, else 224;
    - ``resize``: shorter side before the crop; by default ``size`` (crop
      ratio 1, as the YOLO classifiers expect); 256 gives the usual 0.875;
    - ``mean`` and ``std``: per-channel normalisation after scaling to
      ``[0, 1]``; none by default. ``normalize: imagenet`` sets the usual
      ImageNet values;
    - ``input_name`` and ``output_name``: needed only for a model with more
      than one input or output;
    - ``output_label_space``: the label space of the model output,
      ``imagenet-1k`` by default; it must equal the dataset's;
    - ``softmax``: turn logits into probabilities (default false; the
      ranking does not change).
    """

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})
    level: ClassVar[str] = "tensor"  # type: ignore[assignment]

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        *,
        task: str,
        parameters: Mapping[str, Any] | None = None,
        size: int | None = None,
        resize: int | None = None,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        normalize: str | None = None,
        input_name: str | None = None,
        output_name: str | None = None,
        output_label_space: str = "imagenet-1k",
        softmax: bool = False,
        **options: Any,
    ) -> None:
        super().__init__(task=task, parameters=parameters, **options)
        dataset_space = self.label_space
        if dataset_space is not None and dataset_space != output_label_space:
            raise ValueError(
                f"The model outputs label space '{output_label_space}' but the dataset uses '{dataset_space}'; "
                "class indices would not match"
            )
        self.label_space = output_label_space
        self.space = get_label_space(output_label_space)
        if normalize == "imagenet":
            mean, std = mean or self.IMAGENET_MEAN, std or self.IMAGENET_STD
        elif normalize is not None:
            raise ValueError("normalize must be 'imagenet' or absent")
        if (mean is None) != (std is None):
            raise ValueError("give both mean and std, or neither")
        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1) if std is not None else None
        self.size = int(size) if size else None
        self.resize = int(resize) if resize else None
        self.input_name = input_name
        self.output_name = output_name
        self.softmax = bool(softmax)
        self.top_k = int(self.parameters.get("top_k") or 5)

    def bind(self, metadata: ModelMetadata) -> None:
        """Take tensor names and size from the metadata and check the shapes."""
        tensor = _pick(metadata.inputs, self.input_name, "input")
        if tensor is not None:
            self.input_name = tensor.name
            shape = tensor.shape
            if tensor.datatype != "FP32":
                raise ValueError(f"Input '{tensor.name}' is {tensor.datatype}; this adapter sends FP32")
            if len(shape) != 4 or shape[1] != 3:
                raise ValueError(f"Input '{tensor.name}' has shape {list(shape)}; expected [1, 3, H, W]")
            height, width = shape[2], shape[3]
            if height > 0 and width > 0:
                if height != width:
                    raise ValueError(f"Input '{tensor.name}' is not square: {height}x{width}")
                if self.size is not None and self.size != height:
                    raise ValueError(f"size is {self.size} but the model expects {height}")
                self.size = height
        output = _pick(metadata.outputs, self.output_name, "output")
        if output is not None:
            self.output_name = output.name
            classes = output.shape[-1] if output.shape else -1
            if classes > 0 and classes != len(self.space.classes):
                raise ValueError(
                    f"Output '{output.name}' has {classes} classes; label space "
                    f"'{self.space.name}' has {len(self.space.classes)}"
                )

    def pixels(self, input: Any) -> np.ndarray:
        """The ``FP32 [1, 3, size, size]`` tensor of an image."""
        from PIL import Image

        size = self.size or 224
        image = input.to_pil() if hasattr(input, "to_pil") else input
        shorter = self.resize or size
        width, height = image.size
        scale = shorter / min(width, height)
        new_size = (max(shorter, round(width * scale)), max(shorter, round(height * scale)))
        image = image.resize(new_size, Image.Resampling.BILINEAR)
        left = (new_size[0] - size) // 2
        top = (new_size[1] - size) // 2
        image = image.crop((left, top, left + size, top + size))
        array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if self.mean is not None and self.std is not None:
            array = (array - self.mean) / self.std
        return np.ascontiguousarray(array[np.newaxis], dtype=np.float32)

    def preprocess(self, input: Any) -> InferRequest:
        return InferRequest(inputs={self.input_name or "input": self.pixels(input)})

    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> list[ScoredLabel]:
        if self.output_name is not None:
            if self.output_name not in outputs:
                raise ValueError(f"The response has no output '{self.output_name}'")
            scores = outputs[self.output_name]
        elif len(outputs) == 1:
            scores = next(iter(outputs.values()))
        else:
            raise ValueError("The response has several outputs; set output_name")
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores.size != len(self.space.classes):
            raise ValueError(f"{scores.size} scores for {len(self.space.classes)} classes")
        if self.softmax:
            scores = np.exp(scores - scores.max())
            scores /= scores.sum()
        top = np.argsort(-scores, kind="stable")[: self.top_k]
        return [ScoredLabel(index=int(i), score=float(scores[i]), label=self.space.classes[i].name) for i in top]
