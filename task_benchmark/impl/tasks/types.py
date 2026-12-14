# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Input and reference types shared by tasks."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image as PILImage


@dataclass(frozen=True)
class ImageInput:
    """An encoded image at its original size.

    Loaders do no model-specific work: the bytes are passed on as read, and a
    task-level service decodes them itself. Tensor-level adapters decode with
    :meth:`to_pil` or :meth:`to_array`.
    """

    data: bytes = field(repr=False)
    format: str | None = None  # "jpeg", "png", ...

    def to_pil(self) -> PILImage.Image:
        from PIL import Image

        with Image.open(io.BytesIO(self.data)) as image:
            return image.convert("RGB")

    def to_array(self) -> np.ndarray:
        """RGB pixels as an ``HWC`` ``uint8`` array."""
        import numpy as np

        return np.asarray(self.to_pil(), dtype=np.uint8)


@dataclass(frozen=True)
class AudioInput:
    """A mono waveform at its original sampling rate.

    Loaders decode the audio but do no model-specific work: resampling and
    chunking to what a model expects are the adapter's job.
    """

    waveform: np.ndarray = field(repr=False)  # float32, one dimension, roughly in [-1, 1]
    sampling_rate: int

    def __post_init__(self) -> None:
        if self.waveform.ndim != 1:
            raise ValueError("waveform must be mono: one dimension")
        if self.sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive")

    @property
    def duration_s(self) -> float:
        return len(self.waveform) / self.sampling_rate


#: The reference of a classification sample: one or more class indices.
ClassReference = tuple[int, ...]


def as_class_reference(value: Any) -> ClassReference:
    if isinstance(value, int):
        return (value,)
    return tuple(int(v) for v in value)
