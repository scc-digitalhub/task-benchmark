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


#: The reference of a classification sample: one or more class indices.
ClassReference = tuple[int, ...]


def as_class_reference(value: Any) -> ClassReference:
    if isinstance(value, int):
        return (value,)
    return tuple(int(v) for v in value)
