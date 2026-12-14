# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""CIFAR-10 (uoft-cs/cifar10 on the Hugging Face Hub): ten classes, 32x32 images."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, ClassVar

from task_benchmark.impl.data_loader.image_folder import ImageFolderDataLoader

logger = logging.getLogger(__name__)

DATASET_ID = "uoft-cs/cifar10"
#: Folder of the dataset in a Hugging Face ``datasets`` cache.
CACHE_FOLDER = "uoft-cs___cifar10"
DEFAULT_HF_CACHE = ".cache/huggingface"
SPLITS = ("train", "test")

#: Class names in the order of the dataset's ClassLabel, which is the label index.
CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


class Cifar10DataLoader(ImageFolderDataLoader):
    """CIFAR-10, with references in the ``cifar10`` label space.

    The images are read as an image folder, ``<source>/<split>/<class>/<n>.png``.
    When the split folder is missing, ``prepare`` exports it from the Arrow
    files of the Hugging Face ``datasets`` cache in ``hf_cache`` (by default
    ``.cache/huggingface``), and with ``download`` (the default) it first
    downloads the dataset into that cache if it is not there.

    ``split`` is ``test`` (the default) or ``train``; ``val`` is accepted for
    ``test``, which is the evaluation split of CIFAR-10. The PNG bytes are
    exported as stored, so no image is re-encoded.
    """

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})

    def __init__(
        self,
        source: str,
        *,
        split: str | None = "test",
        max_samples: int | None = None,
        seed: int = 0,
        hf_cache: str = DEFAULT_HF_CACHE,
        download: bool = True,
        **options: Any,
    ) -> None:
        split = split or "test"
        if split == "val":
            split = "test"
        if split not in SPLITS:
            raise ValueError("split must be 'train' or 'test'")
        options.setdefault("classes", {name: index for index, name in enumerate(CLASSES)})
        options.setdefault("label_space", "cifar10")
        options.setdefault("dataset_id", DATASET_ID)
        super().__init__(source, split=split, max_samples=max_samples, seed=seed, **options)
        self.hf_cache = Path(hf_cache).expanduser()
        self.download = bool(download)

    def _locate(self) -> None:
        assert self.split is not None
        arrow = find_arrow_file(self.hf_cache, self.split)
        if self.split_root.is_dir():
            if self.revision is None and arrow is not None:
                self.revision = arrow.parent.name
            return
        if arrow is None:
            if not self.download:
                raise FileNotFoundError(
                    f"CIFAR-10 split '{self.split}' is neither in {self.split_root} "
                    f"nor in the Hugging Face cache {self.hf_cache}"
                )
            download_cifar10(self.hf_cache)
            arrow = find_arrow_file(self.hf_cache, self.split)
            if arrow is None:
                raise FileNotFoundError(f"No CIFAR-10 '{self.split}' Arrow file in {self.hf_cache} after download")
        if self.revision is None:
            self.revision = arrow.parent.name  # the commit of the dataset in the cache
        export_split(arrow, self.split_root)


def find_arrow_file(hf_cache: Path, split: str) -> Path | None:
    """The newest ``cifar10-<split>.arrow`` of the dataset in a ``datasets`` cache."""
    root = hf_cache / CACHE_FOLDER
    if not root.is_dir():
        return None
    candidates = sorted(root.glob(f"*/*/*/cifar10-{split}.arrow"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def download_cifar10(hf_cache: Path) -> None:
    """Download the dataset into a Hugging Face ``datasets`` cache."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("Downloading CIFAR-10 needs the 'datasets' package; install the 'huggingface' extra") from exc
    logger.info("Downloading %s into %s", DATASET_ID, hf_cache)
    load_dataset(DATASET_ID, cache_dir=str(hf_cache))


def read_arrow(path: Path) -> Any:
    """Read an Arrow file written by ``datasets`` (IPC stream, or file format)."""
    import pyarrow as pa

    with pa.memory_map(str(path)) as source:
        try:
            return pa.ipc.open_stream(source).read_all()
        except pa.ArrowInvalid:
            source.seek(0)
            return pa.ipc.open_file(source).read_all()


def export_split(arrow: Path, destination: Path) -> int:
    """Write the images of an Arrow file to ``destination/<class>/<n>.png``.

    The export goes to a temporary folder next to ``destination`` and is
    renamed at the end, so an interrupted export leaves no partial split.
    Returns the number of images written.
    """
    table = read_arrow(arrow)
    missing = {"img", "label"} - set(table.column_names)
    if missing:
        raise ValueError(f"{arrow} has no column(s) {', '.join(sorted(missing))}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        for name in CLASSES:
            (staging / name).mkdir()
        count = 0
        for batch in table.to_batches():
            images = batch.column("img").to_pylist()
            labels = batch.column("label").to_pylist()
            for image, label in zip(images, labels):
                if not 0 <= int(label) < len(CLASSES):
                    raise ValueError(f"Label {label} out of range in {arrow}")
                data = image.get("bytes") if isinstance(image, dict) else None
                if not data:
                    raise ValueError(f"Image {count} of {arrow} has no embedded bytes")
                (staging / CLASSES[int(label)] / f"{count:05d}.png").write_bytes(data)
                count += 1
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    logger.info("Exported %d CIFAR-10 images to %s", count, destination)
    return count
