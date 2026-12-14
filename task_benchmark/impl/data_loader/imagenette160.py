# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""fast.ai ImageNette, 160 px: ten ImageNet classes (licence Apache-2.0)."""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from urllib import request

from task_benchmark.impl.data_loader.image_folder import ImageFolderDataLoader

DATASET_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
ARCHIVE_ROOT = "imagenette2-160"
MAX_ARCHIVE_SIZE = 512 * 1024 * 1024
MAX_EXTRACTED_SIZE = 2 * 1024 * 1024 * 1024

#: ImageNette synset folders and their ImageNet-1k class indices.
SYNSETS: dict[str, int] = {
    "n01440764": 0,  # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}


class ImageNette160DataLoader(ImageFolderDataLoader):
    """ImageNette 160 px, with references in the ``imagenet-1k`` label space.

    ``source`` is the local directory of the dataset. With ``download`` (the
    default) a missing split is downloaded there on ``prepare``. Images are
    yielded as stored; with ``max_samples`` the seeded, class-stratified order
    keeps every class represented.
    """

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification"})

    def __init__(
        self,
        source: str,
        *,
        split: str | None = "val",
        max_samples: int | None = None,
        seed: int = 0,
        download: bool = True,
        **options: Any,
    ) -> None:
        split = split or "val"
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        options.setdefault("classes", SYNSETS)
        options.setdefault("label_space", "imagenet-1k")
        options.setdefault("dataset_id", "fastai/imagenette2-160")
        options.setdefault("revision", ARCHIVE_ROOT)
        super().__init__(source, split=split, max_samples=max_samples, seed=seed, **options)
        self.download = bool(download)

    def _locate(self) -> None:
        if self.split_root.is_dir():
            return
        if not self.download:
            raise FileNotFoundError(f"ImageNette160 split does not exist: {self.split_root}")
        download_imagenette(self.root.resolve())
        folders = {p.name for p in self.split_root.iterdir() if p.is_dir()}
        if folders != set(SYNSETS):
            raise ValueError(f"Expected the ten ImageNette synset folders in {self.split_root}")


def download_imagenette(root: Path, url: str = DATASET_URL) -> None:
    """Download and safely extract the archive into ``root``."""
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        if not root.is_dir():
            raise NotADirectoryError(f"Dataset path is not a directory: {root}")
        if any(root.iterdir()):
            raise FileNotFoundError(f"ImageNette160 is incomplete at {root}; use an empty directory")
        root.rmdir()

    with tempfile.TemporaryDirectory(prefix="imagenette160-", dir=root.parent) as temporary:
        temporary_root = Path(temporary)
        archive_path = temporary_root / "imagenette2-160.tgz"
        total = 0
        with request.urlopen(url, timeout=60.0) as response, archive_path.open("wb") as archive_file:
            while chunk := response.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_ARCHIVE_SIZE:
                    raise ValueError("ImageNette160 archive exceeds the 512 MB size limit")
                archive_file.write(chunk)
        extracted = temporary_root / "extracted"
        extracted.mkdir()
        with tarfile.open(archive_path, mode="r:gz") as archive:
            _extract_safely(archive, extracted)
        dataset_root = extracted / ARCHIVE_ROOT
        if not all((dataset_root / split).is_dir() for split in ("train", "val")):
            raise ValueError("ImageNette160 archive must contain train and val splits")
        shutil.move(str(dataset_root), str(root))


def _extract_safely(archive: tarfile.TarFile, destination: Path) -> None:
    destination = destination.resolve()
    members = archive.getmembers()
    extracted = 0
    for member in members:
        path = PurePosixPath(member.name)
        if (
            path.is_absolute()
            or "\\" in member.name
            or not path.parts
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise ValueError("ImageNette160 archive contains an unsafe path")
        if not member.isdir() and not member.isfile():
            raise ValueError("ImageNette160 archive must contain only regular files and directories")
        if not (destination / Path(*path.parts)).resolve().is_relative_to(destination):
            raise ValueError("ImageNette160 archive contains an unsafe path")
        if member.isfile():
            extracted += member.size
            if extracted > MAX_EXTRACTED_SIZE:
                raise ValueError("ImageNette160 archive exceeds the 2 GB extracted size limit")
    for member in members:
        target = destination / Path(*PurePosixPath(member.name).parts)
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        source = archive.extractfile(member)
        if source is None:
            raise ValueError(f"Could not read ImageNette160 archive member '{member.name}'")
        with source, target.open("xb") as output:
            shutil.copyfileobj(source, output)
