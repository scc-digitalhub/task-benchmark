from __future__ import annotations

import shutil
import tempfile
import tarfile
from pathlib import Path, PurePosixPath
from urllib import request

import torch
from PIL import Image
from torch import Tensor

from task_benchmark.legacy.data_loader.image_classification.base_data_loader import (
    ImageClassificationDataLoader,
)


_DATASET_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
_ARCHIVE_ROOT = "imagenette2-160"
_MAX_ARCHIVE_SIZE = 512 * 1024 * 1024
_MAX_EXTRACTED_SIZE = 2 * 1024 * 1024 * 1024
_SYNSET_LABELS = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}
_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


class ImageNette160ImageClassificationDataLoader(ImageClassificationDataLoader):
    """Load fast.ai's 160px ImageNette classification dataset.

    The dataset is downloaded to ``local_path`` if the selected split is
    missing. Images are returned as RGB CHW float32 tensors in ``[0, 1]``.
    ``class_indices`` maps each ImageNette label to its ImageNet-1K output
    index, allowing evaluation against a pretrained 1000-class classifier.
    """

    def __init__(
        self,
        local_path: str,
        *,
        split: str = "val",
        max_samples: int | None = None,
        download: bool = True,
    ) -> None:
        if not local_path:
            raise ValueError("local_path must not be empty")
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        if type(download) is not bool:
            raise TypeError("download must be a bool")

        super().__init__(
            dataset_id="fastai/imagenette2-160",
            local_path=local_path,
            params={"split": split},
            max_samples=max_samples,
        )
        self.root = Path(local_path).expanduser().resolve()
        self.split = split
        split_root = self.root / split
        if not split_root.is_dir():
            if not download:
                raise FileNotFoundError(
                    f"ImageNette160 split does not exist: {split_root}"
                )
            self._download(self.root)
            split_root = self.root / split
        if not split_root.is_dir():
            raise FileNotFoundError(
                f"ImageNette160 split does not exist: {split_root}"
            )

        class_directories = {
            path.name for path in split_root.iterdir() if path.is_dir()
        }
        if class_directories != set(_SYNSET_LABELS):
            raise ValueError(
                f"Expected the ten ImageNette160 synset directories in {split_root}"
            )

        self.classes = tuple(label for _, label in _SYNSET_LABELS.values())
        self.class_indices = {
            label: class_index
            for class_index, label in _SYNSET_LABELS.values()
        }
        self._samples: list[tuple[str, Path, str]] = []
        self._annotations: dict[str, tuple[str, ...]] = {}
        for synset, (_, label) in _SYNSET_LABELS.items():
            class_root = split_root / synset
            image_paths = sorted(
                path
                for path in class_root.iterdir()
                if path.is_file() and path.suffix.casefold() in _IMAGE_SUFFIXES
            )
            if not image_paths:
                raise ValueError(f"No images found for ImageNette160 class '{synset}'")
            for image_path in image_paths:
                image_id = image_path.relative_to(self.root).as_posix()
                self._samples.append((image_id, image_path, label))
                self._annotations[image_id] = (label,)
        self._index = 0

    @property
    def current_index(self) -> int:
        """Index of the next image to be returned."""
        return self._index

    def labels_for(self, image_id: str) -> tuple[str, ...]:
        """Return the ImageNet class name for a previously yielded image."""
        try:
            return self._annotations[image_id]
        except KeyError as exc:
            raise KeyError(f"No annotations found for image '{image_id}'") from exc

    def next(self) -> tuple[str, Tensor]:
        if self._index >= len(self._samples):
            raise StopIteration

        image_id, image_path, _ = self._samples[self._index]
        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            width, height = image.size
            pixels = torch.frombuffer(
                bytearray(image.tobytes()),
                dtype=torch.uint8,
            )
        image_tensor = (
            pixels.reshape(height, width, 3)
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            .div_(255.0)
        )
        self._index += 1
        return image_id, image_tensor

    @staticmethod
    def _download(root: Path) -> None:
        root.parent.mkdir(parents=True, exist_ok=True)
        if root.exists():
            if not root.is_dir():
                raise NotADirectoryError(f"Dataset path is not a directory: {root}")
            if any(root.iterdir()):
                raise FileNotFoundError(
                    f"ImageNette160 is incomplete at {root}; use an empty directory"
                )
            root.rmdir()

        with tempfile.TemporaryDirectory(
            prefix="imagenette160-",
            dir=root.parent,
        ) as temporary_directory:
            temporary_root = Path(temporary_directory)
            archive_path = temporary_root / "imagenette2-160.tgz"
            total_size = 0
            with request.urlopen(_DATASET_URL, timeout=60.0) as response:
                with archive_path.open("wb") as archive_file:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        total_size += len(chunk)
                        if total_size > _MAX_ARCHIVE_SIZE:
                            raise ValueError(
                                "ImageNette160 archive exceeds the 512 MB size limit"
                            )
                        archive_file.write(chunk)

            extracted_root = temporary_root / "extracted"
            extracted_root.mkdir()
            with tarfile.open(archive_path, mode="r:gz") as archive:
                ImageNette160ImageClassificationDataLoader._extract_safely(
                    archive,
                    extracted_root,
                )

            dataset_root = extracted_root / _ARCHIVE_ROOT
            if not dataset_root.is_dir() or not all(
                (dataset_root / split).is_dir() for split in ("train", "val")
            ):
                raise ValueError(
                    "ImageNette160 archive must contain train and val splits"
                )
            shutil.move(str(dataset_root), str(root))

    @staticmethod
    def _extract_safely(archive: tarfile.TarFile, destination: Path) -> None:
        destination = destination.resolve()
        members = archive.getmembers()
        extracted_size = 0
        for member in members:
            member_path = PurePosixPath(member.name)
            if (
                member_path.is_absolute()
                or "\\" in member.name
                or not member_path.parts
                or any(part in {"", ".", ".."} for part in member_path.parts)
            ):
                raise ValueError("ImageNette160 archive contains an unsafe path")
            if not member.isdir() and not member.isfile():
                raise ValueError(
                    "ImageNette160 archive must contain only regular files and directories"
                )
            target = (destination / Path(*member_path.parts)).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("ImageNette160 archive contains an unsafe path")
            if member.isfile():
                extracted_size += member.size
                if extracted_size > _MAX_EXTRACTED_SIZE:
                    raise ValueError(
                        "ImageNette160 archive exceeds the 2 GB extracted size limit"
                    )

        for member in members:
            target = destination / Path(*PurePosixPath(member.name).parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(
                    f"Could not read ImageNette160 archive member '{member.name}'"
                )
            with source, target.open("xb") as destination_file:
                shutil.copyfileobj(source, destination_file)
