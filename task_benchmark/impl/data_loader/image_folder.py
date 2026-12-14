# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Image classification datasets stored as one folder per class."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from task_benchmark.core.data_loader import DataLoader, DatasetInfo, Sample, seeded_order
from task_benchmark.core.labels import get_label_space
from task_benchmark.impl.tasks.types import ClassReference, ImageInput

IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
_FORMATS = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".bmp": "bmp", ".webp": "webp"}


@dataclass(frozen=True)
class _Entry:
    id: str
    path: Path
    class_dir: str
    index: int


class ImageFolderDataLoader(DataLoader[ImageInput, ClassReference]):
    """Images under ``<source>/<split>/<class>/``, or ``<source>/<class>/`` without a split.

    The class index of a folder comes from ``classes`` (folder name to index)
    when given, otherwise from the folder name resolved in ``label_space``,
    otherwise from the sorted order of the folders. The order is a seeded
    permutation stratified by class, cut to ``max_samples``.

    Options: ``classes``, ``label_space``, ``dataset_id``, ``revision``.
    """

    tasks: ClassVar[frozenset[str]] = frozenset({"image-classification", "zero-shot-image-classification"})

    def __init__(
        self,
        source: str,
        *,
        split: str | None = None,
        max_samples: int | None = None,
        seed: int = 0,
        **options: Any,
    ) -> None:
        super().__init__(source, split=split, max_samples=max_samples, seed=seed, **options)
        self.root = Path(source).expanduser()
        self.classes: Mapping[str, int] | None = options.get("classes")
        self.label_space: str | None = options.get("label_space")
        self.dataset_id: str = options.get("dataset_id") or self.root.name
        self.revision: str | None = options.get("revision")
        self._entries: list[_Entry] | None = None

    @property
    def split_root(self) -> Path:
        return self.root / self.split if self.split else self.root

    def prepare(self) -> None:
        if self._entries is not None:
            return
        self._locate()
        root = self.split_root
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset split does not exist: {root}")
        class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
        if not class_dirs:
            raise ValueError(f"No class folders found in {root}")
        indices = self._class_indices([p.name for p in class_dirs])
        entries: list[_Entry] = []
        for class_dir in class_dirs:
            images = sorted(
                p for p in class_dir.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES
            )
            if not images:
                raise ValueError(f"No images found in class folder {class_dir}")
            for path in images:
                entries.append(
                    _Entry(
                        id=path.relative_to(self.root).as_posix(),
                        path=path,
                        class_dir=class_dir.name,
                        index=indices[class_dir.name],
                    )
                )
        self._entries = seeded_order(
            entries,
            seed=self.seed,
            max_samples=self.max_samples,
            stratify_by=[e.class_dir for e in entries],
        )

    def _locate(self) -> None:
        """Hook for subclasses that download the data before indexing."""

    def _class_indices(self, folders: list[str]) -> dict[str, int]:
        if self.classes is not None:
            missing = sorted(set(folders) - set(self.classes))
            if missing:
                raise ValueError(f"Class folders without an index: {', '.join(missing)}")
            return {name: int(self.classes[name]) for name in folders}
        if self.label_space is not None:
            space = get_label_space(self.label_space)
            resolved = {name: space.resolve(name) for name in folders}
            unresolved = sorted(name for name, index in resolved.items() if index is None)
            if unresolved:
                raise ValueError(
                    f"Class folders not found in label space '{self.label_space}': {', '.join(unresolved)}"
                )
            return {name: int(index) for name, index in resolved.items()}  # type: ignore[arg-type]
        return {name: position for position, name in enumerate(folders)}

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            id=self.dataset_id,
            split=self.split,
            size=len(self._entries) if self._entries is not None else None,
            revision=self.revision,
            label_space=self.label_space,
            seed=self.seed,
            max_samples=self.max_samples,
        )

    def __iter__(self) -> Iterator[Sample[ImageInput, ClassReference]]:
        self.prepare()
        entries = list(self._entries or ())

        def generate() -> Iterator[Sample[ImageInput, ClassReference]]:
            for entry in entries:
                yield Sample(
                    id=entry.id,
                    input=ImageInput(data=entry.path.read_bytes(), format=_FORMATS.get(entry.path.suffix.casefold())),
                    reference=(entry.index,),
                    work_units=1.0,
                    meta={"class": entry.class_dir},
                )

        return generate()
