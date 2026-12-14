# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Samples and data loaders (design section 5.2)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar, Generic, TypeVar

InputT = TypeVar("InputT")
RefT = TypeVar("RefT")
KeyT = TypeVar("KeyT")


@dataclass(frozen=True)
class Sample(Generic[InputT, RefT]):
    """One dataset item. Ground truth travels with the sample."""

    id: str
    input: InputT
    reference: RefT
    work_units: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetInfo:
    """What a loader serves: identifier, revision, split, size, label space."""

    id: str
    split: str | None = None
    size: int | None = None
    revision: str | None = None
    label_space: str | None = None
    seed: int = 0
    max_samples: int | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["extra"] = dict(self.extra)
        return data


class DataLoader(ABC, Generic[InputT, RefT]):
    """Prepares a dataset and yields complete samples.

    Every loader has the same constructor shape, so it can be created from a
    name and options. A loader is re-iterable: two iterations give the same
    samples in the same order.
    """

    tasks: ClassVar[frozenset[str]] = frozenset()

    def __init__(
        self,
        source: str,
        *,
        split: str | None = None,
        max_samples: int | None = None,
        seed: int = 0,
        **options: Any,
    ) -> None:
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
            raise ValueError("max_samples must be a positive integer or None")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        self.source = source
        self.split = split
        self.max_samples = max_samples
        self.seed = seed
        self.options = dict(options)

    def prepare(self) -> None:
        """Download or locate the data. Idempotent."""

    @property
    @abstractmethod
    def info(self) -> DatasetInfo:
        """Identifier, revision, split, size, label space."""

    @abstractmethod
    def __iter__(self) -> Iterator[Sample[InputT, RefT]]:
        """Return a fresh iterator each time."""

    def __len__(self) -> int:
        size = self.info.size
        if size is None:
            raise TypeError(f"{type(self).__name__} does not know its size")
        return size


def seeded_order(
    items: Sequence[KeyT],
    *,
    seed: int,
    max_samples: int | None = None,
    stratify_by: Sequence[Hashable] | None = None,
) -> list[KeyT]:
    """Return a seeded permutation of ``items`` cut to ``max_samples``.

    With ``stratify_by`` (one class per item), classes are interleaved so that
    every prefix of the order is balanced across classes: 150 samples of a
    ten-class dataset hold 15 of each class.
    """
    rng = random.Random(seed)
    if stratify_by is None:
        order = list(items)
        rng.shuffle(order)
    else:
        if len(stratify_by) != len(items):
            raise ValueError("stratify_by must have one class per item")
        groups: dict[Hashable, list[KeyT]] = {}
        for item, cls in zip(items, stratify_by):
            groups.setdefault(cls, []).append(item)
        keys = sorted(groups, key=repr)
        rng.shuffle(keys)
        for key in keys:
            rng.shuffle(groups[key])
        order = []
        depth = max((len(g) for g in groups.values()), default=0)
        for position in range(depth):
            for key in keys:
                group = groups[key]
                if position < len(group):
                    order.append(group[position])
    if max_samples is not None:
        order = order[:max_samples]
    return order
