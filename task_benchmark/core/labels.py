# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Label spaces and scored labels (design section 5.3).

A label space is a named, ordered list of classes. Each class has a canonical
name and accepted aliases. Loaders emit references as indices of a label
space; adapters resolve the label text a service returns to the same indices.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class ScoredLabel:
    """One entry of a ranked classification prediction."""

    index: int | None  # position in the label space; None when unresolved
    score: float
    label: str | None = None  # the text the service returned


@dataclass(frozen=True)
class LabelClass:
    name: str
    aliases: tuple[str, ...] = ()


_INDEX_LABEL = re.compile(r"^(?:label[_ ]?)?(\d+)$")


def normalize_label(text: str) -> str:
    """Case, underscores and whitespace do not distinguish labels."""
    return " ".join(text.replace("_", " ").casefold().split())


@dataclass(frozen=True)
class LabelSpace:
    name: str
    classes: tuple[LabelClass, ...]
    _lookup: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        exact: dict[str, int] = {}
        alias_hits: dict[str, set[int]] = {}
        for index, cls in enumerate(self.classes):
            exact.setdefault(normalize_label(cls.name), index)
            for alias in (cls.name, *cls.aliases):
                alias_hits.setdefault(normalize_label(alias), set()).add(index)
        lookup = {
            alias: next(iter(indices))
            for alias, indices in alias_hits.items()
            if len(indices) == 1
        }
        # The full name of a class wins over an alias shared by several classes.
        lookup.update(exact)
        object.__setattr__(self, "_lookup", lookup)

    def __len__(self) -> int:
        return len(self.classes)

    @classmethod
    def from_names(cls, name: str, entries: Iterable[str], *, separator: str = ", ") -> LabelSpace:
        """Build from strings such as ``"tench, Tinca tinca"``.

        The full string and each part split on ``separator`` are accepted;
        the first part is the canonical name.
        """
        classes = []
        for entry in entries:
            parts = tuple(p.strip() for p in entry.split(separator) if p.strip())
            classes.append(LabelClass(name=parts[0] if parts else entry, aliases=(entry, *parts[1:])))
        return cls(name=name, classes=tuple(classes))

    def name_of(self, index: int) -> str:
        return self.classes[index].name

    def resolve(self, text: str | None) -> int | None:
        """Return the index of the class named ``text``, or None.

        ``LABEL_12`` and ``12`` resolve to index 12, as returned by models
        without class names.
        """
        if text is None:
            return None
        key = normalize_label(str(text))
        index = self._lookup.get(key)
        if index is not None:
            return index
        match = _INDEX_LABEL.match(key)
        if match:
            candidate = int(match.group(1))
            if 0 <= candidate < len(self.classes):
                return candidate
        return None

    def resolve_all(self, labels: Sequence[tuple[str | None, float]]) -> list[ScoredLabel]:
        return [ScoredLabel(index=self.resolve(text), score=float(score), label=text) for text, score in labels]


_REGISTRY: dict[str, LabelSpace] = {}
_LOCK = threading.Lock()


def register_label_space(space: LabelSpace) -> None:
    with _LOCK:
        _REGISTRY[space.name] = space


def load_label_space_file(path: str | Path) -> LabelSpace:
    """Load a label space from a JSON file with ``name`` and ``classes``."""
    with Path(path).open(encoding="utf-8") as source:
        return _from_document(json.load(source))


def _from_document(document: Mapping[str, object]) -> LabelSpace:
    name = str(document["name"])
    entries = document["classes"]
    if not isinstance(entries, list):
        raise ValueError(f"Label space '{name}' must list its classes")
    return LabelSpace.from_names(name, [str(e) for e in entries])


def get_label_space(name: str) -> LabelSpace:
    """Return a registered label space, loading a built-in one on first use."""
    with _LOCK:
        space = _REGISTRY.get(name)
        if space is not None:
            return space
        resource = resources.files("task_benchmark.core.label_spaces").joinpath(f"{name}.json")
        if not resource.is_file():
            available = sorted(
                set(_REGISTRY)
                | {
                    entry.name.removesuffix(".json")
                    for entry in resources.files("task_benchmark.core.label_spaces").iterdir()
                    if entry.name.endswith(".json")
                }
            )
            raise KeyError(f"Unknown label space '{name}'. Available: {', '.join(available)}")
        space = _from_document(json.loads(resource.read_text(encoding="utf-8")))
        _REGISTRY[name] = space
        return space
