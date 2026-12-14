# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")

from task_benchmark.core.labels import get_label_space  # noqa: E402
from task_benchmark.core.registry import create  # noqa: E402
from task_benchmark.impl.data_loader.cifar10 import CACHE_FOLDER, CLASSES, Cifar10DataLoader  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n"


def write_cache(hf_cache: Path, split: str = "test", per_class: int = 3) -> Path:
    """A ``datasets``-style cache holding one CIFAR-10 split as an Arrow stream."""
    folder = hf_cache / CACHE_FOLDER / "plain_text" / "0.0.0" / "abc123"
    folder.mkdir(parents=True)
    labels = [label for _ in range(per_class) for label in range(len(CLASSES))]
    images = [{"bytes": PNG + bytes([n]), "path": None} for n in range(len(labels))]
    table = pa.table(
        {
            "img": pa.array(images, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            "label": pa.array(labels, type=pa.int64()),
        }
    )
    path = folder / f"cifar10-{split}.arrow"
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table)
    return path


def test_exports_the_split_and_yields_stratified_samples(tmp_path: Path) -> None:
    hf_cache = tmp_path / "hf"
    write_cache(hf_cache)
    loader = Cifar10DataLoader(str(tmp_path / "cifar10"), hf_cache=str(hf_cache), max_samples=20, download=False)
    loader.prepare()

    assert sorted(p.name for p in (tmp_path / "cifar10" / "test").iterdir()) == sorted(CLASSES)
    samples = list(loader)
    assert len(samples) == 20
    assert Counter(s.reference[0] for s in samples) == {index: 2 for index in range(10)}
    for sample in samples:
        assert sample.input.data.startswith(PNG)
        assert sample.meta["class"] == CLASSES[sample.reference[0]]
    info = loader.info
    assert (info.id, info.split, info.label_space, info.revision) == ("uoft-cs/cifar10", "test", "cifar10", "abc123")
    assert list(loader) == samples  # re-iterable, same order


def test_val_is_the_test_split_and_existing_folders_are_reused(tmp_path: Path) -> None:
    hf_cache = tmp_path / "hf"
    write_cache(hf_cache)
    first = Cifar10DataLoader(str(tmp_path / "c"), split="val", hf_cache=str(hf_cache), download=False)
    first.prepare()
    assert first.split == "test"
    (hf_cache / CACHE_FOLDER).rename(tmp_path / "gone")  # the cache is no longer needed
    second = Cifar10DataLoader(str(tmp_path / "c"), hf_cache=str(hf_cache), download=False)
    assert len(list(second)) == 30


def test_missing_split_without_download(tmp_path: Path) -> None:
    loader = Cifar10DataLoader(str(tmp_path / "c"), split="train", hf_cache=str(tmp_path / "hf"), download=False)
    with pytest.raises(FileNotFoundError):
        loader.prepare()
    assert not (tmp_path / "c" / "train").exists()


def test_rejects_an_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Cifar10DataLoader(str(tmp_path), split="dev")


def test_registry_and_label_space(tmp_path: Path) -> None:
    loader = create("data_loader", "cifar10", for_task="image-classification", source=str(tmp_path))
    assert isinstance(loader, Cifar10DataLoader)
    space = get_label_space("cifar10")
    assert [space.resolve(name) for name in CLASSES] == list(range(10))
    assert space.resolve("car") == 1
    assert space.resolve("LABEL_9") == 9
