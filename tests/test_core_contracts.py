# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Task, registry, label spaces, evaluators and loaders of the new contract."""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from task_benchmark.core import registry
from task_benchmark.core.data_loader import DatasetInfo, Sample, seeded_order
from task_benchmark.core.evaluator import share, wilson_interval
from task_benchmark.core.labels import LabelSpace, ScoredLabel, get_label_space
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.task import TaskMismatchError, check_component, get_task, task_matches
from task_benchmark.impl.data_loader.image_folder import ImageFolderDataLoader
from task_benchmark.impl.data_loader.imagenette160 import SYNSETS, ImageNette160DataLoader
from task_benchmark.impl.evaluator.top_k import TopKEvaluator

# ----------------------------------------------------------------------
# Task and registry (M2.5, M4.1)
# ----------------------------------------------------------------------


def test_image_classification_task_definition() -> None:
    task = get_task("image-classification")
    assert task.primary_metric == "top1_accuracy"
    assert task.default_evaluators == ("top-k",)
    assert task.work_unit == "image"
    assert task.resolve_parameters({}) == {"top_k": 5}
    assert task.resolve_parameters({"top_k": 3}) == {"top_k": 3}


def test_unknown_task_parameter_is_rejected() -> None:
    with pytest.raises(ValueError, match="threshold"):
        get_task("image-classification").resolve_parameters({"threshold": 0.5})


def test_variant_names_are_covered_by_the_base_name() -> None:
    assert task_matches({"image-segmentation"}, "image-segmentation/semantic")
    assert not task_matches({"image-segmentation/semantic"}, "image-segmentation/panoptic")
    assert task_matches({"image-segmentation/semantic"}, "image-segmentation/semantic")


def test_mismatched_component_is_rejected_at_creation() -> None:
    with pytest.raises(TaskMismatchError, match="automatic-speech-recognition"):
        registry.create("evaluator", "top-k", for_task="automatic-speech-recognition", dataset=DatasetInfo(id="x"))


def test_evaluator_listing_several_tasks_is_accepted_for_each() -> None:
    for task in ("image-classification", "audio-classification"):
        check_component(TopKEvaluator, task, "Evaluator")


def test_unknown_name_lists_available_components() -> None:
    with pytest.raises(registry.UnknownComponentError, match="top-k"):
        registry.resolve("evaluator", "nope")


def test_import_path_creates_a_component_outside_the_registry() -> None:
    evaluator = registry.create(
        "evaluator", "task_benchmark.impl.evaluator.top_k:TopKEvaluator", dataset=DatasetInfo(id="x")
    )
    assert isinstance(evaluator, TopKEvaluator)


def test_task_aliases_resolve() -> None:
    registry.register("task", "image-classification", "task_benchmark.impl.tasks.image_classification:IMAGE_CLASSIFICATION",
                      aliases=("old-image-classification",))
    assert get_task("old-image-classification").name == "image-classification"


# ----------------------------------------------------------------------
# Label spaces (M7.3 groundwork)
# ----------------------------------------------------------------------


def test_imagenet_label_space_resolves_names_and_aliases() -> None:
    space = get_label_space("imagenet-1k")
    assert len(space) == 1000
    assert space.resolve("tench, Tinca tinca") == 0
    assert space.resolve("Tench") == 0
    assert space.resolve("English springer") == 217
    assert space.resolve("chainsaw") == 491
    assert space.resolve("LABEL_701") == 701
    assert space.resolve("not a class") is None


def test_alias_shared_by_two_classes_is_not_guessed() -> None:
    space = LabelSpace.from_names("tiny", ["cat, kitty", "dog, kitty"])
    assert space.resolve("kitty") is None
    assert space.resolve("cat") == 0


# ----------------------------------------------------------------------
# Evaluator (M2.3, M2.11)
# ----------------------------------------------------------------------


def test_wilson_interval_matches_the_design_example() -> None:
    low, high = wilson_interval(405, 500)  # 0.81 on 500 samples
    assert round(low, 2) == 0.77 and round(high, 2) == 0.84
    assert share(0, 0).n == 0


def test_top_k_evaluator_keeps_counters_only() -> None:
    evaluator = TopKEvaluator(dataset=DatasetInfo(id="x"), parameters={"top_k": 5})
    sample = lambda i, ref: Sample(id=str(i), input=None, reference=ref)  # noqa: E731
    evaluator.update(sample(1, (3,)), [ScoredLabel(3, 0.9), ScoredLabel(1, 0.1)])  # top-1 hit
    evaluator.update(sample(2, (1,)), [ScoredLabel(3, 0.9), ScoredLabel(1, 0.1)])  # top-5 hit
    evaluator.update(sample(3, (2,)), [ScoredLabel(None, 0.9, "unknown")])  # unmapped, miss
    evaluator.update(sample(4, (4, 5)), [ScoredLabel(5, 0.9)])  # multi-label reference
    metrics = evaluator.compute()
    assert metrics["top1_accuracy"].value == pytest.approx(0.5)
    assert metrics["top5_accuracy"].value == pytest.approx(0.75)
    assert metrics["unmapped_label_rate"].value == pytest.approx(0.25)
    assert metrics["top1_accuracy"].n == 4 and metrics["top1_accuracy"].interval is not None
    state = {k: v for k, v in vars(evaluator).items() if k not in ("dataset", "parameters", "options")}
    assert all(isinstance(v, int) for v in state.values())


# ----------------------------------------------------------------------
# Loaders (M1.1, M2.2)
# ----------------------------------------------------------------------


def test_seeded_order_is_stratified_and_reproducible() -> None:
    items = list(range(1000))
    classes = [i // 100 for i in items]  # listed class by class, as on disk
    first = seeded_order(items, seed=7, max_samples=150, stratify_by=classes)
    assert first == seeded_order(items, seed=7, max_samples=150, stratify_by=classes)
    assert first != seeded_order(items, seed=8, max_samples=150, stratify_by=classes)
    assert Counter(i // 100 for i in first) == {c: 15 for c in range(10)}


def _jpeg(color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _image_tree(root: Path, folders: list[str], per_class: int) -> None:
    for position, folder in enumerate(folders):
        directory = root / folder
        directory.mkdir(parents=True)
        for index in range(per_class):
            (directory / f"{index:03}.JPEG").write_bytes(_jpeg((position * 20, index, 0)))


def test_imagenette_loader_covers_all_classes_and_is_reiterable(tmp_path: Path) -> None:
    _image_tree(tmp_path / "val", list(SYNSETS), per_class=6)
    loader = ImageNette160DataLoader(str(tmp_path), split="val", max_samples=20, seed=3, download=False)
    loader.prepare()
    first = list(loader)
    second = list(loader)
    assert [s.id for s in first] == [s.id for s in second]
    assert len(first) == 20
    assert {s.reference[0] for s in first} == set(SYNSETS.values())
    assert loader.info.label_space == "imagenet-1k" and loader.info.size == 20
    assert first[0].input.to_array().shape == (6, 8, 3)  # original size, decoded only on request
    assert all(s.work_units == 1.0 for s in first)


def test_imagenette_missing_split_fails_without_download(tmp_path: Path) -> None:
    loader = ImageNette160DataLoader(str(tmp_path / "missing"), download=False)
    with pytest.raises(FileNotFoundError):
        loader.prepare()


def test_image_folder_resolves_folders_in_a_label_space(tmp_path: Path) -> None:
    _image_tree(tmp_path, ["tench", "goldfish"], per_class=2)
    loader = ImageFolderDataLoader(str(tmp_path), label_space="imagenet-1k")
    assert sorted(s.reference for s in loader) == [(0,), (0,), (1,), (1,)]


def test_load_config_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="warm_up"):
        LoadConfig.from_dict({"warm_up": 3})
    with pytest.raises(ValueError):
        LoadConfig(pattern="sequential", concurrency=4)
