from __future__ import annotations

import importlib.util
import sys
import tarfile
import tempfile
import types
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMPL_DIR = PROJECT_ROOT / "task_benchmark" / "legacy"
DATA_LOADER_DIR = IMPL_DIR / "data_loader"
IMAGE_CLASSIFICATION_DIR = DATA_LOADER_DIR / "image_classification"
SYNSETS = (
    "n01440764",
    "n02102040",
    "n02979186",
    "n03000684",
    "n03028079",
    "n03394916",
    "n03417042",
    "n03425413",
    "n03445777",
    "n03888257",
)


def load_imagenette160_data_loader():
    package_paths = {
        "task_benchmark": PROJECT_ROOT / "task_benchmark",
        "task_benchmark.legacy": IMPL_DIR,
        "task_benchmark.legacy.data_loader": DATA_LOADER_DIR,
        "task_benchmark.legacy.data_loader.image_classification": (
            IMAGE_CLASSIFICATION_DIR
        ),
    }
    package_modules = {}
    for package_name, package_path in package_paths.items():
        package_module = types.ModuleType(package_name)
        package_module.__path__ = [str(package_path)]
        package_modules[package_name] = package_module

    base_module_name = "task_benchmark.legacy.data_loader.data_loader"
    base_spec = importlib.util.spec_from_file_location(
        base_module_name,
        DATA_LOADER_DIR / "data_loader.py",
    )
    image_base_name = (
        "task_benchmark.legacy.data_loader.image_classification.base_data_loader"
    )
    image_base_spec = importlib.util.spec_from_file_location(
        image_base_name,
        IMAGE_CLASSIFICATION_DIR / "base_data_loader.py",
    )
    loader_spec = importlib.util.spec_from_file_location(
        "imagenette160_image_loader_under_test",
        IMAGE_CLASSIFICATION_DIR / "imagenette160.py",
    )
    if any(
        spec is None or spec.loader is None
        for spec in (base_spec, image_base_spec, loader_spec)
    ):
        raise RuntimeError("Could not load ImageNette160 DataLoader modules")

    base_module = importlib.util.module_from_spec(base_spec)
    image_base_module = importlib.util.module_from_spec(image_base_spec)
    loader_module = importlib.util.module_from_spec(loader_spec)
    with patch.dict(sys.modules, package_modules):
        sys.modules[base_module_name] = base_module
        base_spec.loader.exec_module(base_module)
        sys.modules[image_base_name] = image_base_module
        image_base_spec.loader.exec_module(image_base_module)
        loader_spec.loader.exec_module(loader_module)
    return loader_module


imagenette160_module = load_imagenette160_data_loader()
ImageNette160ImageClassificationDataLoader = (
    imagenette160_module.ImageNette160ImageClassificationDataLoader
)


class ImageNette160ImageClassificationDataLoaderTests(unittest.TestCase):
    def create_split(self, root: Path, split: str) -> None:
        for index, synset in enumerate(SYNSETS):
            class_root = root / split / synset
            class_root.mkdir(parents=True)
            Image.new("RGB", (2, 1), color=(index * 20, 0, 0)).save(
                class_root / "sample.png"
            )

    def create_archive(self) -> bytes:
        image = BytesIO()
        Image.new("RGB", (1, 1), color=(255, 0, 0)).save(image, format="PNG")
        archive_data = BytesIO()
        with tarfile.open(fileobj=archive_data, mode="w:gz") as archive:
            for split in ("train", "val"):
                for synset in SYNSETS:
                    image_path = f"imagenette2-160/{split}/{synset}/sample.png"
                    info = tarfile.TarInfo(image_path)
                    info.size = len(image.getvalue())
                    archive.addfile(info, BytesIO(image.getvalue()))
        return archive_data.getvalue()

    def test_reads_validation_images_and_maps_imagenet_indices(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self.create_split(root, "val")
            loader = ImageNette160ImageClassificationDataLoader(
                str(root),
                download=False,
                max_samples=1,
            )

            image_id, image = next(loader)

            self.assertEqual(loader.dataset_id, "fastai/imagenette2-160")
            self.assertEqual(image_id, "val/n01440764/sample.png")
            self.assertEqual(loader.labels_for(image_id), ("tench",))
            self.assertEqual(loader.class_indices["English springer"], 217)
            self.assertEqual(loader.class_indices["parachute"], 701)
            self.assertEqual(tuple(image.shape), (3, 1, 2))
            self.assertEqual(image.dtype, torch.float32)
            torch.testing.assert_close(image[:, 0, 0], torch.tensor([0.0, 0.0, 0.0]))
            with self.assertRaises(StopIteration):
                next(loader)

    def test_downloads_and_caches_official_split_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "imagenette160"
            with patch.object(
                imagenette160_module.request,
                "urlopen",
                return_value=BytesIO(self.create_archive()),
            ) as urlopen:
                loader = ImageNette160ImageClassificationDataLoader(str(root))

            urlopen.assert_called_once_with(
                imagenette160_module._DATASET_URL,
                timeout=60.0,
            )
            self.assertTrue((root / "train").is_dir())
            self.assertEqual(len(loader._samples), 10)
            self.assertEqual(
                loader.labels_for("val/n03888257/sample.png"),
                ("parachute",),
            )

    def test_yields_one_hundred_distinct_validation_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            for class_index, synset in enumerate(SYNSETS):
                class_root = root / "val" / synset
                class_root.mkdir(parents=True)
                for image_index in range(10):
                    Image.new(
                        "RGB",
                        (1, 1),
                        color=(class_index * 20, image_index, 0),
                    ).save(class_root / f"sample-{image_index}.png")
            loader = ImageNette160ImageClassificationDataLoader(
                str(root),
                download=False,
                max_samples=100,
            )

            image_ids = [image_id for image_id, _ in loader]

            self.assertEqual(len(image_ids), 100)
            self.assertEqual(len(set(image_ids)), 100)

    def test_rejects_unsafe_archive_paths(self) -> None:
        archive_data = BytesIO()
        with tarfile.open(fileobj=archive_data, mode="w:gz") as archive:
            info = tarfile.TarInfo("imagenette2-160/../escape.txt")
            info.size = 0
            archive.addfile(info, BytesIO())

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "imagenette160"
            with patch.object(
                imagenette160_module.request,
                "urlopen",
                return_value=BytesIO(archive_data.getvalue()),
            ):
                with self.assertRaisesRegex(ValueError, "unsafe path"):
                    ImageNette160ImageClassificationDataLoader(str(root))

            self.assertFalse((Path(temporary_directory) / "escape.txt").exists())


if __name__ == "__main__":
    unittest.main()
