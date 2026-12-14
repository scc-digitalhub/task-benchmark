# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Speech datasets from the Hugging Face Hub, with their reference transcripts."""

from __future__ import annotations

import io
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from task_benchmark.core.data_loader import DataLoader, DatasetInfo, Sample, seeded_order
from task_benchmark.impl.tasks.types import AudioInput

DEFAULT_CACHE = ".cache/huggingface"


class HuggingFaceASRDataLoader(DataLoader[AudioInput, str]):
    """A Hugging Face dataset with an audio column and a transcript column.

    ``source`` is the dataset id on the Hub, such as
    ``hf-internal-testing/librispeech_asr_dummy``; ``split`` defaults to
    ``validation``. The dataset is downloaded to ``cache_dir`` on ``prepare``,
    or read from there when already present.

    Audio is decoded with SoundFile (no TorchCodec or FFmpeg), averaged to mono
    and yielded at its original sampling rate: resampling and chunking for a
    model are the adapter's job. ``work_units`` of a sample is its duration in
    seconds, so the run reports the real-time factor.

    Options:

    - ``config``: the dataset configuration, such as ``clean`` (the ``name``
      argument of ``datasets.load_dataset``);
    - ``cache_dir``: the ``datasets`` cache, ``.cache/huggingface`` by default;
    - ``audio_column`` (``audio``), ``text_column`` (``text``), ``id_column``
      (``id``; without it, ids are ``<split>/<row>``);
    - ``revision``: the dataset revision on the Hub.
    """

    tasks: ClassVar[frozenset[str]] = frozenset({"automatic-speech-recognition"})

    def __init__(
        self,
        source: str,
        *,
        split: str | None = "validation",
        max_samples: int | None = None,
        seed: int = 0,
        **options: Any,
    ) -> None:
        super().__init__(source, split=split or "validation", max_samples=max_samples, seed=seed, **options)
        self.config_name: str | None = options.get("config")
        self.cache_dir = str(Path(options.get("cache_dir") or DEFAULT_CACHE).expanduser())
        self.audio_column: str = options.get("audio_column", "audio")
        self.text_column: str = options.get("text_column", "text")
        self.id_column: str | None = options.get("id_column", "id")
        self.revision: str | None = options.get("revision")
        self._dataset: Any = None
        self._order: list[int] | None = None
        self._cached_revision: str | None = None

    def prepare(self) -> None:
        if self._order is not None:
            return
        try:
            from datasets import Audio, load_dataset
        except ImportError as exc:
            raise ImportError("This loader needs 'datasets' and 'soundfile'; install the 'text-transcription' extra") from exc
        dataset = load_dataset(
            self.source, self.config_name, split=self.split, cache_dir=self.cache_dir, revision=self.revision
        )
        for column in (self.audio_column, self.text_column):
            if column not in dataset.column_names:
                raise ValueError(f"Dataset '{self.source}' has no column '{column}'; columns: {dataset.column_names}")
        if self.id_column is not None and self.id_column not in dataset.column_names:
            self.id_column = None
        # Keep the encoded bytes: decoding is done here, without TorchCodec.
        self._dataset = dataset.cast_column(self.audio_column, Audio(decode=False))
        files = getattr(dataset, "cache_files", None) or []
        if files:
            self._cached_revision = Path(files[0]["filename"]).parent.name
        self._order = seeded_order(list(range(len(dataset))), seed=self.seed, max_samples=self.max_samples)

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(
            id=self.source,
            split=self.split,
            size=len(self._order) if self._order is not None else None,
            revision=self.revision or self._cached_revision,
            seed=self.seed,
            max_samples=self.max_samples,
            extra={"config": self.config_name} if self.config_name else {},
        )

    def __iter__(self) -> Iterator[Sample[AudioInput, str]]:
        self.prepare()
        order = list(self._order or ())
        dataset = self._dataset

        def generate() -> Iterator[Sample[AudioInput, str]]:
            seen: set[str] = set()
            for row_index in order:
                row = dataset[row_index]
                text = row[self.text_column]
                if not isinstance(text, str):
                    raise ValueError(f"Row {row_index}: the transcript is not a string")
                sample_id = str(row[self.id_column]) if self.id_column else f"{self.split}/{row_index}"
                if not sample_id or sample_id in seen:
                    raise ValueError(f"Empty or duplicate sample id '{sample_id}'")
                seen.add(sample_id)
                audio = decode_audio(row[self.audio_column])
                yield Sample(
                    id=sample_id,
                    input=audio,
                    reference=text,
                    work_units=audio.duration_s,
                    meta={"duration_s": audio.duration_s, "row": row_index},
                )

        return generate()


def decode_audio(value: Mapping[str, Any]) -> AudioInput:
    """Decode an undecoded ``datasets`` audio cell (``bytes`` or ``path``) to mono float32."""
    import soundfile

    if not isinstance(value, Mapping):
        raise ValueError("An audio cell must hold encoded bytes or a file path")
    if value.get("bytes"):
        source: Any = io.BytesIO(value["bytes"])
    elif value.get("path"):
        source = value["path"]
    else:
        raise ValueError("An audio cell must hold encoded bytes or a file path")
    data, rate = soundfile.read(source, dtype="float32", always_2d=True)
    waveform = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Audio must hold finite, non-empty samples")
    return AudioInput(waveform=waveform, sampling_rate=int(rate))
