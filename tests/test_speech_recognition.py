# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import io
import math

import numpy as np
import pytest

import fakes
from task_benchmark.core.data_loader import DatasetInfo, Sample
from task_benchmark.core.deployment import Target
from task_benchmark.core.load import LoadConfig
from task_benchmark.core.registry import create
from task_benchmark.core.result import validate_document
from task_benchmark.core.runner import BenchmarkCase, ComponentRef, DatasetSpec, ModelSpec, RuntimeSpec, run_case
from task_benchmark.core.task import get_task
from task_benchmark.impl.evaluator.text_normalizers import get_normalizer, normalize_basic
from task_benchmark.impl.evaluator.wer import WEREvaluator, edit_counts
from task_benchmark.impl.invoker.audio import resample, split_chunks
from task_benchmark.impl.invoker.task_inference import TaskInferenceAdapter
from task_benchmark.impl.tasks.types import AudioInput

DATASET = DatasetInfo(id="speech")


def sample(reference: str, i: int = 0) -> Sample[AudioInput, str]:
    return Sample(id=str(i), input=AudioInput(np.zeros(16, dtype=np.float32), 16000), reference=reference)


# ----------------------------------------------------------------------
# Task
# ----------------------------------------------------------------------


def test_task_and_its_old_name() -> None:
    task = get_task("text-transcription")
    assert task.name == "automatic-speech-recognition"
    assert task.primary_metric == "wer" and task.work_unit == "audio_second"
    assert task.resolve_parameters({"language": "en"}) == {"language": "en", "return_timestamps": False}
    with pytest.raises(ValueError):
        task.resolve_parameters({"lang": "en"})


# ----------------------------------------------------------------------
# Word error rate
# ----------------------------------------------------------------------


def test_edit_counts_by_hand() -> None:
    counts = edit_counts("a b c d".split(), "a x c d e".split())
    assert (counts.substitutions, counts.deletions, counts.insertions, counts.reference_length) == (1, 0, 1, 4)
    counts = edit_counts("a b c".split(), "a c".split())
    assert (counts.substitutions, counts.deletions, counts.insertions) == (0, 1, 0)
    counts = edit_counts([], "a b".split())
    assert (counts.insertions, counts.reference_length) == (2, 0)
    assert edit_counts("kitten", "sitting").errors == 3


def test_corpus_wer_weights_words_and_mean_sample_wer_weights_clips() -> None:
    evaluator = WEREvaluator(dataset=DATASET, parameters={"language": "en"})
    evaluator.update(sample("a b c d", 0), "a b c d")
    evaluator.update(sample("a b", 1), "a")
    metrics = evaluator.compute()
    assert metrics["wer"].value == pytest.approx(1 / 6)
    assert metrics["mean_sample_wer"].value == pytest.approx(0.25)
    assert metrics["deletion_rate"].value == pytest.approx(1 / 6)
    assert metrics["insertion_rate"].value == metrics["substitution_rate"].value == 0
    assert metrics["wer"].n == 2


def test_normalization_is_part_of_the_configuration() -> None:
    basic = WEREvaluator(dataset=DATASET, parameters={"language": "en"})
    raw = WEREvaluator(dataset=DATASET, parameters={"language": "en"}, normalizer="none")
    for evaluator in (basic, raw):
        evaluator.update(sample("HE DIDN'T GO"), "He didn't go.")
    assert basic.compute()["wer"].value == 0
    assert raw.compute()["wer"].value == 1  # every word differs in case or punctuation
    assert basic.settings() == {"normalizer": "basic", "language": "en"}
    assert raw.settings()["normalizer"] == "none"


def test_basic_normalizer() -> None:
    assert normalize_basic("  Hello, World!  Didn’t it — rain?") == "hello world didnt it rain"
    assert get_normalizer("none")("a   b ") == "a b"


def test_a_normalizer_for_another_language_is_rejected() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        WEREvaluator(dataset=DATASET, parameters={"language": "it"}, normalizer="whisper-english")
    with pytest.raises(ValueError, match="Unknown normalizer"):
        WEREvaluator(dataset=DATASET, parameters={}, normalizer="fancy")


def test_custom_normalizer_by_import_path() -> None:
    evaluator = WEREvaluator(dataset=DATASET, parameters={}, normalizer="string:capwords")
    evaluator.update(sample("Hello World"), "hello world")
    assert evaluator.compute()["wer"].value == 0


# ----------------------------------------------------------------------
# Resampling and chunking in the adapter
# ----------------------------------------------------------------------


def test_resample_changes_the_length_by_the_rate_ratio() -> None:
    waveform = np.sin(np.linspace(0, 100, 44100)).astype(np.float32)
    out = resample(waveform, 44100, 16000)
    assert len(out) == 16000 and out.dtype == np.float32


def test_chunks_cover_the_audio_and_cut_in_a_pause() -> None:
    rate = 1000
    rng = np.random.default_rng(0)
    waveform = rng.uniform(-1, 1, 70 * rate).astype(np.float32)
    waveform[28_900:29_100] = 0.0  # a pause just before the 30 s limit
    chunks = split_chunks(waveform, rate, chunk_length_s=30)
    assert all(len(c) <= 30 * rate for c in chunks)
    assert np.array_equal(np.concatenate(chunks), waveform)
    assert 28_900 <= len(chunks[0]) <= 29_100
    assert split_chunks(waveform, rate, chunk_length_s=0) == [waveform]


def test_adapter_resamples_chunks_and_sends_the_language() -> None:
    adapter = TaskInferenceAdapter(task="automatic-speech-recognition", parameters={"language": "en"})
    request = adapter.preprocess(AudioInput(np.zeros(8000 * 65, dtype=np.float32), 8000))
    assert request.parameters["sample_rate"] == 16000 and request.parameters["language"] == "en"
    chunks = request.inputs["audio"]
    assert len(chunks) == 3
    assert sum(len(c) for c in chunks) == 16000 * 65 * 4  # float32 at 16 kHz

    quiet = TaskInferenceAdapter(
        task="automatic-speech-recognition", parameters={"language": "en"}, send_language=False, chunk_length_s=0
    )
    request = quiet.preprocess(AudioInput(np.zeros(16000 * 65, dtype=np.float32), 16000))
    assert "language" not in request.parameters and len(request.inputs["audio"]) == 1


def test_adapter_joins_chunk_transcripts() -> None:
    adapter = TaskInferenceAdapter(task="automatic-speech-recognition", parameters={})
    text = adapter.postprocess({"text": np.array([b" hello ", b"", b"world"], dtype=object)})
    assert text == "hello world"


# ----------------------------------------------------------------------
# Loader
# ----------------------------------------------------------------------


def _flac(seconds: float, rate: int, channels: int = 1) -> bytes:
    soundfile = pytest.importorskip("soundfile")
    data = np.full((int(seconds * rate), channels), 0.25, dtype=np.float32)
    buffer = io.BytesIO()
    soundfile.write(buffer, data, rate, format="FLAC")
    return buffer.getvalue()


def test_loader_decodes_to_mono_and_counts_audio_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = pytest.importorskip("datasets")
    rows = {
        "audio": [{"bytes": _flac(1.5, 8000, channels=2), "path": None}, {"bytes": _flac(0.5, 16000), "path": None}],
        "text": ["ONE", "TWO"],
        "id": ["a", "b"],
    }
    features = datasets.Features(
        {
            # Stored as the struct an Audio column holds: building an Audio column needs torchcodec.
            "audio": {"bytes": datasets.Value("binary"), "path": datasets.Value("string")},
            "text": datasets.Value("string"),
            "id": datasets.Value("string"),
        }
    )
    seen = {}

    def fake_load_dataset(path, name=None, **kwargs):
        seen.update(path=path, name=name, **kwargs)
        return datasets.Dataset.from_dict(rows, features=features)

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    loader = create(
        "data_loader", "huggingface-asr", for_task="automatic-speech-recognition",
        source="org/speech", config="clean", cache_dir="cache",
    )
    samples = sorted(loader, key=lambda s: s.id)
    assert seen["path"] == "org/speech" and seen["name"] == "clean" and seen["split"] == "validation"
    assert [s.reference for s in samples] == ["ONE", "TWO"]
    first = samples[0].input
    assert first.sampling_rate == 8000 and first.waveform.ndim == 1
    assert samples[0].work_units == pytest.approx(1.5) and samples[1].work_units == pytest.approx(0.5)
    assert loader.info.extra == {"config": "clean"} and len(loader) == 2


# ----------------------------------------------------------------------
# A whole case, with a fake model
# ----------------------------------------------------------------------


def test_run_case_with_a_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    samples = [
        Sample(id="short", input=AudioInput(np.zeros(8000 * 2, dtype=np.float32), 8000), reference="Hello, world!",
               work_units=2.0),
        Sample(id="long", input=AudioInput(np.zeros(16000 * 40, dtype=np.float32), 16000), reference="hello world",
               work_units=40.0),
    ]

    class Loader:
        tasks = frozenset({"automatic-speech-recognition"})

        def __init__(self, source, **options):
            pass

        def prepare(self):
            pass

        info = DatasetInfo(id="memory", size=2)

        def __iter__(self):
            return iter(samples)

    monkeypatch.setattr(fakes, "MemoryASRLoader", Loader, raising=False)
    fakes.ASR_CALLS.clear()
    case = BenchmarkCase(
        campaign="asr",
        task="automatic-speech-recognition",
        parameters={"language": "en"},
        model=ModelSpec(name="fake", source="org/fake", adapter="task-inference"),
        runtime=RuntimeSpec(name="local", provisioner="local", options={"factory": "fakes:fake_asr_factory"}),
        target=Target(profile="local"),
        dataset=DatasetSpec(loader="fakes:MemoryASRLoader", source="memory"),
        load=LoadConfig(warmup=0),
        evaluators=(ComponentRef("wer", {"normalizer": "basic"}),),
    )
    result = run_case(case, case.runtime.create_provisioner())
    assert result.status == "ok", result.reason
    run = result.run
    # The long clip is cut in two chunks: "hello world again" has one inserted word.
    assert run.quality["wer"].value == pytest.approx(1 / 4)
    assert run.quality["insertion_rate"].value == pytest.approx(1 / 4)
    assert run.evaluators == {"wer": {"normalizer": "basic", "language": "en"}}
    assert run.time_per_unit["unit"] == "s/audio_second"
    assert math.isfinite(run.time_per_unit["value"])
    calls = sorted(fakes.ASR_CALLS)
    assert [(c[0], c[1], c[2]) for c in calls] == [(1, 16000, "en"), (2, 16000, "en")]
    assert calls[0][3] == [32000]  # 2 s at 8 kHz resampled to 16 kHz
    validate_document(result.to_dict())
