# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Task-level model adapter built on the schemas of ``task-inference``.

A task-level service accepts the task's own input, such as encoded image
bytes, plus request parameters, and does its own preprocessing. The adapter
builds requests with the input schema of ``task-inference`` and parses
responses with its output schema, so adding a model is configuration only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from task_benchmark.core.invoker import InferRequest, ModelAdapter, ModelMetadata
from task_benchmark.core.labels import LabelSpace, ScoredLabel, get_label_space
from task_benchmark.impl.invoker.oip import datatype_of

try:
    from task_inference.protocol.v2 import InferenceRequest, InferenceResponse, ResponseOutput
except ImportError as exc:  # pragma: no cover - depends on the installed extras
    raise ImportError("The task-level adapter needs the 'task-inference' package") from exc


def request_to_arrays(request: InferenceRequest) -> InferRequest:
    """A ``task-inference`` request to a tensor map with parameters."""
    arrays: dict[str, np.ndarray] = {}
    for tensor in request.inputs:
        data = list(tensor.data or [])
        if tensor.datatype.value == "BYTES":
            array = np.empty(len(data), dtype=object)
            array[:] = data
        else:
            array = np.asarray(data)
        arrays[tensor.name] = array.reshape(tensor.shape)
    return InferRequest(inputs=arrays, parameters=dict(request.parameters or {}))


def arrays_to_response(outputs: Mapping[str, np.ndarray], model_name: str = "") -> InferenceResponse:
    """A tensor map to a ``task-inference`` response, nested as the schemas expect."""
    return InferenceResponse(
        model_name=model_name,
        outputs=[
            ResponseOutput(
                name=name,
                shape=list(array.shape),
                datatype=datatype_of(array),
                data=[_text(v) for v in array.tolist()] if array.ndim else [_text(array.item())],
            )
            for name, array in outputs.items()
        ],
    )


def _text(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [_text(v) for v in value]
    return value


class TaskCodec(ABC):
    """Request building and response parsing for one task."""

    task: ClassVar[str]
    input_names: ClassVar[tuple[str, ...]] = ()

    def __init__(self, adapter: TaskInferenceAdapter) -> None:
        self.adapter = adapter

    @abstractmethod
    def build(self, input: Any) -> InferenceRequest: ...

    @abstractmethod
    def parse(self, response: InferenceResponse) -> Any: ...


class ImageClassificationCodec(TaskCodec):
    task = "image-classification"
    input_names = ("image",)

    def build(self, input: Any) -> InferenceRequest:
        from task_inference.tasks.vision.image_classification import ImageClassificationInput

        data = input.data if hasattr(input, "data") else bytes(input)
        top_k = int(self.adapter.parameters.get("top_k", 5))
        return ImageClassificationInput(images=[data], top_k=top_k).to_inference_request()

    def parse(self, response: InferenceResponse) -> list[ScoredLabel]:
        from task_inference.tasks.vision.image_classification import ImageClassificationOutput

        output = ImageClassificationOutput.from_inference_response(response)
        if len(output.results) != 1:
            raise ValueError(f"Expected the result of one image, got {len(output.results)}")
        space = self.adapter.space
        return [
            ScoredLabel(
                index=space.resolve(result.label) if space is not None else None,
                score=float(result.score),
                label=result.label,
            )
            for result in output.results[0]
        ]


class SpeechRecognitionCodec(TaskCodec):
    """Audio in, transcript out; resampling and chunking are done here.

    Adapter options:

    - ``sample_rate`` (16000): the rate the model expects; audio at another
      rate is resampled before it is sent;
    - ``chunk_length_s`` (30): longer audio is cut, in pauses, into chunks of
      at most this length, sent as one batch; their transcripts are joined.
      ``0`` sends the audio whole;
    - ``send_language`` (true): send the task's ``language`` to the model.
      Set it to false for single-language models, such as the ``.en`` Whisper
      models, which reject a language hint.
    """

    task = "automatic-speech-recognition"
    input_names = ("audio",)

    def __init__(self, adapter: TaskInferenceAdapter) -> None:
        super().__init__(adapter)
        options = adapter.options
        self.sample_rate = int(options.get("sample_rate", 16000))
        self.chunk_length_s = float(options.get("chunk_length_s", 30))
        self.send_language = bool(options.get("send_language", True))
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

    def chunks(self, input: Any) -> list[np.ndarray]:
        from task_benchmark.impl.invoker.audio import resample, split_chunks

        waveform = resample(np.asarray(input.waveform, dtype=np.float32), int(input.sampling_rate), self.sample_rate)
        return split_chunks(waveform, self.sample_rate, self.chunk_length_s)

    def build(self, input: Any) -> InferenceRequest:
        from task_inference.tasks.audio.speech_recognition import ASRInput

        from task_benchmark.impl.invoker.audio import to_pcm_bytes

        parameters = self.adapter.parameters
        language = parameters.get("language") if self.send_language else None
        return ASRInput(
            audio=[to_pcm_bytes(chunk) for chunk in self.chunks(input)],
            sample_rate=self.sample_rate,
            language=language,
            return_timestamps=bool(parameters.get("return_timestamps", False)),
        ).to_inference_request()

    def parse(self, response: InferenceResponse) -> str:
        from task_inference.tasks.audio.speech_recognition import ASROutput

        output = ASROutput.from_inference_response(response)
        return " ".join(text.strip() for text in output.texts if text and text.strip())


CODECS: Mapping[str, type[TaskCodec]] = {
    codec.task: codec for codec in (ImageClassificationCodec, SpeechRecognitionCodec)
}


class TaskInferenceAdapter(ModelAdapter[Any, Any]):
    """One generic adapter per task, for services built on ``task-inference``.

    Options: ``label_space``, the label space that label text is resolved in
    (by default the dataset's); the task codecs take their own options, see
    :class:`SpeechRecognitionCodec`.
    """

    tasks: ClassVar[frozenset[str]] = frozenset(CODECS)
    level: ClassVar[str] = "task"  # type: ignore[assignment]

    def __init__(self, *, task: str, parameters: Mapping[str, Any] | None = None, **options: Any) -> None:
        super().__init__(task=task, parameters=parameters, **options)
        base = task.split("/", 1)[0]
        if base not in CODECS:
            raise ValueError(f"No task-inference codec for task '{task}'. Available: {', '.join(sorted(CODECS))}")
        self.codec = CODECS[base](self)
        self.space: LabelSpace | None = get_label_space(self.label_space) if self.label_space else None
        self.model_name = ""

    def bind(self, metadata: ModelMetadata) -> None:
        """Check the request parameters against those the server lists."""
        self.model_name = metadata.name
        if metadata.parameters is None:
            return
        accepted = {p.name for p in metadata.parameters}
        unknown = sorted(name for name, value in self.parameters.items() if value is not None and name not in accepted)
        if unknown:
            raise ValueError(
                f"The model does not accept the parameters {', '.join(unknown)}; "
                f"it accepts {', '.join(sorted(accepted)) or 'none'}"
            )
        if metadata.inputs:
            expected = {t.name for t in metadata.inputs}
            missing = sorted(set(self.codec.input_names) - expected)
            if missing:
                raise ValueError(f"The model has no input tensor named {', '.join(missing)}")

    def preprocess(self, input: Any) -> InferRequest:
        return request_to_arrays(self.codec.build(input))

    def postprocess(self, outputs: Mapping[str, np.ndarray]) -> Any:
        return self.codec.parse(arrays_to_response(outputs, self.model_name))
