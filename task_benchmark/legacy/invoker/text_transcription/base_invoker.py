from __future__ import annotations

from task_benchmark.legacy.abstract.audio_sample import AudioSample
from task_benchmark.legacy.invoker.base_invoker import Invoker


class TextTranscriptionInvoker(Invoker[AudioSample, str]):
    """Abstract audio-to-text model invocation interface."""