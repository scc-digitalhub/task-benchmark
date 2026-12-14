# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``automatic-speech-recognition``: transcribe speech to text (design section 15.4).

Parameters:

- ``language``: the language of the speech, as a code such as ``en`` or
  ``it``. It is a property of the benchmark, not of a model: the adapter sends
  it to the model as a hint (so a multilingual model neither guesses nor
  translates), and evaluators check that their normalisation fits it. ``None``
  leaves the language to the model.
- ``return_timestamps``: ask for timestamped chunks; timestamps are not evaluated.

The work unit is one second of audio, so ``time_per_unit`` in a result is the
real-time factor (``rtf``): request time per second of audio.
"""

from __future__ import annotations

from task_benchmark.core.task import Task
from task_benchmark.impl.tasks.types import AudioInput

AUTOMATIC_SPEECH_RECOGNITION = Task(
    name="automatic-speech-recognition",
    domain="audio",
    input_type=AudioInput,
    reference_type=str,  # the transcript
    prediction_type=str,  # the transcript
    default_evaluators=("wer",),
    primary_metric="wer",
    work_unit="audio_second",
    parameters={"language": None, "return_timestamps": False},
    aliases=("text-transcription",),
)

__all__ = ["AUTOMATIC_SPEECH_RECOGNITION", "AudioInput"]
