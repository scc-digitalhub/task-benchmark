# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Audio preparation done by adapters: resampling and chunking."""

from __future__ import annotations

from math import gcd

import numpy as np


def resample(waveform: np.ndarray, rate: int, target: int) -> np.ndarray:
    """Resample a mono waveform with a polyphase filter (SciPy)."""
    if rate == target:
        return np.asarray(waveform, dtype=np.float32)
    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise ImportError("Resampling audio needs 'scipy'; install the 'text-transcription' extra") from exc
    divisor = gcd(rate, target)
    return np.asarray(resample_poly(waveform, target // divisor, rate // divisor), dtype=np.float32)


def split_chunks(
    waveform: np.ndarray, rate: int, chunk_length_s: float, search_s: float = 2.0, frame_s: float = 0.02
) -> list[np.ndarray]:
    """Cut a waveform into chunks of at most ``chunk_length_s`` seconds.

    Each cut is placed at the quietest frame among the last ``search_s``
    seconds of the chunk, so that a cut falls in a pause rather than inside a
    word. The chunks cover the waveform exactly, without overlap, so their
    transcripts can be joined. ``chunk_length_s <= 0`` disables chunking.
    """
    total = len(waveform)
    length = int(chunk_length_s * rate)
    if length <= 0 or total <= length:
        return [waveform]
    frame = max(1, int(frame_s * rate))
    search = min(max(frame, int(search_s * rate)), length // 2)
    chunks: list[np.ndarray] = []
    start = 0
    while total - start > length:
        end = start + length
        window = waveform[end - search : end]
        frames = len(window) // frame
        if frames > 0:
            energy = np.square(window[: frames * frame].reshape(frames, frame)).mean(axis=1)
            # The last quietest frame: on ties, keep the chunk as long as possible.
            quietest = frames - 1 - int(np.argmin(energy[::-1]))
            cut = end - search + quietest * frame + frame // 2
        else:
            cut = end
        chunks.append(waveform[start:cut])
        start = cut
    chunks.append(waveform[start:])
    return chunks


def to_pcm_bytes(waveform: np.ndarray) -> bytes:
    """Little-endian float32 PCM, the audio encoding of ``task-inference``."""
    return np.asarray(waveform, dtype="<f4").tobytes()
