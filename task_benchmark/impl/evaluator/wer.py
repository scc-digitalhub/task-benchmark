# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""``wer`` evaluator: word and character error rates of transcripts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from task_benchmark.core.data_loader import DatasetInfo, Sample
from task_benchmark.core.evaluator import Evaluator, MetricSpec, MetricValue
from task_benchmark.impl.evaluator.text_normalizers import get_normalizer, language_fits


@dataclass(frozen=True)
class EditCounts:
    """An alignment of a hypothesis to a reference."""

    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions


def edit_counts(reference: Sequence[Any], hypothesis: Sequence[Any]) -> EditCounts:
    """Levenshtein alignment with unit costs, split into S, D and I.

    Among alignments of minimum cost, the one with the most substitutions is
    kept, as JiWER and the NIST tools do.
    """
    rows, cols = len(reference), len(hypothesis)
    # Each cell: (cost, substitutions, deletions, insertions).
    previous = [(j, 0, 0, j) for j in range(cols + 1)]
    for i in range(1, rows + 1):
        current = [(i, 0, i, 0)]
        for j in range(1, cols + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                diagonal = previous[j - 1]
            else:
                c, s, d, n = previous[j - 1]
                diagonal = (c + 1, s + 1, d, n)
            c, s, d, n = previous[j]
            deletion = (c + 1, s, d + 1, n)
            c, s, d, n = current[j - 1]
            insertion = (c + 1, s, d, n + 1)
            current.append(min(diagonal, deletion, insertion, key=lambda t: (t[0], -t[1])))
        previous = current
    _, s, d, n = previous[cols]
    return EditCounts(substitutions=s, deletions=d, insertions=n, reference_length=rows)


class WEREvaluator(Evaluator[str, str]):
    """Word error rate over the run, with its diagnostics.

    Reference and prediction pass through the same normaliser before they are
    compared. Options:

    - ``normalizer``: the policy, ``basic`` by default; see
      :mod:`task_benchmark.impl.evaluator.text_normalizers`. A policy meant for
      one language is rejected when the task ``language`` is another one;
    - ``spelling_source``: passed to the ``whisper-english`` policy.

    Metrics (lower is better):

    - ``wer``: total word errors over total reference words (corpus WER);
    - ``cer``: the same on characters, spaces included;
    - ``mean_sample_wer``: mean of per-clip WER; a clip with an empty
      reference counts its inserted words as errors over one word;
    - ``substitution_rate``, ``deletion_rate``, ``insertion_rate``: the parts
      of ``wer``. A high insertion rate points to hallucinated text, a high
      deletion rate to truncated audio.

    Only totals are kept between updates.
    """

    name: ClassVar[str] = "wer"
    tasks: ClassVar[frozenset[str]] = frozenset({"automatic-speech-recognition"})
    metrics: ClassVar[tuple[MetricSpec, ...]] = (
        MetricSpec("wer", "ratio", False),
        MetricSpec("cer", "ratio", False),
        MetricSpec("mean_sample_wer", "ratio", False),
        MetricSpec("substitution_rate", "ratio", False),
        MetricSpec("deletion_rate", "ratio", False),
        MetricSpec("insertion_rate", "ratio", False),
    )

    def __init__(self, *, dataset: DatasetInfo, parameters: Mapping[str, Any] | None = None, **options: Any) -> None:
        super().__init__(dataset=dataset, parameters=parameters, **options)
        self.policy = str(options.get("normalizer") or "basic")
        self.language: str | None = self.parameters.get("language")
        if not language_fits(self.policy, self.language):
            raise ValueError(f"The normalizer '{self.policy}' does not fit the task language '{self.language}'")
        self.normalize = get_normalizer(self.policy, **options)
        self.samples = 0
        self.words = EditCounts(0, 0, 0, 0)
        self.chars = EditCounts(0, 0, 0, 0)
        self.sample_wer_sum = 0.0

    def settings(self) -> dict[str, Any]:
        settings: dict[str, Any] = {"normalizer": self.policy, "language": self.language}
        if self.policy == "whisper-english":
            settings["spelling_source"] = self.options.get("spelling_source") or "openai/whisper-tiny.en"
        return settings

    def update(self, sample: Sample[Any, str], prediction: str) -> None:
        if not isinstance(sample.reference, str):
            raise ValueError(f"Sample '{sample.id}' has no reference transcript")
        reference = self.normalize(sample.reference)
        hypothesis = self.normalize(prediction or "")
        words = edit_counts(reference.split(), hypothesis.split())
        chars = edit_counts(reference, hypothesis)
        self.samples += 1
        self.words = _add(self.words, words)
        self.chars = _add(self.chars, chars)
        self.sample_wer_sum += words.errors / max(words.reference_length, 1)

    def compute(self) -> Mapping[str, MetricValue]:
        n = self.samples
        words = self.words.reference_length

        def rate(count: int, total: int) -> MetricValue:
            return MetricValue(value=count / total if total else float("nan"), n=n)

        return {
            "wer": rate(self.words.errors, words),
            "cer": rate(self.chars.errors, self.chars.reference_length),
            "mean_sample_wer": MetricValue(value=self.sample_wer_sum / n if n else float("nan"), n=n),
            "substitution_rate": rate(self.words.substitutions, words),
            "deletion_rate": rate(self.words.deletions, words),
            "insertion_rate": rate(self.words.insertions, words),
        }


def _add(a: EditCounts, b: EditCounts) -> EditCounts:
    return EditCounts(
        a.substitutions + b.substitutions,
        a.deletions + b.deletions,
        a.insertions + b.insertions,
        a.reference_length + b.reference_length,
    )
