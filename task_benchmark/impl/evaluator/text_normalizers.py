# SPDX-FileCopyrightText: © 2026 DSLab - Fondazione Bruno Kessler
#
# SPDX-License-Identifier: Apache-2.0

"""Text normalisation policies applied before transcripts are compared.

Word error rate depends on the policy as much as on the model: "$25" against
"twenty five dollars" is three errors without normalisation and none with an
English normaliser. The policy is therefore part of the evaluator
configuration, and is recorded in the result.

Policies:

- ``none``: whitespace only; case and punctuation count;
- ``basic`` (default): Unicode NFKC, lower case, apostrophes removed
  ("didn't" -> "didnt"), other punctuation and symbols replaced by spaces,
  whitespace collapsed; works for any language written with spaces;
- ``whisper-basic``: Whisper's language-independent normaliser, which also
  removes bracketed text such as ``[noise]`` and diacritics (needs
  ``transformers``);
- ``whisper-english``: Whisper's English normaliser: numbers as digits,
  British to American spelling, contractions and abbreviations expanded
  (needs ``transformers``; English only);
- ``package.module:callable``: any function from text to text.
"""

from __future__ import annotations

import importlib
import json
import unicodedata
from collections.abc import Callable
from typing import Any

Normalizer = Callable[[str], str]

#: Languages a policy is valid for; a policy not listed is valid for all.
POLICY_LANGUAGES: dict[str, frozenset[str]] = {"whisper-english": frozenset({"en"})}

POLICIES = ("none", "basic", "whisper-basic", "whisper-english")


def normalize_none(text: str) -> str:
    return " ".join(text.split())


def normalize_basic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("'", "").replace("’", "")  # "didn't" stays one word
    kept = [" " if unicodedata.category(ch).startswith(("P", "S")) else ch for ch in text]
    return " ".join("".join(kept).split())


def _whisper_basic() -> Normalizer:
    from transformers.models.whisper.english_normalizer import BasicTextNormalizer

    normalizer = BasicTextNormalizer()
    return lambda text: " ".join(normalizer(text).split())


def _whisper_english(spelling_source: str) -> Normalizer:
    from huggingface_hub import hf_hub_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    path = hf_hub_download(spelling_source, "normalizer.json")
    with open(path, encoding="utf-8") as source:
        spelling = json.load(source)
    normalizer = EnglishTextNormalizer(spelling)
    return lambda text: " ".join(normalizer(text).split())


def language_fits(policy: str, language: str | None) -> bool:
    """Whether ``policy`` is meant for text in ``language`` (None: unknown, accepted)."""
    allowed = POLICY_LANGUAGES.get(policy)
    if allowed is None or language is None:
        return True
    return language.split("-", 1)[0].casefold() in allowed


def get_normalizer(policy: str, **options: Any) -> Normalizer:
    """The normaliser of a policy name or an import path ``package.module:callable``.

    Option ``spelling_source``: the Hub repository whose ``normalizer.json``
    holds the British to American spelling map of ``whisper-english``
    (``openai/whisper-tiny.en`` by default).
    """
    if policy == "none":
        return normalize_none
    if policy == "basic":
        return normalize_basic
    if policy == "whisper-basic":
        return _whisper_basic()
    if policy == "whisper-english":
        return _whisper_english(str(options.get("spelling_source") or "openai/whisper-tiny.en"))
    if ":" in policy:
        module_name, _, attribute = policy.partition(":")
        function = getattr(importlib.import_module(module_name), attribute)
        if not callable(function):
            raise TypeError(f"'{policy}' is not callable")
        return function
    raise ValueError(f"Unknown normalizer '{policy}'. Available: {', '.join(POLICIES)}, or 'package.module:callable'")
