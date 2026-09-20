"""Emilia ASR dual-vote filter: Qwen3-ASR vs Emilia Whisper-Medium text.

Emilia labels come from Whisper-Medium (WhisperX). This rule re-transcribes
with Qwen3-ASR-0.6B and accepts only exact agreement after a pinned English
normalization. Chinese and larger Qwen3-ASR checkpoints stay out of this
revision until EN accept rates are measured.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from anydataset import FilterRule
from anydataset.filter import FilterDecision
from anydataset.filter.types import BatchFilterPredicate, FilterOutput
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, TextItem

if TYPE_CHECKING:
    from anydataset.filter import FilterPipeline
    from torch import Tensor

ASR_AGREE_LABELS = ("accept",)
ASR_AGREE_METRICS = True
ASR_AGREE_DECISION_SAMPLES = 100_000

_MODEL_ID = "Qwen/Qwen3-ASR-0.6B"
_LANGUAGE = "en"
_LANGUAGE_NAME = "English"
# Byte-aligned with seed-tts-eval ``run_wer.process_one`` EN branch
# (BytedanceSpeech/seed-tts-eval): strip zhon+ASCII punct except apostrophe,
# collapse spaces, lowercase. Exact-match voting still requires empty→reject.
_NORM_PROTOCOL = "emilia-asr-agree-en-seed-tts-eval-v1"
_RULE_NAME = "emilia_asr_agree_qwen3_0p6b_en_v2"
_RULE_ID = "emilia_asr_agree"
_RULE_VERSION = "2"
_FILTER_DEVICE_ENV = "ANYDATASET_FILTER_DEVICE"
_SUPPORTED_LANGUAGES = frozenset({_LANGUAGE})


class _Transcript(Protocol):
    """One Qwen3-ASR transcript row."""

    text: str


class _AsrModel(Protocol):
    """The Qwen3-ASR surface the agreement predicate consumes."""

    def transcribe(
        self,
        *,
        audio: Sequence[tuple[np.ndarray | Tensor, int]],
        language: Sequence[str],
    ) -> Sequence[_Transcript]: ...


@dataclass(frozen=True)
class EmiliaAsrAgreeFactory:
    """Construct the pinned Qwen3-ASR dual-vote predicate inside a filter worker."""

    model_id: str = _MODEL_ID
    language: str = _LANGUAGE

    def __call__(self) -> EmiliaAsrAgree:
        if self.language not in _SUPPORTED_LANGUAGES:
            supported = ", ".join(sorted(_SUPPORTED_LANGUAGES))
            raise ValueError(
                f"Emilia ASR agree supports languages {supported}; got {self.language!r}."
            )
        device = os.environ.get(_FILTER_DEVICE_ENV)
        if not device:
            raise RuntimeError(f"{_FILTER_DEVICE_ENV} must be set for Emilia ASR-agree workers.")
        import torch
        from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]

        model = Qwen3ASRModel.from_pretrained(
            self.model_id,
            dtype=torch.bfloat16,
            device_map=device,
            max_inference_batch_size=8,
            max_new_tokens=256,
        )
        return EmiliaAsrAgree(model=cast("_AsrModel", model), language=self.language)

    def profile_payload(self) -> dict[str, str]:
        return {
            "language": self.language,
            "model_id": self.model_id,
            "norm_protocol": _NORM_PROTOCOL,
            "reference": "emilia-whisper-medium-text",
            "vote": "exact-after-norm",
        }


@dataclass
class EmiliaAsrAgree(BatchFilterPredicate):
    """Accept when Qwen3-ASR matches Emilia text after English normalization."""

    model: _AsrModel
    language: str = _LANGUAGE

    def __call__(self, sample: Sample) -> FilterOutput:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> Sequence[FilterOutput]:
        if not samples:
            return ()
        audios: list[tuple[np.ndarray, int]] = []
        references: list[str] = []
        for sample in samples:
            waveform, sample_rate, reference = _audio_and_text(sample)
            audios.append((waveform, sample_rate))
            references.append(reference)
        results = self.model.transcribe(
            audio=audios,
            language=[_LANGUAGE_NAME] * len(audios),
        )
        if len(results) != len(samples):
            raise RuntimeError("Qwen3-ASR returned a different number of transcripts than samples.")
        decisions: list[FilterOutput] = []
        for reference, result in zip(references, results, strict=True):
            hypothesis = str(result.text)
            left = normalize_en(reference)
            right = normalize_en(hypothesis)
            agree = left == right and bool(left)
            decisions.append(
                FilterDecision(
                    label="accept" if agree else "reject",
                    metrics={
                        "decision": "accept" if agree else "reject",
                        "agree": agree,
                        "language": self.language,
                        "model_id": _MODEL_ID,
                        "norm_protocol": _NORM_PROTOCOL,
                        "reference_norm": left,
                        "hypothesis_norm": right,
                        "reference_raw": reference,
                        "hypothesis_raw": hypothesis,
                    },
                )
            )
        return decisions


def asr_agree_rule(*, language: str = _LANGUAGE) -> FilterRule:
    """Return the immutable EN Qwen3-ASR dual-vote rule."""

    factory = EmiliaAsrAgreeFactory(language=language)
    return FilterRule(
        _RULE_NAME,
        factory,
        rule_id=_RULE_ID,
        version=_RULE_VERSION,
        content_id=_content_id(factory),
    )


def asr_agree_pipeline(*, language: str = _LANGUAGE) -> FilterPipeline:
    """Compose the published Emilia ASR-agree decision stage."""

    from anydataset.filter import FilterPipeline

    return FilterPipeline().append(
        asr_agree_rule(language=language),
        labels=ASR_AGREE_LABELS,
        metrics=ASR_AGREE_METRICS,
    )


def normalize_en(text: str) -> str:
    """Match seed-tts-eval ``run_wer.process_one`` English normalization.

    Upstream removes every character in ``zhon.hanzi.punctuation +
    string.punctuation`` except ``'``, collapses runs of spaces, then
    lowercases. This helper collapses all whitespace (not only a single
    ``'  '→' '`` pass) so exact-match voting does not fail on leftover
    tabs or repeated spaces.
    """

    import string

    from zhon.hanzi import punctuation as hanzi_punctuation  # type: ignore[import-not-found]

    value = text
    for mark in hanzi_punctuation + string.punctuation:
        if mark == "'":
            continue
        value = value.replace(mark, "")
    value = re.sub(r"\s+", " ", value).strip()
    return value.lower()


def rule_payload(*, language: str = _LANGUAGE) -> dict[str, object]:
    """Return the published rule identity without loading Qwen3-ASR."""

    rule = asr_agree_rule(language=language)
    return {
        "content_id": rule.content_id,
        "labels": list(ASR_AGREE_LABELS),
        "metrics": ASR_AGREE_METRICS,
        "name": rule.name,
        "rule_id": rule.rule_id,
        "version": rule.version,
        **EmiliaAsrAgreeFactory(language=language).profile_payload(),
    }


def _content_id(factory: EmiliaAsrAgreeFactory) -> str:
    encoded = json.dumps(
        factory.profile_payload(),
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"emilia-asr-agree-v1:{hashlib.sha256(encoded).hexdigest()}"


def _audio_and_text(sample: Sample) -> tuple[np.ndarray, int, str]:
    audio = sample.get((Role.DEFAULT, Modality.AUDIO))
    text = sample.get((Role.DEFAULT, Modality.TEXT))
    if not isinstance(audio, AudioItem):
        raise TypeError("Emilia ASR agree requires default AudioItem.")
    if not isinstance(text, TextItem):
        raise TypeError("Emilia ASR agree requires default TextItem.")
    waveform, sample_rate = audio.views[AudioView.WAVEFORM]
    array = np.asarray(waveform, dtype=np.float32)
    if array.ndim == 2:
        array = array.mean(axis=0)
    if array.ndim != 1:
        raise ValueError("Emilia ASR agree waveform must be mono or channel-first.")
    reference = text.text()
    if not isinstance(reference, str):
        raise TypeError("Emilia ASR agree reference text must be a string.")
    return array, int(sample_rate), reference


__all__ = [
    "ASR_AGREE_DECISION_SAMPLES",
    "ASR_AGREE_LABELS",
    "ASR_AGREE_METRICS",
    "EmiliaAsrAgree",
    "EmiliaAsrAgreeFactory",
    "asr_agree_pipeline",
    "asr_agree_rule",
    "normalize_en",
    "rule_payload",
]
