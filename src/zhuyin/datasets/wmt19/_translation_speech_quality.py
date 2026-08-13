"""Published quality contract for generated WMT19 translation speech."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anydataset import FilterRule
from anydataset.filter import FilterFactory

if TYPE_CHECKING:
    from anydataset.quality.speech import SpeechQuality


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

SPEECH_FILTER_NAME = "wmt19_translation_speech_quality_v1"
SPEECH_FILTER_RULE_ID = "wmt19_translation_speech_quality"
SPEECH_FILTER_VERSION = "1"
SPEECH_FILTER_LABELS = ("accept",)
SPEECH_FILTER_METRICS = True
SPEECH_DECISION_SAMPLES = 1_000

_PROFILE_PAYLOAD: dict[str, float | None] = {
    "max_duration_seconds": None,
    "max_seconds_per_text_unit": 4.0,
    "max_wer": None,
    "min_bleu": None,
    "min_chrf": 50.0,
    "min_peak_amplitude": 0.05,
    "min_utmos": 2.8,
}
_EVALUATOR_PAYLOAD: dict[str, object] = {
    "protocol": "anytrain-speech-evaluator-v1",
    "utmos": {
        "model_name": "utmos22_strong",
        "protocol": "anytrain-torchhub-utmos-v1",
        "repository": "tarepan/SpeechMOS",
        "revision": "ed25eacbfa42b99156c36ebec67a733b5dbb9b79",
        "weights": "utmos22_strong_step7459_v1.pt",
        "weights_sha256": (
            "38aa51ab79e2a4e09a1449758a4b37e9cbb2e8235a49662a732d33a9ba1e9bff"
        ),
    },
    "whisper": {
        "artifact_sha256": (
            "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb"
        ),
        "backend": {
            "package": "openai-whisper",
            "version": "20250625",
        },
        "bleu_smoothing": True,
        "decode_options": {},
        "decoder_protocol": "anytrain-openai-whisper-decoder-v1",
        "metric_protocol": "anytrain-speech-text-metrics-v1",
        "model_name": "large-v3",
        "normalization": {
            "chinese": "simplified",
            "collapse_whitespace": True,
            "lowercase": False,
            "remove_punctuation": True,
            "strip": True,
        },
    },
}
_EVALUATOR_ID = "speech-evaluator-v1:" + _digest(_EVALUATOR_PAYLOAD)
_CONTENT_ID = _digest(
    {
        "evaluator_identity": _EVALUATOR_ID,
        "profile": _PROFILE_PAYLOAD,
    }
)


@dataclass(frozen=True)
class SpeechQualityFactory:
    """Construct the pinned evaluator only inside a quality worker."""

    def __call__(self) -> SpeechQuality:
        from anydataset.quality.speech import SpeechQuality, SpeechQualityProfile
        from anytrain.evaluator.speech import (
            SpeechEvaluatorConfig,
            SpeechEvaluatorLoadOptions,
            UTMOSLoadOptions,
            WhisperLoadOptions,
        )

        device = os.environ.get("ANYDATASET_FILTER_DEVICE")
        if not device:
            raise RuntimeError(
                "ANYDATASET_FILTER_DEVICE must be set for speech quality workers."
            )
        config = SpeechEvaluatorConfig()
        profile = SpeechQualityProfile()
        if config.semantic_id() != _EVALUATOR_ID or config.semantic_payload() != _EVALUATOR_PAYLOAD:
            raise RuntimeError("AnyTrain speech evaluator no longer matches the published rule.")
        if _profile_payload(profile) != _PROFILE_PAYLOAD:
            raise RuntimeError("AnyDataset speech thresholds no longer match the published rule.")
        evaluator = config.evaluator(
            SpeechEvaluatorLoadOptions(
                whisper=WhisperLoadOptions(device=device, local_files_only=True),
                utmos=UTMOSLoadOptions(
                    device=device,
                    allow_remote_code=True,
                    local_files_only=True,
                ),
            )
        )
        return SpeechQuality(profile=profile, evaluator=evaluator)


def speech_quality_rule(factory: FilterFactory | None = None) -> FilterRule:
    """Return the immutable rule shared by audit and tokenizer selection."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory() if factory is None else factory,
        rule_id=SPEECH_FILTER_RULE_ID,
        version=SPEECH_FILTER_VERSION,
        content_id=_CONTENT_ID,
    )


def rule_payload() -> dict[str, object]:
    """Return the published decision identity without loading AnyTrain speech."""

    return {
        "content_id": _CONTENT_ID,
        "labels": SPEECH_FILTER_LABELS,
        "metrics": SPEECH_FILTER_METRICS,
        "name": SPEECH_FILTER_NAME,
        "rule_id": SPEECH_FILTER_RULE_ID,
        "version": SPEECH_FILTER_VERSION,
    }


def evaluator_payload() -> dict[str, object]:
    """Return the pinned evaluator semantics used in audit reports."""

    return _copy_mapping(_EVALUATOR_PAYLOAD)


def evaluator_identity() -> str:
    """Return the pinned evaluator semantic identity."""

    return _EVALUATOR_ID


def profile_payload() -> dict[str, float | None]:
    """Return the immutable thresholds used by the published rule."""

    return dict(_PROFILE_PAYLOAD)


def decision_input_id(
    *,
    branch: str,
    speech_input_id: str,
    translation_filter: Mapping[str, object],
) -> str:
    """Build the stable full-waveform decision identity for one branch."""

    payload = {
        "branch": branch,
        "speech_input_id": speech_input_id,
        "translation_filter": dict(translation_filter),
    }
    return "wmt19-translation-speech-quality-v1:" + _digest(payload)


def _profile_payload(profile: object) -> dict[str, float | None]:
    return {
        name: getattr(profile, name)
        for name in (
            "max_duration_seconds",
            "max_seconds_per_text_unit",
            "max_wer",
            "min_bleu",
            "min_chrf",
            "min_peak_amplitude",
            "min_utmos",
        )
    }


def _copy_mapping(value: Mapping[str, object]) -> dict[str, object]:
    return json.loads(json.dumps(value))


__all__ = [
    "SPEECH_DECISION_SAMPLES",
    "SPEECH_FILTER_LABELS",
    "SPEECH_FILTER_METRICS",
    "SPEECH_FILTER_NAME",
    "SPEECH_FILTER_RULE_ID",
    "SPEECH_FILTER_VERSION",
    "SpeechQualityFactory",
    "decision_input_id",
    "evaluator_identity",
    "evaluator_payload",
    "profile_payload",
    "rule_payload",
    "speech_quality_rule",
]
