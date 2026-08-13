"""Published quality contract for generated WMT19 translation speech."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anydataset import FilterRule
from anydataset.types import AudioView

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
_EVALUATOR_ID = (
    "speech-evaluator-v1:a77c9eb42cf03226917f58772fb6687d3bb32d817a0f385527632aa3ff1fff58"
)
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
        if config.semantic_id() != _EVALUATOR_ID:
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


def speech_quality_rule() -> FilterRule:
    """Return the immutable published rule shared by production consumers."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory(),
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

    from anytrain.evaluator.speech import SpeechEvaluatorConfig

    config = SpeechEvaluatorConfig()
    if config.semantic_id() != _EVALUATOR_ID:
        raise RuntimeError("AnyTrain speech evaluator no longer matches the published rule.")
    return _copy_mapping(config.semantic_payload())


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
    speech_provider_id: str,
    speech_output: AudioView,
    translation_filter: Mapping[str, object],
) -> str:
    """Build the stable full-waveform decision identity for one branch."""

    if not isinstance(speech_provider_id, str) or not speech_provider_id:
        raise ValueError("speech_provider_id must be a non-empty string.")
    if not isinstance(speech_output, AudioView):
        raise TypeError("speech_output must be an AudioView.")
    payload = {
        "branch": branch,
        "speech": {
            "input_id": speech_input_id,
            "output": speech_output.value,
            "provider_id": speech_provider_id,
        },
        "translation_filter": dict(translation_filter),
    }
    return "wmt19-translation-speech-quality-v2:" + _digest(payload)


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
