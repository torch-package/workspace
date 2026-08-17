"""Shared evaluator factory and published Common Voice speech-quality rule."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from anydataset import FilterRule

if TYPE_CHECKING:
    from anydataset.quality.speech import SpeechQuality


SPEECH_FILTER_NAME = "workspace_speech_quality_v2"
SPEECH_FILTER_RULE_ID = "workspace_speech_quality"
SPEECH_FILTER_VERSION = "2"
SPEECH_FILTER_LABELS = ("accept",)
SPEECH_FILTER_METRICS = True
SPEECH_DECISION_SAMPLES = 1_000

_PROFILE_PAYLOAD: dict[str, float | None] = {
    "max_duration_seconds": None,
    "max_seconds_per_text_unit": None,
    "max_wer": None,
    "min_bleu": None,
    "min_chrf": 50.0,
    "min_peak_amplitude": 0.05,
    "min_utmos": 2.8,
}
_EVALUATOR_ID = (
    "speech-evaluator-v1:a77c9eb42cf03226917f58772fb6687d3bb32d817a0f385527632aa3ff1fff58"
)
_CONTENT_ID = "speech-quality-v2:" + hashlib.sha256(
    json.dumps(
        {
            "evaluator_identity": _EVALUATOR_ID,
            "profile": _PROFILE_PAYLOAD,
        },
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()


@dataclass(frozen=True)
class SpeechQualityFactory:
    """Construct the pinned evaluator only inside a quality worker."""

    max_duration_seconds: float | None = None
    max_seconds_per_text_unit: float | None = None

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
        profile = SpeechQualityProfile(
            max_duration_seconds=self.max_duration_seconds,
            max_seconds_per_text_unit=self.max_seconds_per_text_unit,
        )
        if config.semantic_id() != _EVALUATOR_ID:
            raise RuntimeError("AnyTrain speech evaluator no longer matches the published rule.")
        if _profile_payload(profile) != self.profile_payload():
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

    def profile_payload(self) -> dict[str, float | None]:
        """Return the pinned base profile with this factory's length limits."""

        payload = dict(_PROFILE_PAYLOAD)
        payload["max_duration_seconds"] = self.max_duration_seconds
        payload["max_seconds_per_text_unit"] = self.max_seconds_per_text_unit
        return payload


def speech_quality_rule() -> FilterRule:
    """Return the immutable published unbounded speech-quality rule."""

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
    """Return the immutable thresholds used by the unbounded rule."""

    return dict(_PROFILE_PAYLOAD)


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
    "evaluator_identity",
    "evaluator_payload",
    "profile_payload",
    "rule_payload",
    "speech_quality_rule",
]
