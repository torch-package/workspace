"""Shared evaluator factory and published speech-quality profiles."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from anydataset import FilterRule

if TYPE_CHECKING:
    from anydataset.quality.speech import SpeechQuality


SPEECH_FILTER_LABELS = ("accept",)
SPEECH_FILTER_METRICS = True
SPEECH_DECISION_SAMPLES = 1_000

_BASE_PROFILE_PAYLOAD: dict[str, float | None] = {
    "max_duration_seconds": None,
    "max_seconds_per_text_unit": None,
    "max_wer": None,
    "min_bleu": None,
    "min_chrf": 50.0,
    "min_peak_amplitude": 0.05,
    "min_utmos": 2.8,
}


class SpeechQualityProfile(StrEnum):
    """Reusable published threshold profiles."""

    GENERAL = auto()
    GENERATED = auto()


@dataclass(frozen=True)
class _PublishedProfile:
    name: str
    rule_id: str
    version: str
    content_prefix: str
    max_duration_seconds: float | None = None
    max_seconds_per_text_unit: float | None = None

    def payload(self) -> dict[str, float | None]:
        payload = dict(_BASE_PROFILE_PAYLOAD)
        payload["max_duration_seconds"] = self.max_duration_seconds
        payload["max_seconds_per_text_unit"] = self.max_seconds_per_text_unit
        return payload


_PUBLISHED_PROFILES = {
    SpeechQualityProfile.GENERAL: _PublishedProfile(
        name="workspace_speech_quality_v2",
        rule_id="workspace_speech_quality",
        version="2",
        content_prefix="speech-quality-v2",
    ),
    SpeechQualityProfile.GENERATED: _PublishedProfile(
        name="workspace_generated_speech_quality_v1",
        rule_id="workspace_generated_speech_quality",
        version="1",
        content_prefix="generated-speech-quality-v1",
        max_duration_seconds=60.0,
        max_seconds_per_text_unit=1.0,
    ),
}

_EVALUATOR_ID = (
    "speech-evaluator-v1:a77c9eb42cf03226917f58772fb6687d3bb32d817a0f385527632aa3ff1fff58"
)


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

        payload = dict(_BASE_PROFILE_PAYLOAD)
        payload["max_duration_seconds"] = self.max_duration_seconds
        payload["max_seconds_per_text_unit"] = self.max_seconds_per_text_unit
        return payload


def speech_quality_rule(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> FilterRule:
    """Return one immutable published speech-quality rule."""

    published = _published_profile(profile)
    return FilterRule(
        published.name,
        SpeechQualityFactory(
            max_duration_seconds=published.max_duration_seconds,
            max_seconds_per_text_unit=published.max_seconds_per_text_unit,
        ),
        rule_id=published.rule_id,
        version=published.version,
        content_id=_content_id(published),
    )


def rule_payload(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> dict[str, object]:
    """Return the published decision identity without loading AnyTrain speech."""

    rule = speech_quality_rule(profile)
    return {
        "content_id": rule.content_id,
        "labels": SPEECH_FILTER_LABELS,
        "metrics": SPEECH_FILTER_METRICS,
        "name": rule.name,
        "rule_id": rule.rule_id,
        "version": rule.version,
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


def profile_payload(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> dict[str, float | None]:
    """Return the immutable thresholds used by one published profile."""

    return _published_profile(profile).payload()


def _published_profile(profile: SpeechQualityProfile | str) -> _PublishedProfile:
    try:
        selected = SpeechQualityProfile(profile)
    except ValueError as error:
        expected = ", ".join(item.value for item in SpeechQualityProfile)
        raise ValueError(
            f"unsupported speech-quality profile {profile!r}; expected one of: {expected}."
        ) from error
    return _PUBLISHED_PROFILES[selected]


def _content_id(profile: _PublishedProfile) -> str:
    encoded = json.dumps(
        {
            "evaluator_identity": _EVALUATOR_ID,
            "profile": profile.payload(),
        },
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{profile.content_prefix}:{hashlib.sha256(encoded).hexdigest()}"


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
    "SpeechQualityProfile",
    "SpeechQualityFactory",
    "evaluator_identity",
    "evaluator_payload",
    "profile_payload",
    "rule_payload",
    "speech_quality_rule",
]
