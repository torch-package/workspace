"""Shared evaluator factory and published speech-quality profiles."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from typing import TYPE_CHECKING

from anydataset import FilterRule
from anydataset.filter import FilterDecision, FilterPipeline
from anydataset.types import AudioItem, Modality, Sample, TextItem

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

_LENGTH_PROFILE_PAYLOAD = {
    "max_duration_seconds": 60.0,
    "max_seconds_per_text_unit": 1.0,
}


class SpeechQualityProfile(StrEnum):
    """Reusable published threshold profiles."""

    GENERAL = auto()
    GENERATED = auto()


@dataclass(frozen=True)
class _PublishedProfile:
    max_duration_seconds: float | None = None
    max_seconds_per_text_unit: float | None = None

    def payload(self) -> dict[str, float | None]:
        payload = dict(_BASE_PROFILE_PAYLOAD)
        payload["max_duration_seconds"] = self.max_duration_seconds
        payload["max_seconds_per_text_unit"] = self.max_seconds_per_text_unit
        return payload


_PUBLISHED_PROFILES = {
    SpeechQualityProfile.GENERAL: _PublishedProfile(),
    SpeechQualityProfile.GENERATED: _PublishedProfile(
        max_duration_seconds=_LENGTH_PROFILE_PAYLOAD["max_duration_seconds"],
        max_seconds_per_text_unit=_LENGTH_PROFILE_PAYLOAD["max_seconds_per_text_unit"],
    ),
}

_EVALUATOR_ID = (
    "speech-evaluator-v1:a77c9eb42cf03226917f58772fb6687d3bb32d817a0f385527632aa3ff1fff58"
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
            raise RuntimeError("ANYDATASET_FILTER_DEVICE must be set for speech quality workers.")
        config = SpeechEvaluatorConfig()
        profile = SpeechQualityProfile(
            max_duration_seconds=None,
            max_seconds_per_text_unit=None,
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
        """Return the pinned evaluator-backed quality profile."""

        return dict(_BASE_PROFILE_PAYLOAD)


@dataclass(frozen=True)
class SpeechLengthFactory:
    """Construct the metadata-only generated-speech length predicate."""

    max_duration_seconds: float = _LENGTH_PROFILE_PAYLOAD["max_duration_seconds"]
    max_seconds_per_text_unit: float = _LENGTH_PROFILE_PAYLOAD["max_seconds_per_text_unit"]

    def __call__(self) -> SpeechLength:
        return SpeechLength(
            max_duration_seconds=self.max_duration_seconds,
            max_seconds_per_text_unit=self.max_seconds_per_text_unit,
        )

    def profile_payload(self) -> dict[str, float]:
        return {
            "max_duration_seconds": self.max_duration_seconds,
            "max_seconds_per_text_unit": self.max_seconds_per_text_unit,
        }


@dataclass(frozen=True)
class SpeechLength:
    """Reject generated speech whose canonical duration is pathological."""

    max_duration_seconds: float
    max_seconds_per_text_unit: float

    def __call__(self, sample: Sample) -> FilterDecision:
        flags: list[str] = []
        items: list[dict[str, object]] = []
        audio_count = 0
        for reference, item in sample.items():
            role, modality = reference
            if modality is not Modality.AUDIO or not isinstance(item, AudioItem):
                continue
            audio_count += 1
            text = sample.get((role, Modality.TEXT))
            if not isinstance(text, TextItem):
                flags.append(f"{role.value}_missing_text")
                continue
            reference_text = " ".join(text.text().split())
            duration_seconds = item.duration()
            text_units = _text_units(reference_text)
            seconds_per_text_unit = duration_seconds / float(text_units)
            item_flags: list[str] = []
            if duration_seconds > self.max_duration_seconds:
                item_flags.append("duration_high")
            if seconds_per_text_unit > self.max_seconds_per_text_unit:
                item_flags.append("duration_per_text_unit_high")
            flags.extend(f"{role.value}_{flag}" for flag in item_flags)
            items.append(
                {
                    "role": role.value,
                    "reference_text": reference_text,
                    "duration_seconds": round(duration_seconds, 6),
                    "text_units": text_units,
                    "seconds_per_text_unit": round(seconds_per_text_unit, 6),
                    "flags": item_flags,
                }
            )
        if audio_count == 0:
            flags.append("no_audio")
        return FilterDecision(
            label="reject" if flags else "accept",
            metrics={
                "decision": "reject" if flags else "accept",
                "flags": flags,
                "audio_count": audio_count,
                "items": items,
            },
        )


def speech_quality_rule(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> FilterRule:
    """Return the immutable evaluator-backed speech-quality rule."""

    selected = _profile(profile)
    if selected is not SpeechQualityProfile.GENERAL:
        raise ValueError(
            "generated speech quality is a composite policy; use speech_quality_pipeline()."
        )
    return FilterRule(
        "workspace_speech_quality_v2",
        SpeechQualityFactory(),
        rule_id="workspace_speech_quality",
        version="2",
        content_id=_quality_content_id(),
    )


def speech_length_rule() -> FilterRule:
    """Return the immutable metadata-only generated-speech length rule."""

    factory = SpeechLengthFactory()
    encoded = json.dumps(
        {
            "measurement": "audio-duration-and-reference-text-units-v1",
            "profile": factory.profile_payload(),
        },
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return FilterRule(
        "workspace_speech_length_v1",
        factory,
        rule_id="workspace_speech_length",
        version="1",
        content_id=f"speech-length-v1:{hashlib.sha256(encoded).hexdigest()}",
    )


def speech_quality_pipeline(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> FilterPipeline:
    """Compose the published decision stages for one speech-quality profile."""

    selected = _profile(profile)
    pipeline = FilterPipeline().append(
        speech_quality_rule(),
        labels=SPEECH_FILTER_LABELS,
        metrics=SPEECH_FILTER_METRICS,
    )
    if selected is SpeechQualityProfile.GENERATED:
        pipeline = pipeline.append(
            speech_length_rule(),
            labels=SPEECH_FILTER_LABELS,
            metrics=SPEECH_FILTER_METRICS,
        )
    return pipeline


def rule_payload(
    profile: SpeechQualityProfile | str = SpeechQualityProfile.GENERAL,
) -> dict[str, object]:
    """Return the published stage identities without loading AnyTrain speech."""

    stages = speech_quality_pipeline(profile).stages
    payloads = tuple(
        {
            "content_id": stage.rule.content_id,
            "labels": stage.labels,
            "metrics": stage.metrics,
            "name": stage.rule.name,
            "rule_id": stage.rule.rule_id,
            "version": stage.rule.version,
        }
        for stage in stages
    )
    if len(payloads) == 1:
        return payloads[0]
    return {"stages": payloads}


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
    return _PUBLISHED_PROFILES[_profile(profile)]


def _profile(profile: SpeechQualityProfile | str) -> SpeechQualityProfile:
    try:
        return SpeechQualityProfile(profile)
    except ValueError as error:
        expected = ", ".join(item.value for item in SpeechQualityProfile)
        raise ValueError(
            f"unsupported speech-quality profile {profile!r}; expected one of: {expected}."
        ) from error


def _quality_content_id() -> str:
    encoded = json.dumps(
        {
            "evaluator_identity": _EVALUATOR_ID,
            "profile": _PUBLISHED_PROFILES[SpeechQualityProfile.GENERAL].payload(),
        },
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"speech-quality-v2:{hashlib.sha256(encoded).hexdigest()}"


def _text_units(text: str) -> int:
    count = 0
    in_word = False
    for character in text:
        if _is_cjk(character):
            count += 1
            in_word = False
        elif character.isalnum():
            if not in_word:
                count += 1
                in_word = True
        elif unicodedata.category(character).startswith("M"):
            continue
        else:
            in_word = False
    return max(count, 1)


def _is_cjk(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x2A6DF
        or 0x2A700 <= codepoint <= 0x2B73F
        or 0x2B740 <= codepoint <= 0x2B81F
        or 0x2B820 <= codepoint <= 0x2CEAF
        or 0x2CEB0 <= codepoint <= 0x2EBEF
        or 0x30000 <= codepoint <= 0x3134F
        or 0x31350 <= codepoint <= 0x323AF
    )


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
    "SpeechLength",
    "SpeechLengthFactory",
    "SpeechQualityProfile",
    "SpeechQualityFactory",
    "evaluator_identity",
    "evaluator_payload",
    "profile_payload",
    "rule_payload",
    "speech_length_rule",
    "speech_quality_pipeline",
    "speech_quality_rule",
]
