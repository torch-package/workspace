"""Published WMT19 translation-speech quality rule and decision identity."""

from __future__ import annotations

import hashlib
import json

from anydataset import FilterRule
from anydataset.types import AudioView

from zhuyin.datasets._speech_quality import (
    SPEECH_DECISION_SAMPLES,
    SPEECH_FILTER_LABELS,
    SPEECH_FILTER_METRICS,
    SpeechQualityFactory,
    evaluator_identity,
    evaluator_payload,
)

SPEECH_FILTER_NAME = "workspace_wmt19_translation_speech_quality_v1"
SPEECH_FILTER_RULE_ID = "workspace_wmt19_translation_speech_quality"
SPEECH_FILTER_VERSION = "1"

_PROFILE_PAYLOAD: dict[str, float | None] = {
    "max_duration_seconds": 60.0,
    "max_seconds_per_text_unit": 1.0,
    "max_wer": None,
    "min_bleu": None,
    "min_chrf": 50.0,
    "min_peak_amplitude": 0.05,
    "min_utmos": 2.8,
}


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_CONTENT_ID = "wmt19-translation-speech-quality-v1:" + _digest(
    {
        "evaluator_identity": evaluator_identity(),
        "profile": _PROFILE_PAYLOAD,
    }
)


def speech_quality_rule() -> FilterRule:
    """Return the immutable WMT19 translation-speech quality rule."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory(
            max_duration_seconds=_PROFILE_PAYLOAD["max_duration_seconds"],
            max_seconds_per_text_unit=_PROFILE_PAYLOAD["max_seconds_per_text_unit"],
        ),
        rule_id=SPEECH_FILTER_RULE_ID,
        version=SPEECH_FILTER_VERSION,
        content_id=_CONTENT_ID,
    )


def rule_payload() -> dict[str, object]:
    """Return the published WMT19 decision identity without loading models."""

    return {
        "content_id": _CONTENT_ID,
        "labels": SPEECH_FILTER_LABELS,
        "metrics": SPEECH_FILTER_METRICS,
        "name": SPEECH_FILTER_NAME,
        "rule_id": SPEECH_FILTER_RULE_ID,
        "version": SPEECH_FILTER_VERSION,
    }


def profile_payload() -> dict[str, float | None]:
    """Return the immutable WMT19 speech thresholds."""

    return dict(_PROFILE_PAYLOAD)


def decision_input_id(
    *,
    branch: str,
    speech_input_id: str,
    speech_provider_id: str,
    speech_output: AudioView,
) -> str:
    """Build the stable physical-speech decision identity for one branch."""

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
    }
    return "wmt19-translation-speech-quality-v3:" + _digest(payload)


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
