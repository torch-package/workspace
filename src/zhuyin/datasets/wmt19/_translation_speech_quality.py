"""WMT19 decision identity for the shared speech-quality rule."""

from __future__ import annotations

import hashlib
import json

from anydataset.types import AudioView

from zhuyin.datasets._speech_quality import (
    SPEECH_DECISION_SAMPLES,
    SPEECH_FILTER_LABELS,
    SPEECH_FILTER_METRICS,
    SPEECH_FILTER_NAME,
    SPEECH_FILTER_RULE_ID,
    SPEECH_FILTER_VERSION,
    SpeechQualityFactory,
    evaluator_identity,
    evaluator_payload,
    profile_payload,
    rule_payload,
    speech_quality_rule,
)


def _digest(value: object) -> str:
    encoded = json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def decision_input_id(
    *,
    branch: str,
    speech_input_id: str,
    speech_provider_id: str,
    speech_output: AudioView,
    translation_selection_id: str | None = None,
) -> str:
    """Build the stable speech decision identity for one branch and input selection."""

    if not isinstance(speech_provider_id, str) or not speech_provider_id:
        raise ValueError("speech_provider_id must be a non-empty string.")
    if not isinstance(speech_output, AudioView):
        raise TypeError("speech_output must be an AudioView.")
    if translation_selection_id is not None and not translation_selection_id:
        raise ValueError("translation_selection_id must be non-empty when provided.")
    payload = {
        "branch": branch,
        "speech": {
            "input_id": speech_input_id,
            "output": speech_output.value,
            "provider_id": speech_provider_id,
        },
        "translation_selection_id": translation_selection_id,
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
