"""Common Voice speech-quality rule using the workspace's pinned thresholds."""

from __future__ import annotations

import hashlib
import json

from anydataset import FilterRule

from .speech_quality import SpeechQualityFactory, evaluator_identity, profile_payload

SPEECH_EVALUATOR_ID = evaluator_identity()
SPEECH_QUALITY_PROFILE = profile_payload()

SPEECH_FILTER_NAME = "common_voice_speech_quality_v1"
SPEECH_FILTER_RULE_ID = "common_voice_speech_quality"
SPEECH_FILTER_VERSION = "1"
SPEECH_FILTER_LABELS = ("accept",)
SPEECH_FILTER_METRICS = True
SPEECH_DECISION_SAMPLES = 1_000


def _content_id() -> str:
    payload = {
        "dataset": "common_voice",
        "evaluator_identity": SPEECH_EVALUATOR_ID,
        "profile": SPEECH_QUALITY_PROFILE,
    }
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


CONTENT_ID = _content_id()


def speech_quality_rule() -> FilterRule:
    """Return the stable Common Voice speech-quality rule."""

    return FilterRule(
        SPEECH_FILTER_NAME,
        SpeechQualityFactory(),
        rule_id=SPEECH_FILTER_RULE_ID,
        version=SPEECH_FILTER_VERSION,
        content_id=CONTENT_ID,
    )


__all__ = [
    "CONTENT_ID",
    "SPEECH_DECISION_SAMPLES",
    "SPEECH_FILTER_LABELS",
    "SPEECH_FILTER_METRICS",
    "SPEECH_FILTER_NAME",
    "SPEECH_FILTER_RULE_ID",
    "SPEECH_FILTER_VERSION",
    "speech_quality_rule",
]
