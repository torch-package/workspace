"""Script-only access to private WMT19 runtime and reporting contracts.

The public WMT19 facade exposes logical resources, not provider factories,
checkpoint-backed estimators, or report payload helpers. WMT19 workflows use
this module as their single adapter to those workspace-owned implementation
details.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from zhuyin._model_factories import (
    qwen_translation_estimator as _qwen_translation_estimator,
)
from zhuyin._model_factories import (
    qwen_translation_factory as _qwen_translation_factory,
)
from zhuyin.datasets.speech_quality import SpeechQualityProfile
from zhuyin.datasets.speech_quality import evaluator_identity as _evaluator_identity
from zhuyin.datasets.speech_quality import evaluator_payload as _evaluator_payload
from zhuyin.datasets.speech_quality import profile_payload as _profile_payload
from zhuyin.datasets.speech_quality import rule_payload as _rule_payload
from zhuyin.datasets.wmt19._cosyvoice import DEFAULT_PROMPT_ID


@dataclass(frozen=True)
class SpeechQualityReportContract:
    """Serializable identity and limits for the WMT19 speech audit workflow."""

    evaluator_identity: str
    evaluator: dict[str, object]
    profile: dict[str, float | None]
    rule: dict[str, object]


def speech_quality_report_contract(
    profile: SpeechQualityProfile | str,
) -> SpeechQualityReportContract:
    """Resolve the published speech-quality report contract without a model."""

    return SpeechQualityReportContract(
        evaluator_identity=_evaluator_identity(),
        evaluator=_evaluator_payload(),
        profile=_profile_payload(profile),
        rule=_rule_payload(profile),
    )


def qwen_translation_factory(load_options: Any) -> Any:
    """Return the pinned Qwen translation provider factory."""

    return _qwen_translation_factory(load_options)


def qwen_translation_estimator(load_options: Any) -> Any:
    """Return the pinned Qwen translation planning estimator."""

    return _qwen_translation_estimator(load_options)


__all__ = [
    "DEFAULT_PROMPT_ID",
    "SpeechQualityReportContract",
    "qwen_translation_estimator",
    "qwen_translation_factory",
    "speech_quality_report_contract",
]


def speech_input(resource: Any) -> Any:
    """Open the exact production row universe for the standalone cost workflow."""
    return resource._input_factory()()
