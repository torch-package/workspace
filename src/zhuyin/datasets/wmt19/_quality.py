"""Pinned WMT19 model-backed filter policy predicates."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from anydataset import FilterRule, Lang
from anydataset.filter import FilterDecision
from anydataset.quality import (
    BatchScorer,
    BicleanerAIScorer,
    ChineseGEC,
    PreparedBatchScorer,
    QualityChain,
    QualityLabel,
    Rule,
    TextAcceptability,
    TextFinding,
    TextInspection,
    TranslationFinding,
    TranslationInspection,
    TranslationQualityProfile,
)
from anydataset.types import Role, Sample

from zhuyin.models import WMT19_BICLEANER, WMT19_COLA, WMT19_GEC

MODEL_FILTER_RULE = "wmt19_zh_en_model_quality_v1"
MODEL_V2_FILTER_RULE = "wmt19_zh_en_model_quality_v2"
_MODEL_FILTER_RULE_ID = "wmt19_zh_en_model_quality"

GEC_MODEL = WMT19_GEC.repo
GEC_MODEL_REVISION = WMT19_GEC.revision
GEC_MAX_EDIT_RATIO = 0.05
GEC_MAX_INPUT_TOKENS = 256
GEC_MAX_NEW_TOKENS = 256

ACCEPTABILITY_MODEL = WMT19_COLA.repo
ACCEPTABILITY_MODEL_REVISION = WMT19_COLA.revision
ACCEPTABILITY_MIN_SCORE = 0.7
ACCEPTABILITY_MAX_INPUT_TOKENS = 256

BICLEANER_PACKAGE_VERSION = "3.6"
BICLEANER_MODEL = WMT19_BICLEANER.repo
BICLEANER_MODEL_REVISION = WMT19_BICLEANER.revision
BICLEANER_ACCEPT_MIN_SCORE = 0.45
BICLEANER_REJECT_MAX_SCORE = 0.2
BICLEANER_THRESHOLD_MARGIN = 0.001

# Preserve the published cache generation while moving inference into AnyDataset.
_MODEL_V1_CONTENT_ID = "5c48c0efa9e57a1bf9474ab4520903063dcf74586f8f6aea80e389c7a6523689"
_MODEL_V2_CONTENT_ID = "a51516c64ba834c1781d67eaa094228a73d1cc9f83fd4e591490ca46b1cf8b0c"
_FILTER_DEVICE_ENV = "ANYDATASET_FILTER_DEVICE"

_HARD_TEXT = frozenset(
    {
        TextFinding.LANG_MISMATCH,
        TextFinding.INVALID_TEXT,
        TextFinding.EMPTY_TEXT,
        TextFinding.LONG_REPEATED_RUN,
    }
)
_SOFT_TEXT = frozenset(
    {
        TextFinding.CONTROL_CHARS,
        TextFinding.SCRIPT_MISMATCH,
        TextFinding.SCRIPT_LOW,
    }
)
_HARD_PAIR = frozenset(
    {
        TranslationFinding.INVALID_PAIR_TEXT,
        TranslationFinding.TARGET_EXTREMELY_SHORT,
        TranslationFinding.TARGET_EXTREMELY_LONG,
        TranslationFinding.PLACEHOLDER_MISMATCH,
        TranslationFinding.HTML_TAG_MISMATCH,
    }
)
_SOFT_PAIR = frozenset(
    {
        TranslationFinding.TARGET_SHORT,
        TranslationFinding.TARGET_LONG,
        TranslationFinding.IDENTICAL_TEXT,
        TranslationFinding.COMPLEX_NUMBERS,
        TranslationFinding.NUMBER_VALUE_MISMATCH,
    }
)
_PROFILE = TranslationQualityProfile(source_lang=Lang.ZH, target_lang=Lang.EN)


@dataclass(frozen=True)
class ModelV1Factory:
    """Construct the pinned GEC then acceptability chain in one worker."""

    device_env: str = _FILTER_DEVICE_ENV

    def __call__(self) -> QualityChain:
        device = os.environ.get(self.device_env, "cpu")
        dtype = "bfloat16" if device.startswith("cuda") else None
        gec_model = str(WMT19_GEC.ensure())
        acceptability_model = str(WMT19_COLA.ensure())
        return QualityChain(
            (
                Rule(
                    "source_zh_gec",
                    ChineseGEC(
                        Role.SOURCE,
                        max_edit_ratio=GEC_MAX_EDIT_RATIO,
                        model=gec_model,
                        device=device,
                        max_length=GEC_MAX_INPUT_TOKENS,
                        max_new_tokens=GEC_MAX_NEW_TOKENS,
                        do_sample=False,
                        num_beams=1,
                        dtype=dtype,
                    ),
                ),
                Rule(
                    "target_acceptability",
                    TextAcceptability(
                        Role.TARGET,
                        Lang.EN,
                        min_score=ACCEPTABILITY_MIN_SCORE,
                        model=acceptability_model,
                        device=device,
                        max_length=ACCEPTABILITY_MAX_INPUT_TOKENS,
                        dtype=dtype,
                    ),
                ),
            )
        )


@dataclass(frozen=True)
class ModelV2Factory:
    """Construct the pinned inspection and bilingual scorer in one worker."""

    device_env: str = _FILTER_DEVICE_ENV

    def __call__(self) -> ModelV2Quality:
        device = os.environ.get(self.device_env, "cpu")
        model_path = WMT19_BICLEANER.ensure()
        return ModelV2Quality(
            BicleanerAIScorer(
                model=BICLEANER_MODEL,
                revision=BICLEANER_MODEL_REVISION,
                model_path=model_path,
                package_version=BICLEANER_PACKAGE_VERSION,
                source_lang=Lang.EN,
                target_lang=Lang.ZH,
                device=device,
            )
        )


class ModelV2Quality:
    """Apply shared structured inspection before one batched bilingual score."""

    def __init__(self, scorer: BatchScorer) -> None:
        self.scorer = scorer

    def __call__(self, sample: Sample) -> FilterDecision:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> tuple[FilterDecision, ...]:
        return self.score_prepared(self.prepare_batch(samples))

    def prepare_batch(self, samples: Sequence[Sample]) -> object:
        samples = tuple(samples)
        inspections = tuple(
            TranslationInspection.from_sample(sample, Lang.ZH, Lang.EN) for sample in samples
        )
        states = tuple(_state(inspection) for inspection in inspections)
        selected = tuple(index for index, state in enumerate(states) if not state.hard)
        scorer_batch: object | None = None
        scorer_prepared = isinstance(self.scorer, PreparedBatchScorer)
        if selected:
            # The pinned checkpoint is English -> Chinese, opposite WMT's row order.
            source = tuple(states[index].target for index in selected)
            target = tuple(states[index].source for index in selected)
            if scorer_prepared:
                scorer = cast(PreparedBatchScorer, self.scorer)
                scorer_batch = scorer.prepare_batch(source, target)
            else:
                scorer_batch = (source, target)
        return _PreparedModelV2Batch(
            states=states,
            selected=selected,
            scorer_batch=scorer_batch,
            scorer_prepared=scorer_prepared,
        )

    def score_prepared(self, prepared: object) -> tuple[FilterDecision, ...]:
        if not isinstance(prepared, _PreparedModelV2Batch):
            raise TypeError("invalid prepared model-v2 batch.")
        scores: dict[int, float] = {}
        if prepared.selected:
            if prepared.scorer_prepared:
                scorer = cast(PreparedBatchScorer, self.scorer)
                values = scorer.score_prepared(prepared.scorer_batch)
            else:
                if not isinstance(prepared.scorer_batch, tuple):
                    raise TypeError("invalid model-v2 scorer batch.")
                source, target = prepared.scorer_batch
                values = self.scorer.call_batch(source, target)
            values = tuple(values)
            if len(values) != len(prepared.selected):
                raise ValueError(
                    "model-v2 scorer must return one score per selected sample."
                )
            scores.update(zip(prepared.selected, values, strict=True))
        return tuple(
            _decision(state, scores.get(index))
            for index, state in enumerate(prepared.states)
        )


@dataclass(frozen=True)
class _State:
    source: str
    target: str
    source_chars: int
    target_chars: int
    char_ratio: float
    hard: tuple[str, ...]
    soft: tuple[str, ...]


@dataclass(frozen=True)
class _PreparedModelV2Batch:
    states: tuple[_State, ...]
    selected: tuple[int, ...]
    scorer_batch: object | None
    scorer_prepared: bool


def _state(inspection: TranslationInspection) -> _State:
    text_findings = (
        (inspection.source, inspection.source.findings()),
        (inspection.target, inspection.target.findings()),
    )
    hard = [
        _text_flag(item, finding)
        for item, findings in text_findings
        for finding in findings
        if finding in _HARD_TEXT
    ]
    soft = [
        _text_flag(item, finding)
        for item, findings in text_findings
        for finding in findings
        if finding in _SOFT_TEXT
    ]
    pair = inspection.findings(_PROFILE)
    hard.extend(_pair_flag(finding) for finding in pair if finding in _HARD_PAIR)
    soft.extend(_pair_flag(finding) for finding in pair if finding in _SOFT_PAIR)
    if inspection.source.replacement_chars:
        soft.append("source_replacement_chars")
    if inspection.target.replacement_chars:
        soft.append("target_replacement_chars")
    if inspection.source.text.strip() == inspection.target.text.strip():
        soft.append("identical_text")
    return _State(
        source=inspection.source.text,
        target=inspection.target.text,
        source_chars=inspection.source.chars,
        target_chars=inspection.target.chars,
        char_ratio=inspection.char_ratio,
        hard=tuple(dict.fromkeys(hard)),
        soft=tuple(dict.fromkeys(soft)),
    )


def _text_flag(inspection: TextInspection, finding: TextFinding) -> str:
    return f"{inspection.role.value}_{finding.value}"


def _pair_flag(finding: TranslationFinding) -> str:
    if finding is TranslationFinding.PLACEHOLDER_MISMATCH:
        return "strict_placeholder_mismatch"
    return finding.value


def _decision(state: _State, score: float | None) -> FilterDecision:
    flags = list(state.hard + state.soft)
    if state.hard:
        label = QualityLabel.REJECT
    else:
        if score is None:
            raise RuntimeError("Bicleaner batch output is missing one selected sample.")
        if score < BICLEANER_REJECT_MAX_SCORE - BICLEANER_THRESHOLD_MARGIN:
            flags.append("bicleaner_score_reject")
            label = QualityLabel.REJECT
        elif score < BICLEANER_ACCEPT_MIN_SCORE + BICLEANER_THRESHOLD_MARGIN:
            flags.append("bicleaner_score_review")
            if _near_threshold(score):
                flags.append("bicleaner_score_threshold_margin")
            label = QualityLabel.REVIEW
        elif state.soft:
            label = QualityLabel.REVIEW
        else:
            label = QualityLabel.ACCEPT
    return FilterDecision(
        label=label,
        metrics={
            "decision": label.value,
            "flags": flags,
            "bicleaner_score": None if score is None else round(score, 6),
            "source_chars": state.source_chars,
            "target_chars": state.target_chars,
            "char_ratio": round(state.char_ratio, 6),
        },
    )


def _near_threshold(score: float) -> bool:
    return any(
        abs(score - threshold) <= BICLEANER_THRESHOLD_MARGIN
        for threshold in (BICLEANER_REJECT_MAX_SCORE, BICLEANER_ACCEPT_MIN_SCORE)
    )


def model_v1_rule() -> FilterRule:
    return FilterRule(
        MODEL_FILTER_RULE,
        ModelV1Factory(),
        rule_id=_MODEL_FILTER_RULE_ID,
        version="1",
        content_id=_MODEL_V1_CONTENT_ID,
    )


def model_v2_rule() -> FilterRule:
    return FilterRule(
        MODEL_V2_FILTER_RULE,
        ModelV2Factory(),
        rule_id=_MODEL_FILTER_RULE_ID,
        version="2",
        content_id=_MODEL_V2_CONTENT_ID,
    )


__all__ = ["MODEL_FILTER_RULE", "MODEL_V2_FILTER_RULE", "model_v1_rule", "model_v2_rule"]
