"""Committed quality decisions over generated S2ST stage universes.

Translation and speech candidates remain one-to-one materializations.  Their
quality rules publish independent decisions, and public readers intersect the
accepted labels by stable ``sample_id`` without changing physical lineage.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from anydataset.dataset import MapStyleABC
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import SelectionView
from anydataset.filter import DecisionView, FilterRule
from anydataset.quality.rules import QualityLabel
from anydataset.quality.speech import SpeechQuality, SpeechQualityProfile
from anydataset.quality.translation import (
    TranslationQuality,
    TranslationQualityProfile,
)
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta

from .dataset import S2STDataset
from .model import S2STStage, S2STView

DEFAULT_QUALITY_SAMPLES = 100_000
TRANSLATION_QUALITY_RULE = "s2st_translation_quality_v1"
SPEECH_QUALITY_RULE = "s2st_speech_quality_whisper_large_v3_utmos22_v1"
_WHISPER_MODEL = "large-v3"
_UTMOS_REPO = "tarepan/SpeechMOS:v1.2.0"
_UTMOS_MODEL = "utmos22_strong"


@dataclass
class TranslationQualityPredicate:
    """Select the pair profile from canonical language metadata."""

    predicates: dict[tuple[Lang, Lang], TranslationQuality] = field(
        default_factory=dict,
        init=False,
    )

    def __call__(self, sample: Sample):
        pair = (_language(sample, Role.SOURCE), _language(sample, Role.TARGET))
        predicate = self.predicates.get(pair)
        if predicate is None:
            predicate = TranslationQuality(
                TranslationQualityProfile(
                    source_lang=pair[0],
                    target_lang=pair[1],
                )
            )
            self.predicates[pair] = predicate
        return predicate(sample)


@dataclass(frozen=True)
class TranslationQualityFactory:
    def __call__(self) -> TranslationQualityPredicate:
        return TranslationQualityPredicate()


@dataclass(frozen=True)
class SpeechQualityFactory:
    """Build the pinned ASR/MOS evaluator on the assigned filter device."""

    def __call__(self) -> SpeechQuality:
        from anytrain.evaluator.speech import (
            SpeechEvaluator,
            UTMOSEvaluator,
            WhisperASREvaluator,
        )

        device = os.environ.get("ANYDATASET_FILTER_DEVICE", "cpu")
        evaluator = SpeechEvaluator(
            asr=WhisperASREvaluator(model_name=_WHISPER_MODEL, device=device),
            utmos=UTMOSEvaluator(
                repo=_UTMOS_REPO,
                model_name=_UTMOS_MODEL,
                device=device,
                allow_remote_code=True,
            ),
        )
        return SpeechQuality(
            profile=SpeechQualityProfile(),
            evaluator=evaluator,
        )


@dataclass(frozen=True)
class StageDatasetFactory:
    root: Path
    lineage_id: str
    stage: S2STStage

    def __call__(self) -> MapStyleABC:
        return S2STDataset(
            self.root,
            self.lineage_id,
            stage=self.stage,
            view=S2STView(),
        )


def decisions(
    root: Path,
    lineage_id: str,
    stage: S2STStage,
    *,
    max_new_samples: int = DEFAULT_QUALITY_SAMPLES,
) -> DecisionView:
    """Bind one generated stage to its production quality rule."""

    if stage is S2STStage.TRANSLATION:
        rule = FilterRule(
            TRANSLATION_QUALITY_RULE,
            TranslationQualityFactory(),
            version="1",
        )
    elif stage is S2STStage.TTS:
        rule = FilterRule(
            SPEECH_QUALITY_RULE,
            SpeechQualityFactory(),
            version="1",
        )
    else:
        raise ValueError("S2ST quality decisions require translation or TTS stage.")
    return rule.bind(
        dataset_factory=StageDatasetFactory(root, lineage_id, stage),
        labels=QualityLabel.ACCEPT.value,
        input_id=f"s2st:{lineage_id}:{stage.value}",
        metrics=True,
        max_new_samples=max_new_samples,
    )


def load_selected(
    root: Path,
    lineage_id: str,
    stage: S2STStage,
    view: S2STView,
) -> SelectionView:
    """Open accepted stage rows, including every upstream generated gate."""

    selected = decisions(root, lineage_id, stage).load()
    try:
        if stage is S2STStage.TTS:
            translation = decisions(root, lineage_id, S2STStage.TRANSLATION).load()
            try:
                upstream = translation.rebase(selected.universe)
            except BaseException:
                translation.close()
                raise
            selected = SelectionView(
                selected.universe,
                selected.selections + upstream.selections,
                (selected, upstream),
            )
        target = S2STDataset(root, lineage_id, stage=stage, view=view)
        try:
            return selected.project(DatasetUniverse(target))
        except BaseException:
            target.close()
            raise
    except BaseException:
        selected.close()
        raise


def _language(sample: Sample, role: Role) -> Lang:
    reference = (role, Modality.TEXT)
    try:
        item = sample[reference]
    except KeyError as error:
        raise KeyError(f"S2ST quality sample is missing {reference!r}.") from error
    if not isinstance(item, TextItem):
        raise TypeError(f"S2ST quality reference {reference!r} must contain TextItem.")
    language = item.meta.get(TextMeta.LANG)
    if not isinstance(language, Lang) or language is Lang.UND:
        raise ValueError(
            f"S2ST quality reference {reference!r} requires a declared language."
        )
    return language


__all__ = [
    "DEFAULT_QUALITY_SAMPLES",
    "SPEECH_QUALITY_RULE",
    "TRANSLATION_QUALITY_RULE",
    "SpeechQualityFactory",
    "StageDatasetFactory",
    "TranslationQualityFactory",
    "TranslationQualityPredicate",
    "decisions",
    "load_selected",
]
