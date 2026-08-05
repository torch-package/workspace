"""Load native WMT19 text pairs with the standard anydataset quality filter.

``load()`` reads the canonical Hugging Face WMT19 preset and keeps samples
accepted by :class:`anydataset.quality.translation.TranslationQuality`.  The
default filtered contract is currently defined only for Chinese-to-English
text pairs.  Filter partitions are owned by anydataset's normal cache and are
built on first use when no ready generation exists.

``raw()`` exposes the unfiltered WMT19 preset for audits, alternate language
pairs and explicit downstream processing.  This module does not read or reuse
the prepared ``wmt19_tts`` stores.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import auto
from typing import Any

from anydataset import AnyDataset, FilterRule, Lang, Preset
from anydataset.filter import FilteredDataset
from anydataset.quality.rules import QualityLabel
from anydataset.quality.translation import TranslationQuality

from zhuyin._compat import StrEnum
from zhuyin.datasets._wmt19_model_quality import (
    MODEL_FILTER_RULE,
    model_filter_rule,
)
from zhuyin.datasets._wmt19_model_v2_quality import (
    MODEL_V2_FILTER_RULE,
    model_v2_filter_rule,
)

DEFAULT_SPLIT = "train"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "c8a87a86736e7bf10c74c22e9033eba9146774e9"
DEFAULT_FILTER_RULE = "wmt19_zh_en_translation_quality_rules_v2"
DEFAULT_FILTER_LABEL = QualityLabel.ACCEPT.value


class Filter(StrEnum):
    """Published WMT19 filter policies."""

    DEFAULT = auto()
    MODEL_V1 = auto()
    MODEL_V2 = auto()


@dataclass(frozen=True)
class _DatasetFactory:
    split: str
    source_lang: Lang | str
    target_lang: Lang | str
    load_options: tuple[tuple[str, Any], ...]

    def __call__(self) -> AnyDataset:
        return AnyDataset.preset(
            Preset.WMT19,
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            **dict(self.load_options),
        )


@dataclass(frozen=True)
class _QualityFactory:
    source_lang: Lang
    target_lang: Lang

    def __call__(self) -> TranslationQuality:
        return TranslationQuality.from_preset(
            Preset.WMT19,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )


def load(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    filter: Filter | str = Filter.DEFAULT,
    **load_options: Any,
) -> FilteredDataset:
    """Load one WMT19 split selected by a published zh-en filter policy.

    The first call may build an anydataset filter cache.  Filtering is pinned
    to CPU for the default deterministic text-only policy. ``model_v1`` first
    applies that policy, then runs pinned batched Chinese GEC and English CoLA
    models. ``model_v2`` instead starts from raw WMT19 and combines conservative
    deterministic rules with a pinned bilingual scorer. Use :func:`raw` for the
    complete dataset or another language pair.
    """

    source, target = _filtered_languages(source_lang, target_lang)
    revision = Filter(filter)
    options = _load_options(load_options)
    dataset_factory = _DatasetFactory(
        split=split,
        source_lang=source,
        target_lang=target,
        load_options=tuple(options.items()),
    )
    if revision == Filter.MODEL_V2:
        return model_v2_filter_rule().apply(
            dataset_factory=dataset_factory,
            labels=DEFAULT_FILTER_LABEL,
            device="auto",
            batch_size=64,
        )
    lightweight = FilterRule(
        DEFAULT_FILTER_RULE,
        _QualityFactory(source, target),
    ).apply(
        dataset_factory=dataset_factory,
        labels=DEFAULT_FILTER_LABEL,
        device="cpu",
    )
    if revision == Filter.DEFAULT:
        return lightweight
    if revision == Filter.MODEL_V1:
        return model_filter_rule().apply(
            dataset_factory=lightweight.dataset_factory,
            labels=DEFAULT_FILTER_LABEL,
            device="auto",
            batch_size=64,
        )
    raise AssertionError(f"unhandled WMT19 filter policy: {revision!r}.")


def raw(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    **load_options: Any,
) -> AnyDataset:
    """Load one unfiltered native WMT19 preset split."""

    options = _load_options(load_options)
    return _DatasetFactory(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        load_options=tuple(options.items()),
    )()


def filter_rule(value: Filter | str = Filter.DEFAULT) -> FilterRule:
    """Return one published filter rule for reusable workflow execution."""

    revision = Filter(value)
    if revision == Filter.DEFAULT:
        return FilterRule(
            DEFAULT_FILTER_RULE,
            _QualityFactory(DEFAULT_SOURCE_LANG, DEFAULT_TARGET_LANG),
        )
    if revision == Filter.MODEL_V1:
        return model_filter_rule()
    if revision == Filter.MODEL_V2:
        return model_v2_filter_rule()
    raise AssertionError(f"unhandled WMT19 filter policy: {revision!r}.")


def _load_options(values: dict[str, Any]) -> dict[str, Any]:
    options = dict(values)
    revision = options.setdefault("revision", DEFAULT_DATASET_REVISION)
    if not isinstance(revision, str) or not revision:
        raise ValueError("WMT19 dataset revision must be a non-empty string.")
    return options


def _filtered_languages(
    source_lang: Lang | str,
    target_lang: Lang | str,
) -> tuple[Lang, Lang]:
    source = _lang("source_lang", source_lang)
    target = _lang("target_lang", target_lang)
    if (source, target) != (DEFAULT_SOURCE_LANG, DEFAULT_TARGET_LANG):
        raise ValueError(
            "the default WMT19 quality filter is only defined for zh-en; "
            "use raw(...) for another language pair."
        )
    return source, target


def _lang(name: str, value: Lang | str) -> Lang:
    if isinstance(value, Lang):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a Lang or string.")
    try:
        return Lang(value.lower())
    except ValueError as error:
        raise ValueError(f"unsupported WMT19 {name}: {value!r}.") from error


__all__ = [
    "DEFAULT_FILTER_LABEL",
    "DEFAULT_FILTER_RULE",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
    "Filter",
    "MODEL_FILTER_RULE",
    "MODEL_V2_FILTER_RULE",
    "filter_rule",
    "load",
    "raw",
]
