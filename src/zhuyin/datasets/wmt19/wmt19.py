"""Load native WMT19 text pairs and derive aligned dynamic views.

``WMT19`` is the immutable chain entrance. Text filters remain logical
selections, while ``synthesize("cosyvoice3")`` and later ``tokenize("longcat")``
materialize their complete universes independently of those selections.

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

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import auto
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anydataset import AnyDataset, FilterRule, Lang, Preset
from anydataset.filter import FilteredDataset
from anydataset.quality.rules import QualityLabel
from anydataset.quality.translation import TranslationQuality

from zhuyin._compat import StrEnum
from zhuyin.datasets._filtering import (
    FilterBinding,
    bind_filter,
    selection_factory,
)
from zhuyin.datasets._wmt19_model_quality import (
    MODEL_FILTER_RULE,
    model_filter_rule,
)
from zhuyin.datasets._wmt19_model_v2_quality import (
    MODEL_V2_FILTER_RULE,
    model_v2_filter_rule,
)

from ._cosyvoice import DEFAULT_PROMPT_ID, DEFAULT_PROMPT_TEXT

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import DecisionView, FilterLabel

    from .synthesis import SpeechSynthesis

DEFAULT_SPLIT = "train"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "c8a87a86736e7bf10c74c22e9033eba9146774e9"
DEFAULT_FILTER_RULE = "translation_quality_rules_v2"
DEFAULT_FILTER_LABEL = QualityLabel.ACCEPT.value
DEFAULT_DECISION_SAMPLES = 100_000


class Filter(StrEnum):
    """Published WMT19 filter policies."""

    DEFAULT = auto()
    MODEL_V1 = auto()
    MODEL_V2 = auto()


@dataclass(frozen=True)
class WMT19:
    """Immutable native WMT19 resource for dynamic derived-view chains.

    ``filter()`` only appends a decision selection over the native text universe.
    ``synthesize()`` owns the physical transform independently, so changing a
    selection never changes the waveform store or provider identity.
    """

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_DATASET_REVISION
    load_options: tuple[tuple[str, Any], ...] = ()
    filters: tuple[FilterBinding, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        _validate_split(self.split)
        _lang("source_lang", self.source_lang)
        _lang("target_lang", self.target_lang)
        if not isinstance(self.revision, str) or not self.revision:
            raise ValueError("WMT19 revision must be a non-empty string.")
        if not isinstance(self.load_options, tuple):
            raise TypeError("WMT19 load_options must be a tuple of key/value pairs.")
        if any(
            not isinstance(entry, tuple)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not entry[0]
            for entry in self.load_options
        ):
            raise TypeError("WMT19 load_options entries must be non-empty string key/value pairs.")
        if any(not isinstance(binding, FilterBinding) for binding in self.filters):
            raise TypeError("WMT19 filters must contain FilterBinding values.")

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> WMT19:
        """Append one full-universe text decision selection."""

        return replace(self, filters=self.filters + (bind_filter(rule, labels),))

    def load(self) -> MapStyleABC:
        """Open the native text universe with committed decision selections."""

        factory = self._selection_factory()
        return self._dataset_factory()() if factory is None else factory()

    def synthesize(
        self,
        provider: str = "cosyvoice3",
        *,
        root: str | PathLike[str] | None = None,
        reference_seconds: float | None = None,
        model: str | None = None,
        revision: str | None = None,
        model_path: str | PathLike[str] | None = None,
        prompt_audio: str | PathLike[str] | None = None,
        prompt_text: str = DEFAULT_PROMPT_TEXT,
        prompt_id: str = DEFAULT_PROMPT_ID,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = False,
        load_vllm: bool = False,
        max_concurrency: int = 1,
        load_trt: bool = False,
        fp16: bool = False,
        speed: float = 1.0,
        text_frontend: bool = True,
    ) -> SpeechSynthesis:
        """Derive a paired source/target waveform universe.

        CosyVoice2/3 use one fixed seed prompt for source speech, then use the
        generated source waveform and source text as the pair-local target
        prompt. ``prompt_audio`` may also be supplied through
        ``COSYVOICE_PROMPT_AUDIO`` when the provider is CosyVoice. Explicit
        ``provider="moss"`` keeps the legacy store and provider contract.
        """

        from .synthesis import SpeechSynthesis

        return SpeechSynthesis(
            source=self,
            provider=provider,
            root=root,
            reference_seconds=reference_seconds,
            model=model,
            revision=revision,
            model_path=model_path,
            prompt_audio=prompt_audio,
            prompt_text=prompt_text,
            prompt_id=prompt_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            load_vllm=load_vllm,
            max_concurrency=max_concurrency,
            load_trt=load_trt,
            fp16=fp16,
            speed=speed,
            text_frontend=text_frontend,
        )

    def _dataset_factory(self) -> _DatasetFactory:
        options = dict(self.load_options)
        if "revision" in options:
            raise ValueError("WMT19 load_options must not override revision.")
        options["revision"] = self.revision
        return _DatasetFactory(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            load_options=tuple(options.items()),
        )

    def _selection_factory(self):
        return selection_factory(self._dataset_factory(), self.filters)


@dataclass(frozen=True)
class _DatasetFactory:
    split: str
    source_lang: Lang | str
    target_lang: Lang | str
    load_options: tuple[tuple[str, Any], ...]

    @property
    def spec_id(self) -> str:
        """Return the pinned native WMT19 source identity without loading data."""

        return Preset.WMT19.spec(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            **dict(self.load_options),
        ).id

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
    """Load one WMT19 split selected by a pinned zh-en filter policy.

    The first call may build an anydataset filter cache.  Filtering is pinned
    to CPU for the default deterministic text-only policy. ``model_v1`` first
    applies that policy, then runs pinned batched Chinese GEC and English CoLA
    models. ``model_v2`` instead starts from raw WMT19 and combines conservative
    deterministic rules with a pinned bilingual scorer. Use :func:`raw` for the
    complete dataset or another language pair.
    """

    _validate_split(split)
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

    _validate_split(split)
    options = _load_options(load_options)
    return _DatasetFactory(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        load_options=tuple(options.items()),
    )()


def decisions(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    filter: Filter | str = Filter.DEFAULT,
    max_new_samples: int = DEFAULT_DECISION_SAMPLES,
    **load_options: Any,
) -> DecisionView:
    """Bind one WMT19 filter policy to explicit committed-prefix decisions."""

    _validate_split(split)
    source, target = _filtered_languages(source_lang, target_lang)
    revision = Filter(filter)
    if revision not in {Filter.DEFAULT, Filter.MODEL_V2}:
        raise ValueError(
            "incremental WMT19 decision production is currently defined for "
            "the default lightweight and model_v2 policies only."
        )
    options = _load_options(load_options)
    dataset_factory = _DatasetFactory(
        split=split,
        source_lang=source,
        target_lang=target,
        load_options=tuple(options.items()),
    )
    return filter_rule(revision).bind(
        dataset_factory=dataset_factory,
        labels=DEFAULT_FILTER_LABEL,
        input_id=dataset_factory.spec_id,
        metrics=revision is Filter.MODEL_V2,
        max_new_samples=max_new_samples,
    )


def filter_rule(value: Filter | str = Filter.DEFAULT) -> FilterRule:
    """Return one pinned filter rule for reusable workflow execution."""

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


def _validate_split(split: object) -> str:
    if not isinstance(split, str):
        raise TypeError("WMT19 split must be a string.")
    if not split:
        raise ValueError("WMT19 split must be a non-empty string.")
    if split == "." or Path(split).is_absolute() or "/" in split or "\\" in split or ".." in split:
        raise ValueError(
            "WMT19 split must be one relative Hugging Face split expression "
            "without path separators, '.' or '..'."
        )
    return split


__all__ = [
    "DEFAULT_FILTER_LABEL",
    "DEFAULT_FILTER_RULE",
    "DEFAULT_DECISION_SAMPLES",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
    "Filter",
    "MODEL_FILTER_RULE",
    "MODEL_V2_FILTER_RULE",
    "WMT19",
    "decisions",
    "filter_rule",
    "load",
    "raw",
]
