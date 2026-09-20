"""Open the pinned native WMT19 source and committed filter selections.

``WMT19`` is the immutable chain entrance. Text filters remain logical
selections, while ``synthesize("cosyvoice3")`` and later ``tokenize("longcat")``
materialize their complete universes independently of those selections.

``WMT19().load()`` is the only raw source-load meaning. ``with_policy()`` and
``filter()`` attach read-only decision pipelines; loading them never constructs
a predicate or produces a missing decision catalog.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

from anydataset import AnyDataset, FilterRule, Lang, Preset, Spec
from anydataset.filter import DecisionSource, FilterPipeline, FilterStage
from anydataset.presets import WMT19 as WMT19Dataset

from ._cosyvoice import DEFAULT_PROMPT_ID, DEFAULT_PROMPT_TEXT
from ._filter_policy import (
    DEFAULT_DECISION_SAMPLES,
    DEFAULT_FILTER_LABEL,
    DEFAULT_FILTER_RULE,
    Execution,
    Filter,
    Policy,
    Stage,
    policy,
)
from ._legacy_model_v2 import open_legacy_model_v2
from ._quality import MODEL_FILTER_RULE, MODEL_V2_FILTER_RULE

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import (
        BoundFilterPipeline,
        DecisionView,
        FilterFactory,
        FilterLabel,
    )

    from .synthesis import SpeechSynthesis

DEFAULT_SPLIT = "train"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "c8a87a86736e7bf10c74c22e9033eba9146774e9"
_RESERVED_LOAD_OPTIONS = frozenset(
    {"config_name", "revision", "source_lang", "split", "target_lang"}
)


@dataclass(frozen=True)
class WMT19:
    """Immutable native WMT19 resource for dynamic derived-view chains.

    ``with_policy()`` appends a complete published policy. ``filter()`` appends
    one caller-owned rule over the native text universe.
    ``synthesize()`` owns the physical transform independently, so changing a
    selection never changes the waveform store or provider identity.
    """

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_DATASET_REVISION
    load_options: tuple[tuple[str, Any], ...] = ()
    filters: tuple[FilterStage, ...] = field(default=(), repr=False)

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
        names = tuple(entry[0] for entry in self.load_options)
        if len(set(names)) != len(names):
            raise ValueError("WMT19 load_options keys must be unique.")
        reserved = sorted(set(names) & _RESERVED_LOAD_OPTIONS)
        if reserved:
            raise ValueError(f"WMT19 load_options reserve {', '.join(reserved)}.")
        if not isinstance(self.filters, tuple) or any(
            not isinstance(stage, FilterStage) for stage in self.filters
        ):
            raise TypeError("WMT19 filters must contain FilterStage values.")

    @property
    def spec(self) -> Spec:
        """Return the pinned physical source identity without loading data."""

        return _spec(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            revision=self.revision,
            load_options=self.load_options,
        )

    def with_policy(self, value: Filter | str = Filter.DEFAULT) -> WMT19:
        """Append one complete published policy without opening its decisions."""

        _filtered_languages(self.source_lang, self.target_lang)
        resolved = policy(value)
        return replace(self, filters=self.filters + resolved.pipeline.stages)

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        metrics: bool = False,
    ) -> WMT19:
        """Append one full-universe text decision selection."""

        stage = FilterStage.create(rule, labels, metrics=metrics)
        return replace(self, filters=self.filters + (stage,))

    def load(self) -> MapStyleABC:
        """Open the native text universe with committed decision selections."""

        factory = self.selection()
        return self._dataset_factory()() if factory is None else factory()

    def selection(self) -> BoundFilterPipeline | None:
        """Bind committed decisions without opening the physical source."""

        return self._selection_factory()

    def decisions(
        self,
        value: Filter | str = Filter.DEFAULT,
        *,
        max_new_samples: int = DEFAULT_DECISION_SAMPLES,
        factories: Mapping[str, FilterFactory] | None = None,
    ) -> tuple[DecisionView, ...]:
        """Bind every stage of one published policy to this source."""

        _filtered_languages(self.source_lang, self.target_lang)
        return policy(value).decisions(
            dataset_factory=self._dataset_factory(),
            input_id=self.spec.id,
            max_new_samples=max_new_samples,
            factories=factories,
            source=self._decision_source(),
            # The source is pinned to an immutable dataset revision and existing
            # decision catalogs intentionally use its positional spec identities.
            allow_positional_sample_ids=True,
        )

    def synthesize(
        self,
        provider: str = "cosyvoice3",
        *,
        root: str | PathLike[str] | None = None,
        speaker_ids: Sequence[str] | None = None,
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

        Qwen assigns one deterministic speaker to both native WMT roles and uses
        the pinned vLLM-Omni/Opus backend. CosyVoice2/3 use one fixed seed prompt
        for source speech, then use the generated source waveform and source text
        as the pair-local target prompt. ``prompt_audio`` may also be supplied through
        ``COSYVOICE_PROMPT_AUDIO`` when the provider is CosyVoice. Explicit
        ``provider="moss"`` keeps the legacy store and provider contract.
        """

        from .synthesis import SpeechSynthesis

        return SpeechSynthesis(
            source=self,
            provider=provider,
            root=root,
            speaker_ids=None if speaker_ids is None else tuple(speaker_ids),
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
        return _DatasetFactory(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            revision=self.revision,
            load_options=self.load_options,
        )

    def _selection_factory(self) -> BoundFilterPipeline | None:
        pipeline = FilterPipeline(self.filters)
        if not pipeline:
            return None
        return pipeline.selection_factory(
            self._dataset_factory(),
            input_id=self.spec.id,
            max_new_samples=DEFAULT_DECISION_SAMPLES,
            source=self._decision_source(),
        )

    def _decision_source(self) -> DecisionSource:
        return DecisionSource.dataset(
            WMT19Dataset,
            catalog_id=self.spec.id,
            spec=self.spec,
        )


@dataclass(frozen=True)
class _DatasetFactory:
    split: str
    source_lang: Lang | str
    target_lang: Lang | str
    revision: str
    load_options: tuple[tuple[str, Any], ...]

    @property
    def spec_id(self) -> str:
        """Return the pinned native WMT19 source identity without loading data."""

        return _spec(
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            revision=self.revision,
            load_options=self.load_options,
        ).id

    def __call__(self) -> AnyDataset:
        return AnyDataset.preset(
            Preset.WMT19,
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            revision=self.revision,
            **dict(self.load_options),
        )


def _spec(
    *,
    split: str,
    source_lang: Lang | str,
    target_lang: Lang | str,
    revision: str,
    load_options: tuple[tuple[str, Any], ...],
) -> Spec:
    return Preset.WMT19.spec(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        revision=revision,
        **dict(load_options),
    )


def load(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    filter: Filter | str = Filter.DEFAULT,
    revision: str = DEFAULT_DATASET_REVISION,
    **load_options: Any,
) -> MapStyleABC:
    """Compatibility facade that opens one committed published policy."""

    return (
        WMT19(
            split=split,
            source_lang=source_lang,
            target_lang=target_lang,
            revision=revision,
            load_options=tuple(load_options.items()),
        )
        .with_policy(filter)
        .load()
    )


def load_legacy_model_v2(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    revision: str = DEFAULT_DATASET_REVISION,
    labels: Sequence[str] | str = DEFAULT_FILTER_LABEL,
    **load_options: Any,
) -> MapStyleABC:
    """Open the ready model_v2 filter-generation accept set without decisions."""

    return open_legacy_model_v2(
        WMT19(
            split=split,
            source_lang=source_lang,
            target_lang=target_lang,
            revision=revision,
            load_options=tuple(load_options.items()),
        ),
        labels=labels,
    )


def raw(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    revision: str = DEFAULT_DATASET_REVISION,
    **load_options: Any,
) -> MapStyleABC:
    """Compatibility facade for the canonical raw resource load."""

    return WMT19(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        revision=revision,
        load_options=tuple(load_options.items()),
    ).load()


def decisions(
    *,
    split: str = DEFAULT_SPLIT,
    source_lang: Lang | str = DEFAULT_SOURCE_LANG,
    target_lang: Lang | str = DEFAULT_TARGET_LANG,
    filter: Filter | str = Filter.DEFAULT,
    max_new_samples: int = DEFAULT_DECISION_SAMPLES,
    revision: str = DEFAULT_DATASET_REVISION,
    **load_options: Any,
) -> tuple[DecisionView, ...]:
    """Bind every stage of one complete policy to the pinned raw universe."""

    resource = WMT19(
        split=split,
        source_lang=source_lang,
        target_lang=target_lang,
        revision=revision,
        load_options=tuple(load_options.items()),
    )
    return resource.decisions(
        filter,
        max_new_samples=max_new_samples,
    )


def filter_rule(value: Filter | str = Filter.DEFAULT) -> FilterRule:
    """Return the sole stage of a policy, rejecting multi-stage policies."""

    resolved = policy(value)
    if len(resolved.stages) != 1:
        raise ValueError(
            f"WMT19 policy {resolved.name.value!r} has multiple stages; "
            "consume the complete policy instead."
        )
    return resolved.stages[0].rule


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
    "Execution",
    "Filter",
    "MODEL_FILTER_RULE",
    "MODEL_V2_FILTER_RULE",
    "Policy",
    "Stage",
    "WMT19",
    "decisions",
    "filter_rule",
    "load",
    "load_legacy_model_v2",
    "policy",
    "raw",
]
