"""Load Common Voice resources and derive incrementally materialized token views.

``CommonVoice`` is the primary immutable resource entrance. ``filter()`` binds
an upstream AnyDataset selection and ``tokenize()`` derives a native AnyTrain
audio-token view over the complete source universe. Filtered token views project
the same physical token store by stable sample identity. ``load()`` opens the
fixed committed prefix read-only; only ``produce()`` loads the tokenizer and
advances durable coverage through the shared physical root.

Experiment-specific resources such as speaker vocabularies or run directories
stay outside this loader. Each resource selects one language and one corpus
split; corpus version and TSV layout are inferred from the Common Voice
directory structure.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from anydataset.filter import (
    DecisionSource,
    DecisionView,
    FilterLabel,
    FilterPipeline,
    FilterRule,
    MaxAudioDuration,
)
from anydataset.store import MaterializedViewAccess, MaterializedViewBinding

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import (
    staging_dir as tokenization_staging_dir,
)
from zhuyin.datasets.speech_quality import (
    SPEECH_FILTER_LABELS,
    SPEECH_FILTER_METRICS,
    speech_quality_rule,
)
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.presets.common_voice import CommonVoice as AnyDatasetCommonVoice
    from anydataset.types import AudioView, Schema, Spec
else:
    AnyDatasetCommonVoice = Any


DEFAULT_SPLIT = "train"
DEFAULT_LANGUAGE = "en"
DEFAULT_SPEECH_SAMPLE_RATE = 16_000
DATASET_NAME = "common_voice"
_TOKENIZED_DATASET_NAME = "common_voice_tokenized"
_LONGCAT_PRESET = "longcat"
_LONGCAT_DURATION_RULE_NAME = "common_voice_longcat_duration_v1"
_LONGCAT_DURATION_RULE_ID = "common_voice_longcat_duration"
_LONGCAT_DURATION_RULE_VERSION = "1"

_SOURCE_ID_REVISION = 1
# This is a Common Voice producer window, not part of the shared quality rule.
_DECISION_SAMPLES = 100_000
_LONGCAT_PRESET = "longcat"
_SPLITS = frozenset(
    {
        "train",
        "dev",
        "test",
        "validated",
        "invalidated",
        "other",
    }
)


@dataclass(frozen=True)
class _LongCatDurationFactory:
    """Construct the metadata-only LongCat duration predicate in workers."""

    seconds: float

    def __call__(self) -> MaxAudioDuration:
        return MaxAudioDuration(self.seconds)


def longcat_duration_rule(seconds: float = 30.0) -> FilterRule:
    """Return the stable duration rule for a tokenized LongCat view."""

    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        raise TypeError("LongCat duration must be a number.")
    seconds = float(seconds)
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError("LongCat duration must be finite and positive.")
    payload = {
        "dataset": _TOKENIZED_DATASET_NAME,
        "max_duration_seconds": seconds,
        "tokenizer": _LONGCAT_PRESET,
    }
    content = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return FilterRule(
        _LONGCAT_DURATION_RULE_NAME,
        _LongCatDurationFactory(seconds),
        rule_id=_LONGCAT_DURATION_RULE_ID,
        version=_LONGCAT_DURATION_RULE_VERSION,
        content_id=f"sha256:{hashlib.sha256(content).hexdigest()}",
    )


@dataclass(frozen=True)
class CommonVoice:
    """Immutable Common Voice source resource.

    ``filter()`` returns the same resource type with a stable upstream filter
    selection. ``tokenize()`` owns that resource rather than a detached dataset
    name, so source indexes and tokenized indexes remain naturally aligned.
    """

    root: str | PathLike[str] | None = None
    split: str = DEFAULT_SPLIT
    language: str = DEFAULT_LANGUAGE
    sample_rate: int | None = None
    filters: FilterPipeline = field(default_factory=FilterPipeline, repr=False)

    def __post_init__(self) -> None:
        _validate_language(self.language)
        _validate_split(self.split, context="Common Voice")
        _validate_sample_rate(self.sample_rate)
        if not isinstance(self.filters, FilterPipeline):
            raise TypeError("Common Voice filters must be a FilterPipeline.")

    def load(self) -> MapStyleABC:
        """Load the raw or filtered Common Voice logical source."""

        factory = self._dataset_factory()
        if not self.filters:
            return factory()
        return _CommonVoiceSelectionFactory(factory, self.filters)()

    def freeze(self) -> CommonVoice:
        """Pin the currently discovered corpus directory for repeatable reads.

        Common Voice roots may contain more than one corpus version. Freezing
        once before loading makes the physical snapshot and every derived
        identity refer to the same version even if a newer directory appears
        later in the process.
        """

        factory, _input_id = self._dataset_factory().resolve()
        return replace(self, root=factory.root)

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        metrics: bool = False,
    ) -> CommonVoice:
        """Append one committed decision stage in declaration order."""

        return replace(
            self,
            filters=self.filters.append(rule, labels, metrics=metrics),
        )

    def quality(self) -> CommonVoice:
        """Append the shared published speech-quality selection."""

        return self.filter(
            speech_quality_rule(),
            labels=SPEECH_FILTER_LABELS,
            metrics=SPEECH_FILTER_METRICS,
        )

    def quality_decisions(self) -> DecisionView:
        """Bind shared speech-quality decisions to this corpus snapshot."""

        source = self._dataset_factory()
        factory, input_id = source.resolve()
        return speech_quality_rule().bind(
            dataset_factory=factory,
            labels=SPEECH_FILTER_LABELS,
            input_id=input_id,
            metrics=SPEECH_FILTER_METRICS,
            max_new_samples=_DECISION_SAMPLES,
            source=source.decision_source(),
        )

    def tokenize(
        self,
        tokenizer: str = _LONGCAT_PRESET,
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[CommonVoice]:
        """Derive one native AnyTrain audio-token view from this source."""

        canonical = None if root is None else _expand(root)
        return TokenizedView(self, tokenizer, canonical)

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        descriptor = audio_tokenizer_binding(tokenizer)
        _validate_stable_filters(self.filters)
        relative = Path(descriptor.preset) / self.language / self.split
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else asset_root("common_voice/tokenized") / relative
        )
        staging_base = asset_root("common_voice/tokenized/staging") / relative
        source = self._dataset_factory(
            sample_rate=descriptor.spec.sample_rate,
        )
        source_factory, input_id = source.resolve()
        selection_factory = self.filters.selection_factory(
            source_factory,
            input_id=input_id,
            max_new_samples=_DECISION_SAMPLES,
            source=source.decision_source(),
        )
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            staging_dir=tokenization_staging_dir(
                staging_base,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=self.split,
            dataset_factory=source_factory,
            selection_factory=selection_factory,
            input_id=input_id,
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=_keep_schema(),
            schema=_schema(descriptor.output),
        )

    def _dataset_factory(self, *, sample_rate: int | None = None) -> _CommonVoiceFactory:
        return _CommonVoiceFactory(
            root=self.root,
            language=self.language,
            split=self.split,
            sample_rate=self.sample_rate if sample_rate is None else sample_rate,
        )


@dataclass(frozen=True)
class _CommonVoiceFactory:
    root: str | PathLike[str] | None
    language: str
    split: str
    sample_rate: int | None = None

    def resolve(self) -> tuple[_CommonVoiceFactory, str]:
        """Freeze one corpus snapshot and return its path-independent identity."""

        spec = self._spec()
        return replace(self, root=Path(spec.path)), _input_id_from_spec(spec)

    def decision_source(self) -> DecisionSource:
        """Describe the physical decision catalog without loading source rows."""

        from anydataset.presets.common_voice import CommonVoice as AnyCommonVoice

        spec = self._spec()
        return DecisionSource.dataset(
            AnyCommonVoice,
            catalog_id=spec.id,
            spec=spec,
        )

    def _spec(self) -> Spec:
        from anydataset import Preset

        return Preset.COMMON_VOICE.spec(
            split=self.split,
            root=dataset_root(self.root),
            languages=(self.language,),
        )

    def __call__(self) -> AnyDatasetCommonVoice:
        return _load_common_voice(
            root=self.root,
            language=self.language,
            split=self.split,
            sample_rate=self.sample_rate,
        )


@dataclass(frozen=True)
class _CommonVoiceSelectionFactory:
    source: _CommonVoiceFactory
    filters: FilterPipeline

    def __call__(self) -> MapStyleABC:
        dataset: MapStyleABC | None = self.source()
        try:
            input_id = _input_id(dataset)
            selected = self.filters.bind(
                _OpenedCommonVoiceFactory(dataset),
                input_id=input_id,
                max_new_samples=_DECISION_SAMPLES,
                source=self.source.decision_source(),
            ).open()
            dataset = None
            return selected
        finally:
            _close(dataset)


@dataclass(frozen=True)
class _OpenedCommonVoiceFactory:
    dataset: MapStyleABC

    def __call__(self) -> MapStyleABC:
        return self.dataset


def _load_common_voice(
    *,
    root: str | PathLike[str] | None = None,
    language: str = DEFAULT_LANGUAGE,
    split: str = DEFAULT_SPLIT,
    sample_rate: int | None = None,
) -> AnyDatasetCommonVoice:
    """Construct the physical AnyDataset Common Voice preset."""

    from anydataset import AnyDataset, Preset

    audio_options: dict[str, Any] = {}
    if sample_rate is not None:
        audio_options["sample_rate"] = sample_rate
    return cast(
        "AnyDatasetCommonVoice",
        AnyDataset.preset(
            Preset.COMMON_VOICE,
            root=dataset_root(root),
            languages=(language,),
            split=split,
            **audio_options,
        ),
    )


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the Common Voice root."""

    return asset_root("common_voice/source", root=root)


def _expand(value: str | PathLike[str]) -> Path:
    return Path(value).expanduser()


def _validate_split(split: str, *, context: str) -> None:
    if not isinstance(split, str):
        raise TypeError(f"{context} split must be a string.")
    if split not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"{context} split must be one of: {valid}.")


def _validate_language(language: str) -> None:
    if not isinstance(language, str):
        raise TypeError("Common Voice language must be a string.")
    if not language or language.strip() != language:
        raise ValueError("Common Voice language must be a non-empty trimmed string.")
    if language in {".", ".."} or "/" in language or "\\" in language:
        raise ValueError("Common Voice language must be one directory name.")


def _validate_sample_rate(sample_rate: int | None) -> None:
    if sample_rate is None:
        return
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("Common Voice sample_rate must be an integer or None.")
    if sample_rate <= 0:
        raise ValueError("Common Voice sample_rate must be positive.")


def _keep_schema() -> Schema:
    from anydataset.types import Modality, Role, TextMeta, TextReq, TextView

    return {
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


def _schema(output: AudioView) -> Schema:
    from anydataset.types import (
        AudioMeta,
        AudioReq,
        AudioView,
        Modality,
        Role,
        TextMeta,
        TextReq,
        TextView,
    )

    if not isinstance(output, AudioView):
        raise TypeError("Common Voice tokenizer output must be an AudioView.")
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioReq(
            views=frozenset({output}),
            meta=frozenset(
                {
                    AudioMeta.DURATION,
                    AudioMeta.SPEAKER_ID,
                    AudioMeta.LABELS,
                }
            ),
        ),
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


def _validate_stable_filters(filters: FilterPipeline) -> None:
    for stage in filters.stages:
        if stage.rule.version is None or stage.rule.content_id is None:
            raise ValueError(
                "Common Voice tokenization requires every filter rule to have "
                "explicit version and content_id."
            )


def _input_id(dataset: object) -> str:
    spec = getattr(dataset, "spec", None)
    if spec is None:
        raise TypeError("Common Voice input identity requires a dataset with spec.")
    return _input_id_from_spec(spec)


def _input_id_from_spec(spec: Spec) -> str:
    version = spec.version
    split = spec.split
    if not isinstance(version, str) or not version:
        raise ValueError("Common Voice input identity requires a concrete corpus version.")
    if not isinstance(split, str) or not split:
        raise ValueError("Common Voice input identity requires a concrete split.")

    languages = spec.load_options.get("subdirs")
    if not isinstance(languages, tuple) or len(languages) != 1:
        raise ValueError("Common Voice input identity requires exactly one language.")
    if any(not isinstance(language, str) or not language for language in languages):
        raise TypeError("Common Voice input identity languages must be non-empty strings.")

    payload = {
        "dataset": DATASET_NAME,
        "languages": list(languages),
        "source_schema_revision": _SOURCE_ID_REVISION,
        "split": split,
        "version": version,
    }
    return _semantic_id(f"common-voice-v{_SOURCE_ID_REVISION}", payload)


def _semantic_id(prefix: str, payload: object) -> str:
    return f"{prefix}:{_json_digest(payload)}"


def _json_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _close(value: object | None) -> None:
    if value is None:
        return
    close = getattr(value, "close", None)
    if callable(close):
        close()


__all__ = [
    "CommonVoice",
    "DEFAULT_LANGUAGE",
    "dataset_root",
    "longcat_duration_rule",
]
