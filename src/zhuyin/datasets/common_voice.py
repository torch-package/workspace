"""Load Common Voice resources and derive incrementally materialized token views.

``CommonVoice`` is the primary immutable resource entrance. ``filter()`` binds
an upstream AnyDataset filter view and ``tokenize()`` derives a native AnyTrain
audio-token view from that exact source. ``load()`` opens the fixed committed
prefix read-only; only ``produce()`` loads the tokenizer and advances durable
coverage through the shared physical root.

Experiment-specific resources such as speaker vocabularies or run directories
stay outside this loader. Each resource selects one language and one corpus
split; corpus version and TSV layout are inferred from the Common Voice
directory structure.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from anydataset.filter import FilterLabel, FilterPipeline, FilterRule
from anydataset.store import MaterializedViewAccess, MaterializedViewBinding

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import (
    staging_dir as tokenization_staging_dir,
)
from zhuyin.env import datasets_home, dynamic_home

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.presets.common_voice import CommonVoice as AnyDatasetCommonVoice
    from anydataset.types import AudioView, Schema
else:
    AnyDatasetCommonVoice = Any


DEFAULT_SPLIT = "train"
DEFAULT_LANGUAGE = "en"
DATASET_NAME = "common_voice"
TOKENIZED_DATASET_NAME = "common_voice_tokenized"

_SOURCE_ID_REVISION = 1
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
class CommonVoice:
    """Immutable Common Voice source resource.

    ``filter()`` returns the same resource type with a stable upstream filter
    selection. ``tokenize()`` owns that resource rather than a detached dataset
    name, so source indexes and tokenized indexes remain naturally aligned.
    """

    root: str | PathLike[str] | None = None
    split: str = DEFAULT_SPLIT
    language: str = DEFAULT_LANGUAGE
    filters: FilterPipeline = field(default_factory=FilterPipeline, repr=False)

    def __post_init__(self) -> None:
        _validate_language(self.language)
        _validate_split(self.split, context="Common Voice")
        if not isinstance(self.filters, FilterPipeline):
            raise TypeError("Common Voice filters must be a FilterPipeline.")

    def load(self) -> MapStyleABC:
        """Load the raw or filtered Common Voice logical source."""

        factory = self._dataset_factory()
        if not self.filters:
            return factory()
        return self.filters.open(dataset_factory=factory)

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> CommonVoice:
        """Append one committed decision stage in declaration order."""

        return replace(self, filters=self.filters.append(rule, labels))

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
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else datasets_home()
            / TOKENIZED_DATASET_NAME
            / descriptor.preset
            / self.language
            / self.split
        )
        staging_base = (
            dynamic_home()
            / "anydataset"
            / "materialize"
            / TOKENIZED_DATASET_NAME
            / descriptor.preset
            / self.language
            / self.split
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
            dataset_factory=self._dataset_factory(
                sample_rate=descriptor.spec.sample_rate,
            ),
            selection_factory=self.filters.selection_factory(self._dataset_factory()),
            input_id_factory=_input_id,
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
            sample_rate=sample_rate,
        )


@dataclass(frozen=True)
class _CommonVoiceFactory:
    root: str | PathLike[str] | None
    language: str
    split: str
    sample_rate: int | None = None

    def __call__(self) -> AnyDatasetCommonVoice:
        return _load_common_voice(
            root=self.root,
            language=self.language,
            split=self.split,
            sample_rate=self.sample_rate,
        )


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

    if root is not None:
        return _expand(root)

    return datasets_home() / DATASET_NAME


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
    version = spec.version
    split = spec.split
    if not isinstance(version, str) or not version:
        raise ValueError("Common Voice input identity requires a concrete corpus version.")
    if not isinstance(split, str) or not split:
        raise ValueError("Common Voice input identity requires a concrete split.")

    languages = spec.load_options.get("subdirs")
    if not isinstance(languages, tuple) or len(languages) != 1:
        raise ValueError(
            "Common Voice input identity requires exactly one language."
        )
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


__all__ = [
    "CommonVoice",
    "DEFAULT_LANGUAGE",
    "dataset_root",
]
