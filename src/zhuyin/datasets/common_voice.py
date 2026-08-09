"""Load Common Voice resources and derive incrementally materialized token views.

``CommonVoice`` is the primary immutable resource entrance. ``filter()`` binds
an upstream AnyDataset filter view and ``tokenize()`` derives a native AnyTrain
audio-token view from that exact source. ``load()`` opens the fixed committed
prefix read-only; only ``produce()`` loads the tokenizer and advances durable
coverage through the shared physical root.

Experiment-specific resources such as speaker vocabularies or run directories
stay outside this loader. Language, corpus version and TSV layout are inferred
from the Common Voice directory structure.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from anydataset.filter import FilterLabel, FilterRule

from zhuyin.datasets._audio_tokenizers import audio_tokenizer
from zhuyin.datasets._tokenization import (
    TokenizationBinding,
    TokenizedView,
)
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
    filter_rule: FilterRule | None = field(default=None, repr=False)
    filter_labels: tuple[str, ...] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _validate_split(self.split, context="Common Voice")
        if self.filter_rule is None and self.filter_labels is not None:
            raise ValueError("Common Voice filter_labels require a filter_rule.")
        if self.filter_rule is not None and not isinstance(self.filter_rule, FilterRule):
            raise TypeError("Common Voice filter_rule must be an anydataset FilterRule.")

    def load(self) -> MapStyleABC:
        """Load the raw or filtered Common Voice logical source."""

        return _CommonVoiceResourceFactory(self)()

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> CommonVoice:
        """Bind one AnyDataset filter rule and selected output labels."""

        if not isinstance(rule, FilterRule):
            raise TypeError("Common Voice filter rule must be an anydataset FilterRule.")
        return replace(
            self,
            filter_rule=rule,
            filter_labels=_filter_labels(labels),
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
    ) -> TokenizationBinding:
        descriptor = audio_tokenizer(tokenizer)
        _validate_stable_filter(self.filter_rule)
        output_dir = (
            Path(root).expanduser()
            if root is not None
            else datasets_home() / TOKENIZED_DATASET_NAME / descriptor.preset / self.split
        )
        staging_base = (
            dynamic_home()
            / "anydataset"
            / "materialize"
            / TOKENIZED_DATASET_NAME
            / descriptor.preset
            / self.split
        )
        return TokenizationBinding(
            output_dir=output_dir,
            staging_dir=tokenization_staging_dir(
                staging_base,
                custom_root=root,
            ),
            split=self.split,
            dataset_id=self.split,
            dataset_factory=_CommonVoiceFactory(
                root=self.root,
                split=self.split,
                sample_rate=descriptor.spec.sample_rate,
            ),
            selection_factory=(
                _CommonVoiceResourceFactory(self) if self.filter_rule is not None else None
            ),
            input_id_factory=_input_id,
            provider_factory=descriptor,
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=_keep_schema(),
            schema=_schema(descriptor.output),
        )


@dataclass(frozen=True)
class _CommonVoiceFactory:
    root: str | PathLike[str] | None
    split: str
    sample_rate: int | None = None

    def __call__(self) -> AnyDatasetCommonVoice:
        return _load_common_voice(
            root=self.root,
            split=self.split,
            sample_rate=self.sample_rate,
        )


@dataclass(frozen=True)
class _CommonVoiceResourceFactory:
    source: CommonVoice

    def __call__(self) -> MapStyleABC:
        raw_factory = _CommonVoiceFactory(
            root=self.source.root,
            split=self.source.split,
        )
        rule = self.source.filter_rule
        if rule is None:
            return raw_factory()
        decisions = rule.bind(
            dataset_factory=raw_factory,
            labels=self.source.filter_labels,
        )
        return decisions.open()


class _Root(NamedTuple):
    """Resolved Common Voice root information."""

    path: Path
    language: str | None = None


def _load_common_voice(
    *,
    root: str | PathLike[str] | None = None,
    split: str = DEFAULT_SPLIT,
    sample_rate: int | None = None,
) -> AnyDatasetCommonVoice:
    """Construct the physical AnyDataset Common Voice preset."""

    from anydataset import AnyDataset, Preset

    resolved = _root(root)
    audio_options: dict[str, Any] = {}
    if sample_rate is not None:
        audio_options["sample_rate"] = sample_rate
    return cast(
        "AnyDatasetCommonVoice",
        AnyDataset.preset(
            Preset.COMMON_VOICE,
            root=resolved.path,
            split=split,
            language=resolved.language,
            **audio_options,
        ),
)


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the Common Voice root."""

    if root is not None:
        return _expand(root)

    return datasets_home() / DATASET_NAME


def _root(root: str | PathLike[str] | None = None) -> _Root:
    path = dataset_root(root)
    return _Root(path=path, language=_language_from_root(path))


def _language_from_root(root: Path) -> str | None:
    if root.parent.name.startswith("cv-corpus-"):
        return root.name
    return None


def _expand(value: str | PathLike[str]) -> Path:
    return Path(value).expanduser()


def _validate_split(split: str, *, context: str) -> None:
    if not isinstance(split, str):
        raise TypeError(f"{context} split must be a string.")
    if split not in _SPLITS:
        valid = ", ".join(sorted(_SPLITS))
        raise ValueError(f"{context} split must be one of: {valid}.")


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
            meta=frozenset({AudioMeta.SPEAKER_ID, AudioMeta.LABELS}),
        ),
        (Role.DEFAULT, Modality.TEXT): TextReq(
            views=frozenset({TextView.TEXT}),
            meta=frozenset({TextMeta.LANG}),
        ),
    }


def _filter_labels(
    labels: FilterLabel | Sequence[FilterLabel] | None,
) -> tuple[str, ...] | None:
    if labels is None:
        return None
    values: Sequence[FilterLabel] = (
        (labels,) if isinstance(labels, (bool, str, Enum)) else tuple(labels)
    )
    if not values:
        raise ValueError("Common Voice filter labels must not be empty.")

    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if isinstance(value, bool):
            label = "accept" if value else "reject"
        elif isinstance(value, Enum):
            enum_value = value.value
            label = enum_value if isinstance(enum_value, str) else value.name
        elif isinstance(value, str):
            label = value
        else:
            raise TypeError("Common Voice filter labels must be bool, str or Enum values.")
        if not label:
            raise ValueError("Common Voice filter labels must not contain empty strings.")
        if label not in seen:
            seen.add(label)
            normalized.append(label)
    return tuple(normalized)


def _validate_stable_filter(rule: FilterRule | None) -> None:
    if rule is None:
        return
    if rule.version is None or rule.content_id is None:
        raise ValueError(
            "Common Voice tokenization requires a filter rule with explicit "
            "version and content_id so the filtered source has a stable identity."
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
    if not isinstance(languages, tuple) or not languages:
        raise ValueError(
            "Common Voice input identity requires a non-empty ordered language selection."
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
    "dataset_root",
]
