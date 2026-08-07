"""Build one extensible synthetic speech-to-speech dataset resource.

The public :func:`source` entrance unifies three capabilities:

* :meth:`Source.access` opens the current append-only final catalog, including
  an empty live facade while the first snapshot is still being generated.
* :meth:`Source.generate` describes the workspace-owned translation and TTS
  factories without choosing devices or exposing their dependency graph.
* :meth:`Source.toy` returns deterministic waveform samples with the same
  logical pair view for real-model performance probes.

This module binds concrete workspace datasets and pinned model identities to
``anydataset.synthesis.s2st``.  It does not load anytrain models, launch
producers, plan training devices, or encode codec views.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from enum import auto
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.synthesis.s2st import (
    Growth,
    LanguageSources,
    LiveS2STDataset,
    ReferenceAudio,
    S2STConfig,
    S2STLayout,
    S2STView,
    SourceSlot,
    SpeakerList,
    ToyS2STDataset,
)
from anydataset.types import Modality, Reference, Role, Schema

from zhuyin._compat import StrEnum
from zhuyin.env import datasets_home

from . import covost2
from .wmt19 import wmt19

DATASET_NAME = "s2st"
GENERATION_SCHEMA = "workspace-s2st-generation-v1"
DEFAULT_TRANSLATOR = "qwen3-0.6b"
DEFAULT_TTS = "qwen3-customvoice"
DEFAULT_SPEAKERS = ("Vivian", "Ryan")
_SOURCE_BINDING_SCHEMA = "workspace-s2st-source-binding-v1"

_TRANSLATOR_LANGUAGE_NAMES = {
    "af": "Afrikaans",
    "ar": "Arabic",
    "be": "Belarusian",
    "bg": "Bulgarian",
    "ca": "Catalan",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "kk": "Kazakh",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "ps": "Pashto",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sr": "Serbian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "ur": "Urdu",
    "vi": "Vietnamese",
    "zh": "Chinese",
}
_QWEN_TTS_LANGUAGE_NAMES = {
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}
_TRANSLATORS = {
    DEFAULT_TRANSLATOR: {
        "model": "Qwen/Qwen3-0.6B",
        "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "runtime": "qwen3-transformers",
        "dtype": "bfloat16",
        "max_new_tokens": 256,
        "attn_implementation": None,
        "load_kwargs": {},
        "generate_kwargs": {},
        "language_names": _TRANSLATOR_LANGUAGE_NAMES,
    }
}
_TTS_MODE_SPEAKER = "speaker"
_TTS_MODE_REFERENCE = "reference"
_TTS = {
    DEFAULT_TTS: {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "revision": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
        "runtime": "qwen3-tts",
        "voice_mode": _TTS_MODE_SPEAKER,
        "dtype": "bfloat16",
        "sample_rate": 24000,
        "language": "Auto",
        "instruct": None,
        "attn_implementation": None,
        "load_kwargs": {},
        "runtime_kwargs": {},
        "language_names": _QWEN_TTS_LANGUAGE_NAMES,
    },
    "moss-tts-v1.5": {
        "model": "OpenMOSS-Team/MOSS-TTS-v1.5",
        "revision": "cdd3b911b1585e3f2dbc7775ef10f9926f58850a",
        "codec_model": "OpenMOSS-Team/MOSS-Audio-Tokenizer",
        "codec_revision": "3cd226ba2947efa357ef453bcad111b6eafba782",
        "runtime": "moss-tts-transformers5",
        "voice_mode": _TTS_MODE_REFERENCE,
        "dtype": "bfloat16",
        "sample_rate": 24000,
        "language": None,
        "max_new_tokens": 128,
        "attn_implementation": None,
        "load_kwargs": {},
        "runtime_kwargs": {},
        "local_files_only": True,
        "trust_remote_code": True,
        "language_names": None,
    },
}


class AccessState(StrEnum):
    """Availability of the final catalog for route planning."""

    READY = auto()
    MISSING = auto()
    INVALID = auto()


class AccessError(RuntimeError):
    """Base error for an unavailable S2ST access route."""


class MissingAccessError(AccessError):
    """The first final snapshot has not been published yet."""


class InvalidAccessError(AccessError):
    """The published catalog or one of its immutable stores is invalid."""


@dataclass(frozen=True)
class DatasetSource:
    """One stable source slot backed by a workspace dataset binding.

    ``dataset`` is a workspace-owned logical key.  Repeating the same key is
    allowed as long as every slot has a different ``name``.
    """

    name: str
    dataset: str
    options: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        _name("source name", self.name)
        _name("source dataset", self.dataset)
        names: set[str] = set()
        for key, value in self.options:
            _name("source option", key)
            if key in names:
                raise ValueError(f"duplicate source option: {key!r}.")
            names.add(key)
            _json_value(value, f"source option {key!r}")
        if tuple(sorted(self.options)) != self.options:
            raise ValueError("source options must be sorted by name.")

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dataset": self.dataset,
            "options": dict(self.options),
        }


@dataclass(frozen=True)
class Factory:
    """One independently placeable generation factory."""

    command: tuple[str, ...]
    environment: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.command or any(not isinstance(value, str) or not value for value in self.command):
            raise ValueError("factory command must contain non-empty strings.")
        if not isinstance(self.environment, Mapping):
            raise TypeError("factory environment must be a mapping.")
        for name, value in self.environment.items():
            _name("factory environment name", name)
            if not isinstance(value, str):
                raise TypeError("factory environment values must be strings.")


@dataclass(frozen=True)
class Generation:
    """Workspace producer descriptors; device assignment stays downstream."""

    lineage_id: str
    factories: Mapping[str, Factory]

    def __post_init__(self) -> None:
        _name("generation lineage_id", self.lineage_id)
        if set(self.factories) != {"translation", "tts"}:
            raise ValueError("S2ST generation factories must be translation and tts.")
        if any(not isinstance(value, Factory) for value in self.factories.values()):
            raise TypeError("generation factories must contain Factory values.")


@dataclass(frozen=True)
class Access:
    """A probed live final dataset and its typed availability state."""

    source: Source
    state: AccessState
    detail: str
    dataset: LiveS2STDataset | None
    sealed: bool

    def require(self) -> Access:
        if self.state is AccessState.READY:
            return self
        if self.state is AccessState.MISSING:
            raise MissingAccessError(self.detail)
        raise InvalidAccessError(self.detail)

    def load(self) -> LiveS2STDataset:
        """Return the same live facade for ready and not-yet-initialized data."""

        if self.state is AccessState.INVALID or self.dataset is None:
            raise InvalidAccessError(self.detail)
        return self.dataset


@dataclass(frozen=True)
class Toy:
    """Deterministic waveform entrance used only for bounded model perf."""

    source: Source

    def load(self) -> ToyS2STDataset:
        return ToyS2STDataset(
            self.source.config,
            sources=self.source.toy_sources,
            view=self.source.view,
            frames=self.source.toy_frames,
            sample_rate=self.source.toy_sample_rate,
        )


@dataclass(frozen=True)
class Source:
    """Unified access, generation and toy capability for one S2ST lineage."""

    root: Path
    config: S2STConfig
    view: S2STView
    declarations: tuple[tuple[Lang, tuple[DatasetSource, ...]], ...]
    translator: str
    tts: str
    toy_sources: int
    toy_frames: int
    toy_sample_rate: int
    poll_seconds: float
    status_seconds: float

    @property
    def lineage_id(self) -> str:
        return self.config.lineage_id

    def access(self) -> Access:
        dataset = LiveS2STDataset(
            self.root,
            self.lineage_id,
            view=self.view,
            poll_seconds=self.poll_seconds,
            status_seconds=self.status_seconds,
        )
        try:
            dataset.refresh()
        except Exception as error:
            with suppress(Exception):
                dataset.close()
            return Access(
                source=self,
                state=AccessState.INVALID,
                detail=(
                    f"invalid S2ST catalog at {self.root}: "
                    f"{type(error).__name__}: {error}"
                ),
                dataset=None,
                sealed=False,
            )
        if dataset.snapshot_id is None:
            return Access(
                source=self,
                state=AccessState.MISSING,
                detail=f"S2ST lineage {self.lineage_id} has no final snapshot yet.",
                dataset=dataset,
                sealed=dataset.sealed,
            )
        return Access(
            source=self,
            state=AccessState.READY,
            detail=(
                f"S2ST snapshot {dataset.snapshot_id} is available with "
                f"{dataset.sample_count} selected samples."
            ),
            dataset=dataset,
            sealed=dataset.sealed,
        )

    def toy(self) -> Toy:
        return Toy(self)

    def generate(self) -> Generation:
        payload = json.dumps(
            self._generation_payload(),
            sort_keys=True,
            separators=(",", ":"),
        )
        base = {
            "S2ST_ROOT": str(self.root),
            "S2ST_CONFIG_JSON": payload,
        }
        command = _workspace_root() / "jobs/s2st/producer.sh"
        factories = {
            name: Factory(
                command=(str(command), name),
                environment=MappingProxyType({**base, "S2ST_FACTORY": name}),
            )
            for name in ("translation", "tts")
        }
        return Generation(
            lineage_id=self.lineage_id,
            factories=MappingProxyType(factories),
        )

    def _generation_payload(self) -> dict[str, object]:
        return {
            "schema": GENERATION_SCHEMA,
            "name": self.config.name,
            "languages": [
                {
                    "language": language.value,
                    "sources": [source.to_dict() for source in sources],
                }
                for language, sources in self.declarations
            ],
            "translator": {
                "name": self.translator,
                **_TRANSLATORS[self.translator],
            },
            "tts": {"name": self.tts, **_TTS[self.tts]},
            "voice": _voice_payload(self.config),
            "growth": {
                "initial_sources": self.config.growth.initial_sources,
                "interval_sources": self.config.growth.interval_sources,
            },
            "lineage_id": self.lineage_id,
            "config_revision": self.config.declaration.revision,
        }


def source(
    *,
    languages: Mapping[Lang | str, Sequence[DatasetSource | Mapping[str, object]]] | None = None,
    translator: str = DEFAULT_TRANSLATOR,
    tts: str = DEFAULT_TTS,
    speaker_list: Sequence[str] | None = None,
    reference_audio: bool = False,
    speaker_seed: int = 0,
    initial_sources: int = 8,
    interval_sources: int = 256,
    layout: S2STLayout | str = S2STLayout.PAIRS,
    source_languages: Sequence[Lang | str] | None = None,
    target_languages: Sequence[Lang | str] | None = None,
    source_slots: Sequence[str] | None = None,
    view_speakers: Sequence[str] | None = None,
    schema: Schema | None = None,
    name: str = DATASET_NAME,
    root: str | PathLike[str] | None = None,
    toy_sources: int | None = None,
    toy_frames: int = 8,
    toy_sample_rate: int = 16000,
    poll_seconds: float = 5.0,
    status_seconds: float = 60.0,
) -> Source:
    """Build one S2ST resource from ordered language source slots.

    The default uses the same filtered WMT19 zh-en dataset twice: the Chinese
    slot reads ``Role.SOURCE`` text and the English slot reads ``Role.TARGET``
    text.  WMT19 is only a source of monolingual rows; all target text is still
    produced by the configured universal translator.
    """

    _name("S2ST name", name)
    translator_profile = _profile("translator", translator, _TRANSLATORS)
    tts_profile = _profile("TTS", tts, _TTS)
    declarations = _declarations(languages)
    declared_languages = tuple(language for language, _sources in declarations)
    _validate_model_languages(
        "translator",
        translator,
        translator_profile,
        declared_languages,
        allow_unspecified=False,
    )
    _validate_model_languages(
        "TTS",
        tts,
        tts_profile,
        declared_languages,
        allow_unspecified=True,
    )
    resolved_languages = tuple(
        LanguageSources(
            language=language,
            sources=tuple(_slot(language, declaration) for declaration in sources),
        )
        for language, sources in declarations
    )
    voice = _voice(
        tts_profile=tts_profile,
        speaker_list=speaker_list,
        reference_audio=reference_audio,
        speaker_seed=speaker_seed,
    )
    config = S2STConfig(
        name=name,
        languages=resolved_languages,
        translator_id=_model_id(translator, translator_profile),
        tts_id=_model_id(tts, tts_profile),
        voice=voice,
        growth=Growth(initial_sources, interval_sources),
    )
    view = S2STView(
        layout=S2STLayout(layout),
        source_languages=_langs(source_languages),
        target_languages=_langs(target_languages),
        source_slots=_strings(source_slots),
        speakers=_strings(view_speakers),
        schema=schema,
    )
    resolved_toy_sources = initial_sources if toy_sources is None else toy_sources
    _positive_int("toy_sources", resolved_toy_sources)
    _positive_int("toy_frames", toy_frames)
    _positive_int("toy_sample_rate", toy_sample_rate)
    _positive_float("poll_seconds", poll_seconds)
    _positive_float("status_seconds", status_seconds)
    resolved_root = (
        Path(root).expanduser().resolve()
        if root is not None
        else (datasets_home() / DATASET_NAME / config.lineage_id)
    )
    return Source(
        root=resolved_root,
        config=config,
        view=view,
        declarations=declarations,
        translator=translator,
        tts=tts,
        toy_sources=resolved_toy_sources,
        toy_frames=toy_frames,
        toy_sample_rate=toy_sample_rate,
        poll_seconds=float(poll_seconds),
        status_seconds=float(status_seconds),
    )


def dataset_root(
    root: str | PathLike[str] | None = None,
    *,
    lineage_id: str | None = None,
) -> Path:
    """Resolve the S2ST collection root or one default lineage root."""

    if root is not None:
        return Path(root).expanduser()
    base = datasets_home() / DATASET_NAME
    return base if lineage_id is None else base / _name("lineage_id", lineage_id)


@dataclass(frozen=True)
class _WMT19Factory:
    split: str
    filter: str
    load_options: tuple[tuple[str, Any], ...]

    def __call__(self) -> MapStyleABC:
        return cast(
            MapStyleABC,
            wmt19.load(
                split=self.split,
                filter=self.filter,
                **dict(self.load_options),
            ),
        )


@dataclass(frozen=True)
class _CoVoST2Factory:
    split: str
    source_lang: str
    target_lang: str
    revision: str
    load_options: tuple[tuple[str, Any], ...]

    def __call__(self) -> MapStyleABC:
        return cast(
            MapStyleABC,
            covost2.load(
                split=self.split,
                source_lang=self.source_lang,
                target_lang=self.target_lang,
                revision=self.revision,
                **dict(self.load_options),
            ),
        )


def _declarations(
    values: Mapping[Lang | str, Sequence[DatasetSource | Mapping[str, object]]] | None,
) -> tuple[tuple[Lang, tuple[DatasetSource, ...]], ...]:
    if values is None:
        return (
            (Lang.ZH, (DatasetSource("wmt19-zh", "wmt19.zh"),)),
            (Lang.EN, (DatasetSource("wmt19-en", "wmt19.en"),)),
        )
    if not isinstance(values, Mapping) or len(values) < 2:
        raise ValueError("languages must map at least two languages to source lists.")
    declarations: list[tuple[Lang, tuple[DatasetSource, ...]]] = []
    for language, sources in values.items():
        resolved_language = _lang(language)
        if isinstance(sources, (str, bytes)) or not isinstance(sources, Sequence):
            raise TypeError("each language must contain a sequence of sources.")
        resolved_sources = tuple(_dataset_source(value) for value in sources)
        if not resolved_sources:
            raise ValueError(f"language {resolved_language.value!r} has no sources.")
        declarations.append((resolved_language, resolved_sources))
    return tuple(declarations)


def _dataset_source(value: DatasetSource | Mapping[str, object]) -> DatasetSource:
    if isinstance(value, DatasetSource):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("language sources must be DatasetSource values or mappings.")
    name = _name("source name", value.get("name"))
    dataset = _name("source dataset", value.get("dataset"))
    raw_options = value.get("options", {})
    if not isinstance(raw_options, Mapping):
        raise TypeError("source options must be a mapping.")
    options = tuple(
        sorted(
            (
                _name("source option", key),
                _json_value(option, f"source option {key!r}"),
            )
            for key, option in raw_options.items()
        )
    )
    return DatasetSource(name=name, dataset=dataset, options=options)


def _slot(language: Lang, source: DatasetSource) -> SourceSlot:
    options = dict(source.options)
    if source.dataset in {"wmt19.zh", "wmt19.en"}:
        expected = Lang.ZH if source.dataset.endswith(".zh") else Lang.EN
        if language is not expected:
            raise ValueError(
                f"{source.dataset} must be declared under language {expected.value!r}."
            )
        split = _option_string(options, "split", wmt19.DEFAULT_SPLIT)
        filter_value = _option_string(options, "filter", wmt19.Filter.DEFAULT.value)
        load_values = dict(_option_mapping(options, "load_options"))
        load_values.setdefault("revision", wmt19.DEFAULT_DATASET_REVISION)
        load_options = tuple(sorted(load_values.items()))
        _no_options(options, source.dataset)
        reference: Reference = (
            Role.SOURCE if expected is Lang.ZH else Role.TARGET,
            Modality.TEXT,
        )
        identity = _dataset_id(
            source.dataset,
            {
                "split": split,
                "filter": filter_value,
                "load_options": dict(load_options),
            },
        )
        return SourceSlot(
            name=source.name,
            dataset_id=identity,
            dataset=_WMT19Factory(split, filter_value, load_options),
            text=reference,
        )
    if source.dataset == "covost2":
        split = _option_string(options, "split", covost2.DEFAULT_SPLIT)
        source_lang = _option_string(options, "source_lang", language.value)
        target_lang = _option_string(options, "target_lang", Lang.EN.value)
        revision = _option_string(
            options,
            "revision",
            covost2.DEFAULT_DATASET_REVISION,
        )
        load_options = _option_mapping(options, "load_options")
        _no_options(options, source.dataset)
        if _lang(source_lang) is not language:
            raise ValueError("CoVoST2 source_lang must match its declared language.")
        identity = _dataset_id(
            source.dataset,
            {
                "split": split,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "revision": revision,
                "load_options": dict(load_options),
            },
        )
        return SourceSlot(
            name=source.name,
            dataset_id=identity,
            dataset=_CoVoST2Factory(
                split,
                source_lang,
                target_lang,
                revision,
                load_options,
            ),
            text=(Role.SOURCE, Modality.TEXT),
            audio=(Role.SOURCE, Modality.AUDIO),
        )
    raise ValueError(f"unknown workspace S2ST dataset binding: {source.dataset!r}.")


def _voice(
    *,
    tts_profile: Mapping[str, object],
    speaker_list: Sequence[str] | None,
    reference_audio: bool,
    speaker_seed: int,
) -> SpeakerList | ReferenceAudio:
    if type(reference_audio) is not bool:
        raise TypeError("reference_audio must be a boolean.")
    mode = _name("TTS voice_mode", tts_profile.get("voice_mode"))
    if speaker_list is not None and reference_audio:
        raise ValueError("choose speaker_list or reference_audio, not both.")
    if speaker_list is None and not reference_audio:
        if mode == _TTS_MODE_SPEAKER:
            speaker_list = DEFAULT_SPEAKERS
        else:
            reference_audio = True
    if speaker_list is not None:
        if mode != _TTS_MODE_SPEAKER:
            raise ValueError("the selected TTS does not support speaker_list.")
        if isinstance(speaker_list, (str, bytes)):
            raise TypeError("speaker_list must be a sequence of speaker ids.")
        return SpeakerList(tuple(speaker_list), seed=speaker_seed)
    if mode != _TTS_MODE_REFERENCE:
        raise ValueError("the selected TTS does not support reference_audio.")
    return ReferenceAudio()


def _voice_payload(config: S2STConfig) -> dict[str, object]:
    if isinstance(config.voice, SpeakerList):
        return {
            "mode": _TTS_MODE_SPEAKER,
            "speakers": list(config.voice.speakers),
            "seed": config.voice.seed,
        }
    return {"mode": _TTS_MODE_REFERENCE}


def _profile(
    name: str,
    value: str,
    profiles: Mapping[str, Mapping[str, object]],
) -> Mapping[str, object]:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    try:
        return profiles[value]
    except KeyError as error:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"unsupported {name} {value!r}; available: {available}.") from error


def _model_id(name: str, profile: Mapping[str, object]) -> str:
    payload = json.dumps(
        {"name": name, "profile": profile},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{name}-{digest}"


def _validate_model_languages(
    kind: str,
    name: str,
    profile: Mapping[str, object],
    languages: Sequence[Lang],
    *,
    allow_unspecified: bool,
) -> None:
    raw = profile.get("language_names")
    if raw is None:
        if allow_unspecified:
            return
        raise ValueError(f"{kind} {name!r} must declare language_names.")
    if not isinstance(raw, Mapping):
        raise TypeError(f"{kind} {name!r} language_names must be a mapping or None.")
    names = {
        _name(f"{kind} language code", code): _name(
            f"{kind} language name",
            language_name,
        )
        for code, language_name in raw.items()
    }
    unsupported = [language.value for language in languages if language.value not in names]
    if unsupported:
        values = ", ".join(unsupported)
        raise ValueError(
            f"{kind} {name!r} does not support declared languages: {values}."
        )


def _dataset_id(name: str, options: Mapping[str, object]) -> str:
    payload = json.dumps(
        {
            "schema": _SOURCE_BINDING_SCHEMA,
            "binding": name,
            "options": options,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{name}-{digest}"


def _option_string(options: dict[str, object], name: str, default: str) -> str:
    value = options.pop(name, default)
    return _name(f"source option {name}", value)


def _option_mapping(
    options: dict[str, object],
    name: str,
) -> tuple[tuple[str, Any], ...]:
    value = options.pop(name, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"source option {name} must be a mapping.")
    return tuple(
        sorted(
            (_name(f"source option {name} key", key), _json_value(item, name))
            for key, item in value.items()
        )
    )


def _no_options(options: Mapping[str, object], dataset: str) -> None:
    if options:
        names = ", ".join(sorted(options))
        raise ValueError(f"unsupported {dataset} source options: {names}.")


def _langs(values: Sequence[Lang | str] | None) -> frozenset[Lang] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError("language filters must be sequences.")
    return frozenset(_lang(value) for value in values)


def _lang(value: Lang | str) -> Lang:
    if isinstance(value, Lang):
        return value
    if not isinstance(value, str):
        raise TypeError("language must be a Lang or string.")
    try:
        return Lang(value.strip().lower())
    except ValueError as error:
        raise ValueError(f"unsupported language: {value!r}.") from error


def _strings(values: Sequence[str] | None) -> frozenset[str] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError("view filters must be sequences of strings.")
    return frozenset(_name("view filter", value) for value in values)


def _json_value(value: object, name: str) -> object:
    try:
        json.dumps(value, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be JSON serializable.") from error
    return value


def _name(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")
    return value


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric.")
    resolved = float(value)
    if resolved <= 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


__all__ = [
    "Access",
    "AccessError",
    "AccessState",
    "DATASET_NAME",
    "DEFAULT_SPEAKERS",
    "DEFAULT_TRANSLATOR",
    "DEFAULT_TTS",
    "DatasetSource",
    "Factory",
    "Generation",
    "InvalidAccessError",
    "MissingAccessError",
    "Source",
    "Toy",
    "dataset_root",
    "source",
]
