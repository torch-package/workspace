"""Build one extensible synthetic speech-to-speech dataset resource.

The public :func:`source` entrance unifies three capabilities:

* :attr:`Source.source`, :attr:`Source.translation`, and :attr:`Source.speech`
  are independently consumable views with ``load()``, ``status()``, ``produce()``
  and scheduler-facing ``factory()`` entrances.
* every ``load()`` opens the fixed committed prefix visible at that call; callers
  reopen it at an explicit boundary to observe later commits.
* every producer owns its device group, options and performance profile.
* :meth:`Source.toy` returns deterministic waveform samples with the same
  logical pair view for real-model performance probes.

The public resource hides physical commit partitioning and growth metadata.
This module does not plan training devices or encode codec views.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

from anydataset import Lang
from anydataset.dataset import MapStyleABC
from anydataset.filter import DecisionStatus, DecisionView
from anydataset.store import MaterializationStatus
from anydataset.types import Modality, Reference, Role, Sample, Schema

from zhuyin.env import datasets_home

from . import covost2
from ._s2st import (
    Growth,
    LanguageSources,
    ReferenceAudio,
    S2STConfig,
    S2STDataset,
    S2STLayout,
    S2STStage,
    S2STView,
    SourceSlot,
    SpeakerList,
    ToyS2STDataset,
)
from ._s2st import (
    status as s2st_status,
)
from ._s2st.quality import decisions as s2st_quality_decisions
from ._s2st.quality import load_selected as load_quality_selected
from .wmt19 import wmt19

DATASET_NAME = "s2st"
GENERATION_SCHEMA = "workspace-s2st-generation-v1"
DEFAULT_TRANSLATOR = "qwen3-0.6b"
DEFAULT_TTS = "qwen3-customvoice"
DEFAULT_SPEAKERS = ("vivian", "ryan")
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
class FactorySpec:
    """Independent placement and execution options for one factory."""

    devices: tuple[str, ...] = ()
    options: Mapping[str, object] = field(default_factory=dict)
    num_workers: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.devices, tuple):
            raise TypeError("factory devices must be a tuple of strings.")
        names: set[str] = set()
        for device in self.devices:
            _name("factory device", device)
            if device in names:
                raise ValueError(f"factory devices must be unique: {device!r}.")
            names.add(device)
        if not isinstance(self.options, Mapping):
            raise TypeError("factory options must be a mapping.")
        for name, value in self.options.items():
            _name("factory option", name)
            _json_value(value, f"factory option {name!r}")
        if (
            isinstance(self.num_workers, bool)
            or not isinstance(self.num_workers, int)
            or self.num_workers < 0
        ):
            raise ValueError("factory num_workers must be a non-negative integer.")


@dataclass(frozen=True)
class Factory:
    """One independently placeable generation factory."""

    command: tuple[str, ...]
    environment: Mapping[str, str]
    spec: FactorySpec = field(default_factory=FactorySpec)

    def __post_init__(self) -> None:
        if not self.command or any(not isinstance(value, str) or not value for value in self.command):
            raise ValueError("factory command must contain non-empty strings.")
        if not isinstance(self.environment, Mapping):
            raise TypeError("factory environment must be a mapping.")
        for name, value in self.environment.items():
            _name("factory environment name", name)
            if not isinstance(value, str):
                raise TypeError("factory environment values must be strings.")


def _factory(
    *,
    command: tuple[str, ...],
    environment: Mapping[str, str],
    spec: FactorySpec,
    profile_root: Path,
) -> Factory:
    values = dict(environment)
    if spec.devices:
        values["CUDA_VISIBLE_DEVICES"] = ",".join(spec.devices)
    if spec.options:
        values["S2ST_FACTORY_OPTIONS_JSON"] = json.dumps(
            dict(spec.options),
            sort_keys=True,
            separators=(",", ":"),
        )
    values["S2ST_NUM_WORKERS"] = str(spec.num_workers)
    values["S2ST_PROFILE_PATH"] = str(
        profile_root / f"{environment['S2ST_FACTORY']}.jsonl"
    )
    return Factory(
        command=command,
        environment=MappingProxyType(values),
        spec=spec,
    )


@dataclass(frozen=True)
class Generation:
    """Workspace producer descriptors with independently placeable factories."""

    lineage_id: str
    factories: Mapping[str, Factory]

    def __post_init__(self) -> None:
        _name("generation lineage_id", self.lineage_id)
        expected = {
            "source",
            "translation",
            "translation_filter",
            "speech",
            "speech_filter",
        }
        if set(self.factories) != expected:
            raise ValueError(
                "S2ST generation factories must be source, translation, "
                "translation_filter, speech and speech_filter."
            )
        if any(not isinstance(value, Factory) for value in self.factories.values()):
            raise TypeError("generation factories must contain Factory values.")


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
class _MaterializedView:
    """One independently advancing logical view of an S2ST lineage."""

    resource: Source
    stage: S2STStage = field(repr=False)
    factory_name: str = field(repr=False)

    def load(self) -> MapStyleABC:
        """Open the fixed committed prefix visible at this call."""

        return S2STDataset(
            self.resource.root,
            self.resource.lineage_id,
            stage=self.stage,
            view=self.resource.view,
        )

    def status(self) -> MaterializationStatus:
        """Inspect committed coverage without loading a model."""

        current = s2st_status(
            self.resource.root,
            self.resource.lineage_id,
            stage=self.stage,
        )
        return MaterializationStatus(
            output_dir=self.resource.root,
            expected_samples=current.expected_samples,
            completed_samples=current.committed_samples,
            sealed=current.sealed,
        )

    def factory(self, spec: FactorySpec | None = None) -> Factory:
        """Describe one independently placeable producer invocation."""

        return self.resource.generate(
            **{self.factory_name: self._default_spec() if spec is None else spec}
        ).factories[self.factory_name]

    def produce(self, spec: FactorySpec | None = None) -> MaterializationStatus:
        """Run one explicit bounded producer invocation for this view."""

        factory = self.factory(spec)
        subprocess.run(
            factory.command,
            check=True,
            env={**os.environ, **factory.environment},
        )
        return self.status()

    def _default_spec(self) -> FactorySpec:
        if self.factory_name == "translation":
            return FactorySpec(options={"batch_size": 8})
        return FactorySpec()


@dataclass(frozen=True)
class SourceView(_MaterializedView):
    """Frozen source-text view for one S2ST lineage."""

    def __init__(self, resource: Source) -> None:
        super().__init__(resource, S2STStage.SOURCE, "source")


@dataclass(frozen=True)
class QualityGate:
    """Committed decisions over one generated candidate stage."""

    resource: Source
    stage: S2STStage
    factory_name: str

    def decisions(self) -> DecisionView:
        return s2st_quality_decisions(
            self.resource.root,
            self.resource.lineage_id,
            self.stage,
        )

    def load(self) -> MapStyleABC:
        """Open accepted rows, intersected with upstream generated gates."""

        try:
            return load_quality_selected(
                self.resource.root,
                self.resource.lineage_id,
                self.stage,
                self.resource.view,
            )
        except FileNotFoundError:
            return _EmptyPrefix()

    def status(self) -> DecisionStatus:
        return self.decisions().status()

    def factory(self, spec: FactorySpec | None = None) -> Factory:
        selected = self._default_spec() if spec is None else spec
        return self.resource.generate(**{self.factory_name: selected}).factories[
            self.factory_name
        ]

    def produce(self, spec: FactorySpec | None = None) -> DecisionStatus:
        factory = self.factory(spec)
        subprocess.run(
            factory.command,
            check=True,
            env={**os.environ, **factory.environment},
        )
        return self.status()

    def _default_spec(self) -> FactorySpec:
        batch_size = 1024 if self.stage is S2STStage.TRANSLATION else 1
        return FactorySpec(options={"batch_size": batch_size})


@dataclass(frozen=True)
class TranslationView(_MaterializedView):
    """Quality-selected translations over one-to-one generated candidates."""

    def __init__(self, resource: Source) -> None:
        super().__init__(resource, S2STStage.TRANSLATION, "translation")

    @property
    def quality(self) -> QualityGate:
        return QualityGate(self.resource, self.stage, "translation_filter")

    def candidates(self) -> MapStyleABC:
        """Open every committed translation before quality selection."""

        return super().load()

    def load(self) -> MapStyleABC:
        return self.quality.load()


@dataclass(frozen=True)
class SpeechView(_MaterializedView):
    """Quality-selected waveforms over one-to-one generated candidates."""

    def __init__(self, resource: Source) -> None:
        super().__init__(resource, S2STStage.TTS, "speech")

    @property
    def quality(self) -> QualityGate:
        return QualityGate(self.resource, self.stage, "speech_filter")

    def candidates(self) -> MapStyleABC:
        """Open every committed speech pair before quality selection."""

        return super().load()

    def load(self) -> MapStyleABC:
        return self.quality.load()


@dataclass(frozen=True)
class Source:
    """Logical S2ST lineage and its independently advancing views."""

    root: Path
    config: S2STConfig
    view: S2STView
    declarations: tuple[tuple[Lang, tuple[DatasetSource, ...]], ...]
    translator: str
    tts: str
    toy_sources: int
    toy_frames: int
    toy_sample_rate: int

    @property
    def lineage_id(self) -> str:
        return self.config.lineage_id

    @property
    def source(self) -> SourceView:
        return SourceView(self)

    @property
    def translation(self) -> TranslationView:
        return TranslationView(self)

    @property
    def speech(self) -> SpeechView:
        return SpeechView(self)

    def toy(self) -> Toy:
        return Toy(self)

    def generate(
        self,
        *,
        source: FactorySpec | None = None,
        translation: FactorySpec | None = None,
        translation_filter: FactorySpec | None = None,
        speech: FactorySpec | None = None,
        speech_filter: FactorySpec | None = None,
    ) -> Generation:
        """Describe independently configured generation and quality producers.

        Device identifiers are intentionally opaque to workspace. They are
        copied into each factory's launch environment and interpreted by the
        selected runtime as ``CUDA_VISIBLE_DEVICES`` values.
        """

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
        specs = {
            "source": FactorySpec() if source is None else source,
            "translation": (
                FactorySpec(options={"batch_size": 8})
                if translation is None
                else translation
            ),
            "translation_filter": (
                FactorySpec(options={"batch_size": 1024})
                if translation_filter is None
                else translation_filter
            ),
            "speech": FactorySpec() if speech is None else speech,
            "speech_filter": (
                FactorySpec(options={"batch_size": 1})
                if speech_filter is None
                else speech_filter
            ),
        }
        factories = {
            name: _factory(
                command=(str(command), name),
                environment=MappingProxyType({**base, "S2ST_FACTORY": name}),
                spec=specs[name],
                profile_root=self.root / "profiles",
            )
            for name in (
                "source",
                "translation",
                "translation_filter",
                "speech",
                "speech_filter",
            )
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
    max_new_samples: int = wmt19.DEFAULT_DECISION_SAMPLES

    def __call__(self) -> MapStyleABC:
        try:
            return cast(MapStyleABC, self._decisions().open())
        except FileNotFoundError:
            return _EmptyPrefix()

    def decision_key(self) -> str:
        payload = json.dumps(
            {
                "schema": "workspace-s2st-wmt19-decision-key-v1",
                "split": self.split,
                "filter": self.filter,
                "load_options": dict(self.load_options),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def decision_status(self):
        return self._decisions().status()

    def produce_decisions(self, **options: object):
        return self._decisions().produce(**cast(Any, options))

    def _decisions(self):
        return wmt19.decisions(
            split=self.split,
            filter=self.filter,
            max_new_samples=self.max_new_samples,
            **dict(self.load_options),
        )


class _EmptyPrefix(MapStyleABC):
    sealed = False

    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> Sample:
        raise IndexError(index)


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
        max_new_samples = _positive_int(
            "source option max_new_samples",
            options.pop("max_new_samples", wmt19.DEFAULT_DECISION_SAMPLES),
        )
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
            dataset=_WMT19Factory(split, filter_value, load_options, max_new_samples),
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


def _workspace_root() -> Path:
    return Path(__file__).resolve().parents[3]


__all__ = [
    "DATASET_NAME",
    "DEFAULT_SPEAKERS",
    "DEFAULT_TRANSLATOR",
    "DEFAULT_TTS",
    "DatasetSource",
    "Factory",
    "FactorySpec",
    "Generation",
    "SourceView",
    "SpeechView",
    "Source",
    "Toy",
    "TranslationView",
    "dataset_root",
    "source",
]
