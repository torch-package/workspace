"""Derive independently growing Qwen speech branches from WMT19 translations."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from io import BytesIO
from os import PathLike
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar, Protocol, cast

from anydataset import Lang
from anydataset.dataset import (
    DatasetUniverse,
    IndexIdentity,
    MapStyleABC,
    SampleIdentity,
)
from anydataset.dataset.speaker import SpeakerAssignment, SpeakerIdDataset
from anydataset.store import MaterializationStatus, ModalityMaterializer
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin.assets import asset
from zhuyin.env import dynamic_home

from ._qwen_translation_speech import DEFAULT_SAMPLE_RATE, QwenSpeechProviderFactory
from ._qwen_tts_resource import qwen_tts_datasets_home
from .translation import (
    DEFAULT_DATASET_ID as TRANSLATION_DATASET_ID,
)
from .translation import (
    DEFAULT_PROVIDER_ID as TRANSLATION_PROVIDER_ID,
)
from .translation import (
    WMT19TranslationLanguage,
    WMT19Translations,
    translation,
    translations,
)

DEFAULT_SPEAKERS = ("vivian", "ryan")
DEFAULT_SPEAKER_SEED = 0
DEFAULT_BATCH_SIZE = 32
DEFAULT_FRAGMENT_SAMPLES = 64
DEFAULT_WRITE_WORKERS = 1
_RESOURCE_DIR = Path("wmt19") / "qwen_tts" / "machine_translation" / "qwen3-0.6b-random-speaker-v1"
_INPUT_SCHEMA = "workspace-wmt19-translation-speech-input-v2"
_DATASET_ID = "wmt19-qwen-translation-speech-v2"


class SpeechProviderFactory(Protocol):
    output: ClassVar[AudioView]
    provider_id: ClassVar[str]

    def __call__(self, device: str) -> Any: ...


@dataclass(frozen=True)
class WMT19TranslationSpeech:
    """One Qwen speech store aligned with one generated translation branch."""

    source: WMT19TranslationLanguage
    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    speaker_ids: tuple[str, ...] = DEFAULT_SPEAKERS
    speaker_seed: int = DEFAULT_SPEAKER_SEED
    _bound_provider: SpeechProviderFactory | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.source, WMT19TranslationLanguage):
            raise TypeError("translation speech source must be a language branch.")
        if not isinstance(self.speaker_ids, tuple) or not self.speaker_ids:
            raise ValueError("translation speech speaker_ids must be a non-empty tuple.")
        if any(not isinstance(speaker, str) or not speaker for speaker in self.speaker_ids):
            raise ValueError("translation speech speaker ids must be non-empty strings.")
        if len(set(self.speaker_ids)) != len(self.speaker_ids):
            raise ValueError("translation speech speaker ids must be unique.")
        if isinstance(self.speaker_seed, bool) or not isinstance(self.speaker_seed, int):
            raise TypeError("translation speech speaker_seed must be an integer.")
        if self.speaker_seed < 0:
            raise ValueError("translation speech speaker_seed must be non-negative.")
        if self._bound_provider is not None:
            _provider_contract(self._bound_provider)

    @property
    def output_dir(self) -> Path:
        """Return this branch's independent canonical speech root."""

        base = (
            Path(self.root).expanduser()
            if self.root is not None
            else qwen_tts_datasets_home()
            / _RESOURCE_DIR
            / _path_component(self.source.resource.split)
        )
        return base / "branches" / self.source.branch_id

    def bind(self, provider_factory: SpeechProviderFactory) -> WMT19TranslationSpeech:
        """Return the same logical branch with an explicit provider factory."""

        _provider_contract(provider_factory)
        return replace(self, _bound_provider=provider_factory)

    def load(self) -> MapStyleABC:
        """Open the fixed, read-filtered waveform prefix visible now."""

        materializer = self._materializer(self._provider())
        dataset = materializer.open(
            dataset_factory=self._input_factory(),
            selection_factory=self._selection_factory(),
        )
        return _WaveformDataset(dataset, self._roles())

    def open_live(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> MapStyleABC:
        """Open the unfiltered growing waveform prefix for this branch."""

        dataset = self._materializer(self._provider()).open_live(
            timeout=timeout,
            poll_interval=poll_interval,
        )
        return _WaveformDataset(dataset, self._roles())

    def status(self) -> MaterializationStatus:
        """Inspect committed speech coverage without loading Qwen."""

        return self._materializer(self._provider()).status(
            dataset_factory=self._input_factory(),
        )

    def produce(
        self,
        *,
        device: str | Sequence[str] = "cpu",
        max_new_samples: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        fragment_samples: int = DEFAULT_FRAGMENT_SAMPLES,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = DEFAULT_WRITE_WORKERS,
        write_prefetch: int | None = None,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> MaterializationStatus:
        """Run one bounded Qwen speech producer step for this branch."""

        provider = self._provider(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return self._materializer(
            provider,
            batch_size=batch_size,
            fragment_samples=fragment_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
        ).produce(
            dataset_factory=self._input_factory(),
            provider_factory=provider,
            device=device,
            max_new_samples=max_new_samples,
        )

    def _provider(
        self,
        *,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = True,
    ) -> SpeechProviderFactory:
        if self._bound_provider is not None:
            if cache_dir is not None or local_files_only is not True:
                raise ValueError(
                    "cache options cannot override an explicitly bound speech provider."
                )
            return self._bound_provider
        return QwenSpeechProviderFactory(
            self.speaker_ids,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    def _materializer(
        self,
        provider: SpeechProviderFactory,
        **options: Any,
    ) -> ModalityMaterializer:
        output, provider_id = _provider_contract(provider)
        roles = frozenset(self._roles())
        return ModalityMaterializer(
            self.output_dir,
            staging_dir=self._staging_dir(),
            split=self.source.resource.split,
            dataset_id=f"{_DATASET_ID}:{self.source.branch_id}",
            keep_schema=_text_schema(roles),
            input_id=self._input_id(),
            provider_id=provider_id,
            output=output,
            schema=_speech_schema(roles, output),
            roles=roles,
            **options,
        )

    def _input_factory(self) -> _SpeechInputFactory:
        return _SpeechInputFactory(
            source=self.source,
            roles=self._roles(),
            speaker_ids=self.speaker_ids,
            speaker_seed=self.speaker_seed,
        )

    def _selection_factory(self) -> Callable[[], Any] | None:
        if self.source.resource.filter_revision is None:
            return None
        return _TranslationSelectionFactory(self.source)

    def _roles(self) -> tuple[Role, Role]:
        branch = self.source._branch()
        return branch.source_role, branch.target_role

    def _input_id(self) -> str:
        branch = self.source._branch()
        payload = {
            "schema": _INPUT_SCHEMA,
            "translation": {
                "dataset_id": TRANSLATION_DATASET_ID,
                "provider_id": TRANSLATION_PROVIDER_ID,
                "qualified_branch": branch.qualified_id,
                "request_id": branch.request_factory.input_id,
            },
            "speaker_assignment": {
                "mode": "pair-random-v1",
                "seed": self.speaker_seed,
                "speaker_ids": self.speaker_ids,
            },
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"wmt19-translation-speech-v2:{hashlib.sha256(encoded).hexdigest()}"

    def _staging_dir(self) -> Path:
        base = (
            Path(self.staging_dir).expanduser()
            if self.staging_dir is not None
            else dynamic_home()
            / "anydataset"
            / "materialize"
            / _RESOURCE_DIR
            / _path_component(self.source.resource.split)
        )
        return base / "branches" / self.source.branch_id


@dataclass(frozen=True)
class WMT19TranslationSpeechCollection:
    """Fixed waveform view over selected generated-translation directions."""

    source: WMT19Translations
    target_languages: tuple[Lang, ...] = (Lang.EN, Lang.ZH)
    root: str | PathLike[str] | None = None
    staging_dir: str | PathLike[str] | None = None
    speaker_ids: tuple[str, ...] = DEFAULT_SPEAKERS
    speaker_seed: int = DEFAULT_SPEAKER_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.source, WMT19Translations):
            raise TypeError("translation speech collection source must be WMT19Translations.")
        if not isinstance(self.target_languages, tuple) or not self.target_languages:
            raise ValueError("translation speech target_languages must be a non-empty tuple.")
        if any(not isinstance(language, Lang) for language in self.target_languages):
            raise TypeError("translation speech target_languages must contain Lang values.")
        if len(set(self.target_languages)) != len(self.target_languages):
            raise ValueError("translation speech target_languages must be unique.")

    def load(self) -> MapStyleABC:
        """Open one fixed committed prefix across the requested directions."""

        datasets: list[tuple[str, MapStyleABC]] = []
        try:
            for language in self.target_languages:
                speech = self.source.language(language).synthesize(
                    root=self.root,
                    staging_dir=self.staging_dir,
                    speaker_ids=self.speaker_ids,
                    speaker_seed=self.speaker_seed,
                )
                datasets.append((speech.source.branch_id, speech.load()))
            return _DirectionalDataset(tuple(datasets))
        except BaseException:
            for _branch_id, dataset in datasets:
                _close(dataset)
            raise


def translation_speech_dataset(
    *,
    root: str | PathLike[str] | None = None,
    translation_root: str | PathLike[str] | None = None,
    staging_dir: str | PathLike[str] | None = None,
    translation_staging_dir: str | PathLike[str] | None = None,
    split: str = "train",
    filter: str | None = "default",
    target_languages: Sequence[Lang | str] = (Lang.EN, Lang.ZH),
    speaker_ids: Sequence[str] = DEFAULT_SPEAKERS,
    speaker_seed: int = DEFAULT_SPEAKER_SEED,
) -> WMT19TranslationSpeechCollection:
    """Build the training-facing bidirectional Qwen translation speech resource."""

    return WMT19TranslationSpeechCollection(
        source=translations(
            root=translation_root,
            staging_dir=translation_staging_dir,
            split=split,
            filter=filter,
        ),
        target_languages=tuple(Lang(language) for language in target_languages),
        root=root,
        staging_dir=staging_dir,
        speaker_ids=tuple(speaker_ids),
        speaker_seed=speaker_seed,
    )


@asset(
    "datasets/wmt19/translation_speech",
    variants=(
        {"split": "train", "source": "zh", "target": "en"},
        {"split": "train", "source": "en", "target": "zh"},
    ),
)
def translation_speech(
    *,
    split: str,
    source: Lang | str,
    target: Lang | str,
) -> WMT19TranslationSpeech:
    """Select one independently materialized WMT19 translation-speech branch."""

    return translation(split=split, source=source, target=target).synthesize()


class _DirectionalDataset(MapStyleABC):
    """Concatenate fixed direction prefixes without hiding their identities."""

    def __init__(self, datasets: tuple[tuple[str, MapStyleABC], ...]) -> None:
        if not datasets:
            raise ValueError("directional speech dataset requires at least one branch.")
        self._datasets = datasets
        self._lengths = tuple(len(dataset) for _branch_id, dataset in datasets)
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return sum(self._lengths)

    def __getitem__(self, index: int) -> Sample:
        _branch_id, dataset, local_index = self._locate(index)
        return dataset[local_index]

    def cost_row(self, index: int) -> Any:
        _branch_id, dataset, local_index = self._locate(index)
        method = getattr(dataset, "cost_row", None)
        return method(local_index) if callable(method) else dataset[local_index]

    def sample_id(self, index: int) -> str:
        branch_id, dataset, local_index = self._locate(index)
        identity = cast(SampleIdentity, dataset)
        value = identity.sample_id(local_index)
        if not isinstance(value, str) or not value:
            raise ValueError("translation speech sample_id() must be a non-empty string.")
        return f"{branch_id}:{value}"

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        return all(bool(getattr(dataset, "sealed", True)) for _, dataset in self._datasets)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _branch_id, dataset in self._datasets:
            _close(dataset)

    def _locate(self, index: int) -> tuple[str, MapStyleABC, int]:
        self._ensure_open()
        count = sum(self._lengths)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError(index)
        for (branch_id, dataset), length in zip(
            self._datasets,
            self._lengths,
            strict=True,
        ):
            if index < length:
                return branch_id, dataset, index
            index -= length
        raise AssertionError("directional speech index resolution failed.")

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("translation speech dataset is closed.")


@dataclass(frozen=True)
class _SpeechInputFactory:
    source: WMT19TranslationLanguage
    roles: tuple[Role, Role]
    speaker_ids: tuple[str, ...]
    speaker_seed: int

    def __call__(self) -> DatasetUniverse:
        dataset = self.source.open_live()
        try:
            if not isinstance(dataset, SampleIdentity):
                raise TypeError("translation speech input must provide stable sample_id().")
            assignment = SpeakerAssignment(
                self.speaker_ids,
                mode="random",
                seed=self.speaker_seed,
            )
            wrapped = SpeakerIdDataset(
                dataset,
                {
                    (self.roles[0], Modality.TEXT): assignment,
                    (self.roles[1], Modality.TEXT): assignment,
                },
            )
            index_identity = (
                cast(IndexIdentity, dataset) if isinstance(dataset, IndexIdentity) else None
            )
            result = DatasetUniverse(
                wrapped,
                sample_identity=dataset,
                index_identity=index_identity,
            )
            dataset = None
            return result
        finally:
            _close(dataset)


@dataclass(frozen=True)
class _TranslationSelectionFactory:
    source: WMT19TranslationLanguage

    def __call__(self) -> Any:
        return self.source._branch().selection_factory()


class _WaveformDataset(MapStyleABC):
    """Decode physical audio files while preserving store lineage and growth."""

    def __init__(self, dataset: MapStyleABC, roles: Sequence[Role]) -> None:
        self._dataset = dataset
        self._roles = tuple(roles)
        self._closed = False

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._dataset)

    def __getitem__(self, index: int) -> Sample:
        self._ensure_open()
        return _decode_sample(self._dataset[index], self._roles)

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._ensure_open()
        getitems = getattr(self._dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(indexes)
            if not isinstance(values, Sequence):
                raise TypeError("speech input batch must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
        else:
            samples = [self._dataset[index] for index in indexes]
        if len(samples) != len(indexes):
            raise ValueError("speech input batch returned the wrong sample count.")
        return [_decode_sample(sample, self._roles) for sample in samples]

    def sample_id(self, index: int) -> str:
        self._ensure_open()
        identity = cast(SampleIdentity, self._dataset)
        value = identity.sample_id(index)
        if not isinstance(value, str) or not value:
            raise ValueError("speech sample_id() must return a non-empty string.")
        return value

    def global_index(self, index: int) -> int:
        self._ensure_open()
        method = getattr(self._dataset, "global_index", None)
        if not callable(method):
            return index
        value = method(index)
        if type(value) is not int:
            raise TypeError("speech global_index() must return an integer.")
        return value

    def cost_row(self, index: int) -> Any:
        self._ensure_open()
        method = getattr(self._dataset, "cost_row", None)
        return method(index) if callable(method) else self._dataset[index]

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        value = getattr(self._dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("speech dataset sealed must be a boolean.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _close(self._dataset)

    def __enter__(self) -> _WaveformDataset:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("translation speech dataset is closed.")


def _provider_contract(
    provider: SpeechProviderFactory,
) -> tuple[AudioView, str]:
    output = getattr(provider, "output", None)
    if not isinstance(output, AudioView):
        raise TypeError("speech provider output must be an AudioView.")
    provider_id = getattr(provider, "provider_id", None)
    if not isinstance(provider_id, str) or not provider_id:
        raise ValueError("speech provider_id must be a non-empty string.")
    if not callable(provider):
        raise TypeError("speech provider factory must be callable.")
    return output, provider_id


def _text_schema(roles: Iterable[Role]) -> Schema:
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {(role, Modality.TEXT): requirement for role in roles}


def _speech_schema(roles: Iterable[Role], output: AudioView) -> Schema:
    values = tuple(roles)
    requirement = AudioReq(
        views=frozenset({output}),
        meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
    )
    return {
        **_text_schema(values),
        **{(role, Modality.AUDIO): requirement for role in values},
    }


def _decode_sample(sample: Sample, roles: Sequence[Role]) -> Sample:
    result = dict(sample)
    for role in roles:
        ref = (role, Modality.AUDIO)
        item = result.get(ref)
        if not isinstance(item, AudioItem):
            raise TypeError(f"translation speech sample is missing audio at {ref!r}.")
        if AudioView.WAVEFORM in item.views:
            continue
        payload = item.views.get(AudioView.FILE)
        if payload is None:
            raise ValueError(f"translation speech audio at {ref!r} has no file view.")
        torchaudio = _torchaudio()
        waveform, sample_rate = torchaudio.load(
            _audio_source(payload),
            channels_first=True,
        )
        sample_rate = int(sample_rate)
        if sample_rate != DEFAULT_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                DEFAULT_SAMPLE_RATE,
            )
            sample_rate = DEFAULT_SAMPLE_RATE
        duration = item.meta.get(AudioMeta.DURATION)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration < 0:
            raise ValueError(f"translation speech audio at {ref!r} has invalid duration metadata.")
        expected_samples = round(float(duration) * sample_rate)
        if waveform.shape[-1] < expected_samples:
            raise ValueError(
                f"translation speech audio at {ref!r} is shorter than its duration metadata."
            )
        waveform = waveform[..., :expected_samples]
        result[ref] = AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta=item.meta,
        )
    return result


def _audio_source(value: object) -> BytesIO | str:
    if isinstance(value, FileBytes):
        return BytesIO(value.data)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return BytesIO(bytes(value))
    if isinstance(value, (str, PathLike)):
        return str(Path(value).expanduser())
    raise TypeError("translation speech file view must be bytes or a path.")


def _torchaudio() -> Any:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "Reading Qwen translation speech requires torchaudio with Opus support."
        ) from exc
    return torchaudio


def _path_component(value: str) -> str:
    component = "".join(character if character.isalnum() else "-" for character in value)
    result = component.strip("-")
    if not result:
        raise ValueError("translation speech split must contain a path-safe character.")
    return result


def _close(value: object | None) -> None:
    if value is None:
        return
    close = getattr(value, "close", None)
    if callable(close):
        close()


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_FRAGMENT_SAMPLES",
    "DEFAULT_SPEAKERS",
    "DEFAULT_SPEAKER_SEED",
    "WMT19TranslationSpeechCollection",
    "WMT19TranslationSpeech",
    "translation_speech_dataset",
    "translation_speech",
]
