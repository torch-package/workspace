"""Derive paired speech and aligned audio-token views from native WMT19.

``SpeechSynthesis`` is an immutable logical resource owned by one
:class:`WMT19` source. Source and speech filters remain decision selections;
waveform synthesis and later tokenization each materialize their complete
universe and apply selections only at the returned dataset boundary.

CosyVoice stores use provider roots below ``datasets/wmt19/speech``. Native
Qwen speech uses the versioned ``datasets/wmt19/text_to_speech/qwen/cycle-v3``
lineage. Explicit legacy ``provider="moss"`` continues to address the existing
``datasets/wmt19/moss_tts`` stores without changing their identity or layout.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from anydataset.dataset import (
    AudioWaveformView,
    DatasetUniverse,
    IndexIdentity,
    MapStyleABC,
    SampleIdentity,
)
from anydataset.dataset.speaker import SpeakerAssignment, SpeakerIdDataset
from anydataset.filter import (
    BoundFilterPipeline,
    BoundSelection,
    DecisionSource,
    FilterPipeline,
    FilterRule,
    FilterStage,
)
from anydataset.runtime import resolve_devices
from anydataset.store import (
    MaterializedModalityBinding,
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Schema,
)

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.datasets._tokenization import TokenizedView
from zhuyin.datasets._tokenization import (
    staging_dir as materialization_staging_dir,
)
from zhuyin.env import datasets_home, dynamic_home

from ._cosyvoice import (
    DEFAULT_PROMPT_ID,
    DEFAULT_PROMPT_TEXT,
    CosyVoiceProviderFactory,
    text_schema,
    token_schema,
    waveform_schema,
)
from ._moss import MossProviderFactory
from ._qwen_translation_speech import (
    DEFAULT_OMNI_GPU_MEMORY_UTILIZATION,
    QwenOmniSpeechProviderFactory,
    qwen_omni_speech_provider_id,
)
from ._qwen_translation_speech import (
    DEFAULT_SAMPLE_RATE as QWEN_SAMPLE_RATE,
)
from ._qwen_tts_resource import QWEN_NATIVE_SPEECH_RESOURCE_DIR

if TYPE_CHECKING:
    from anydataset.filter import FilterLabel
    from anydataset.store import MaterializationStatus

    from .wmt19 import WMT19, _DatasetFactory


DEFAULT_PROVIDER = "cosyvoice3"
_PROVIDERS = ("cosyvoice2", "cosyvoice3", "qwen", "moss")
_MOSS_PROVIDER = "moss"
_QWEN_PROVIDER = "qwen"
_MOSS_RESOURCE_PATH = Path("wmt19") / "moss_tts"
_SPEECH_RESOURCE_PATH = Path("wmt19") / "speech"
_WAVEFORM_VIEW = "waveform"
_QWEN_DEFAULT_SPEAKERS = ("vivian", "ryan")
_QWEN_PROVIDER_ID = qwen_omni_speech_provider_id(
    prefix="qwen-wmt19-source-speech-v1",
    adapter="workspace-wmt19-source-qwen-tts-pair-v1",
)
_MOSS_WAVEFORM_RECIPE = {
    "name": "wmt19-paired-moss-waveform",
    "revision": 1,
    "roles": ("source", "target"),
    "target_reference": "generated-source-waveform",
    "output": AudioView.WAVEFORM.value,
    "retained": "paired-text-v1",
}
_COSYVOICE_WAVEFORM_RECIPE = {
    "name": "wmt19-paired-cosyvoice-waveform",
    "revision": 1,
    "roles": ("source", "target"),
    "source_reference": "seed-prompt-audio-and-text",
    "target_reference": "generated-source-waveform-and-text",
    "output": AudioView.WAVEFORM.value,
    "retained": "paired-text-v1",
}
_QWEN_WAVEFORM_RECIPE = {
    "name": "wmt19-paired-qwen-waveform",
    "revision": 1,
    "roles": ("source", "target"),
    "speaker_assignment": "pair-cycle",
    "output": AudioView.FILE.value,
    "retained": "paired-text-v1",
}

DatasetFactory = Callable[[], Any]


class SpeechProviderFactory(Protocol):
    output: ClassVar[AudioView]

    @property
    def provider_id(self) -> str: ...

    def __call__(self, device: str) -> Any: ...


@dataclass(frozen=True)
class SpeechSynthesis:
    """Deferred provider-specific paired waveform universe."""

    source: WMT19
    provider: str = DEFAULT_PROVIDER
    root: str | PathLike[str] | None = None
    speaker_ids: tuple[str, ...] | None = None
    reference_seconds: float | None = None
    model: str | None = None
    revision: str | None = None
    model_path: str | PathLike[str] | None = None
    prompt_audio: str | PathLike[str] | None = None
    prompt_text: str = DEFAULT_PROMPT_TEXT
    prompt_id: str = DEFAULT_PROMPT_ID
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = False
    load_vllm: bool = False
    max_concurrency: int = 1
    load_trt: bool = False
    fp16: bool = False
    speed: float = 1.0
    text_frontend: bool = True
    filters: tuple[FilterStage, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.provider not in _PROVIDERS:
            available = ", ".join(_PROVIDERS)
            raise ValueError(
                f"Unsupported WMT19 synthesis provider {self.provider!r}; "
                f"available providers: {available}."
            )
        if isinstance(self.root, str) and not self.root:
            raise ValueError("WMT19 synthesis root must not be empty.")
        if self.reference_seconds is not None and (
            isinstance(self.reference_seconds, bool)
            or not isinstance(self.reference_seconds, (int, float))
            or not isfinite(self.reference_seconds)
            or self.reference_seconds <= 0
        ):
            raise ValueError(
                "WMT19 synthesis reference_seconds must be finite and positive or None."
            )
        if any(not isinstance(stage, FilterStage) for stage in self.filters):
            raise TypeError("WMT19 synthesis filters must contain FilterStage values.")
        if self.provider == _MOSS_PROVIDER:
            self._reject_speaker_ids()
            self._validate_moss_options()
        elif self.provider == _QWEN_PROVIDER:
            self._validate_qwen_options()
            self._provider_factory()
        else:
            self._reject_speaker_ids()
            CosyVoiceProviderFactory(
                provider=self.provider,
                reference_seconds=self.reference_seconds,
                model=self.model,
                revision=self.revision,
                model_path=self.model_path,
                prompt_audio_path=self.prompt_audio,
                prompt_text=self.prompt_text,
                prompt_id=self.prompt_id,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                load_vllm=self.load_vllm,
                max_concurrency=self.max_concurrency,
                load_trt=self.load_trt,
                fp16=self.fp16,
                speed=self.speed,
                text_frontend=self.text_frontend,
            )

    def load(self) -> MapStyleABC:
        """Open the fixed committed waveform prefix visible for this epoch."""

        selected = self._selection_factory()
        return self._complete_factory()() if selected is None else selected()

    def status(self) -> MaterializationStatus:
        """Inspect canonical/staging coverage without loading a TTS backend."""

        return self._binding(MaterializedViewAccess.READ).status()

    def produce(
        self,
        *,
        device: str | Sequence[str] = "auto",
        max_new_samples: int | None = None,
        max_shard_samples: int = 100_000,
        batch_size: int | None = None,
        commit_samples: int | None = None,
        num_workers: int = 0,
        prefetch_factor: int | None = None,
        write_workers: int = 1,
        write_prefetch: int | None = None,
        shuffle: bool = False,
    ) -> MaterializationStatus:
        """Run one explicit bounded provider-specific synthesis step.

        Source order is the default so a failed synthesis preserves a dense
        committed prefix for deterministic resume. Opt into the AnyDataset
        source-owned shuffle plan with ``shuffle=True`` when desired.
        """

        devices = resolve_devices(device)
        provider = self._provider_factory()
        options = ViewMaterializationOptions(
            max_shard_samples=max_shard_samples,
            batch_size=self._batch_size(batch_size),
            fragment_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
            shuffle=shuffle,
        )
        return self._binding(
            MaterializedViewAccess.WRITE,
            provider_factory=provider,
        ).produce(
            options,
            device=devices,
            max_new_samples=max_new_samples,
        )

    def _batch_size(self, batch_size: int | None) -> int:
        if batch_size is not None:
            return batch_size
        if self.provider == _MOSS_PROVIDER:
            return 1
        return self.max_concurrency

    def filter(
        self,
        rule: FilterRule,
        *,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> SpeechSynthesis:
        """Append one full-waveform decision selection."""

        stage = FilterStage.create(rule, labels)
        return replace(self, filters=self.filters + (stage,))

    def tokenize(
        self,
        tokenizer: str = "longcat",
        *,
        root: str | PathLike[str] | None = None,
    ) -> TokenizedView[SpeechSynthesis]:
        """Derive one aligned token view for both source and target waveforms."""

        canonical = None if root is None else Path(root).expanduser()
        return TokenizedView(self, tokenizer, canonical)

    def _tokenization_binding(
        self,
        tokenizer: str,
        *,
        root: str | Path | None = None,
    ) -> MaterializedViewBinding:
        descriptor = audio_tokenizer_binding(tokenizer)
        if not isinstance(descriptor.output, AudioView):
            raise TypeError("WMT19 audio tokenizer output must be an AudioView.")
        output_dir = self._token_output_dir(descriptor.preset, root=root)
        staging_base = _split_path(
            dynamic_home()
            / "anydataset"
            / "materialize"
            / self._token_resource_path(descriptor.preset),
            self.source.split,
        )
        custom_output = root is not None or self.root is not None
        return MaterializedViewBinding(
            output_dir=output_dir,
            access=MaterializedViewAccess.READ,
            staging_dir=materialization_staging_dir(
                staging_base,
                custom_root=output_dir if custom_output else None,
            ),
            split=self.source.split,
            dataset_id=self.source.split,
            dataset_factory=self._complete_factory(),
            selection_factory=self._selection_factory(),
            input_id=self._waveform_input_id(),
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            keep_schema=text_schema(),
            schema=token_schema(descriptor.output),
        )

    def _complete_factory(self) -> _SynthesisFactory:
        return self._factory()

    def _selection_factory(self) -> BoundSelection | None:
        pipelines: list[BoundFilterPipeline] = []
        source = self.source._selection_factory()
        if source is not None:
            pipelines.append(source)
        if not self.filters:
            if not pipelines:
                return None
            return BoundSelection(self._complete_factory(), tuple(pipelines))

        base = self._complete_factory()
        catalog_id = base.segment_catalog_id()
        if catalog_id is None:
            raise RuntimeError("WMT19 waveform catalog identity is incomplete.")
        speech = FilterPipeline(self.filters).selection_factory(
            base,
            source=DecisionSource.segment_catalog(catalog_id),
        )
        if speech is None:
            raise RuntimeError("WMT19 speech selection pipeline is empty.")
        pipelines.append(speech)
        return BoundSelection(base, tuple(pipelines))

    def _factory(self) -> _SynthesisFactory:
        dataset_factory = self._input_factory()
        provider = self._provider_factory()
        return _SynthesisFactory(
            dataset_factory=dataset_factory,
            output_dir=self._output_dir(),
            staging_dir=self._staging_dir(),
            split=self.source.split,
            dataset_id=self.source.split,
            input_id=self._input_id(),
            provider_factory=provider,
            keep_schema=text_schema(),
            schema=self._speech_schema(provider.output),
            waveform_sample_rate=(
                QWEN_SAMPLE_RATE if self.provider == _QWEN_PROVIDER else None
            ),
            roles=(
                frozenset({Role.SOURCE, Role.TARGET})
                if self.provider == _QWEN_PROVIDER
                else None
            ),
        )

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        provider_factory: SpeechProviderFactory | None = None,
    ) -> MaterializedModalityBinding | MaterializedSampleBinding:
        descriptor = (
            self._provider_factory()
            if provider_factory is None
            else provider_factory
        )
        selection_factory = (
            self._selection_factory()
            if access is MaterializedViewAccess.READ
            else None
        )
        dataset_factory = self._input_factory()
        common = {
            "output_dir": self._output_dir(),
            "access": access,
            "dataset_factory": dataset_factory,
            "selection_factory": selection_factory,
            "staging_dir": self._staging_dir(),
            "split": self.source.split,
            "dataset_id": self.source.split,
            "input_id": self._input_id(),
            "provider_id": descriptor.provider_id,
            "output": descriptor.output,
            "provider_factory": provider_factory,
            "keep_schema": text_schema(),
            "schema": self._speech_schema(descriptor.output),
        }
        if self.provider == _QWEN_PROVIDER:
            return MaterializedModalityBinding(
                roles=frozenset({Role.SOURCE, Role.TARGET}),
                **common,
            )
        return MaterializedSampleBinding(**common)

    def _provider_factory(self) -> SpeechProviderFactory:
        if self.provider == _MOSS_PROVIDER:
            return MossProviderFactory(reference_seconds=self.reference_seconds)
        if self.provider == _QWEN_PROVIDER:
            return QwenOmniSpeechProviderFactory(
                self._speaker_ids(),
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                provider_id=_QWEN_PROVIDER_ID,
                max_concurrency=self.max_concurrency,
                gpu_memory_utilization=DEFAULT_OMNI_GPU_MEMORY_UTILIZATION,
            )
        return CosyVoiceProviderFactory(
            provider=self.provider,
            reference_seconds=self.reference_seconds,
            model=self.model,
            revision=self.revision,
            model_path=self.model_path,
            prompt_audio_path=self.prompt_audio,
            prompt_text=self.prompt_text,
            prompt_id=self.prompt_id,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            load_vllm=self.load_vllm,
            max_concurrency=self.max_concurrency,
            load_trt=self.load_trt,
            fp16=self.fp16,
            speed=self.speed,
            text_frontend=self.text_frontend,
        )

    def _output_dir(self) -> Path:
        return _split_path(
            self._resource_root() / _WAVEFORM_VIEW,
            self.source.split,
        )

    def _staging_dir(self) -> Path:
        base = _split_path(
            dynamic_home()
            / "anydataset"
            / "materialize"
            / self._resource_path()
            / _WAVEFORM_VIEW,
            self.source.split,
        )
        custom_root = None if self.root is None else self._output_dir()
        return materialization_staging_dir(base, custom_root=custom_root)

    def _token_output_dir(
        self,
        tokenizer: str,
        *,
        root: str | Path | None,
    ) -> Path:
        if root is not None:
            return Path(root).expanduser()
        return _split_path(
            self._token_resource_root(tokenizer),
            self.source.split,
        )

    def _token_resource_root(self, tokenizer: str) -> Path:
        if self.provider == _QWEN_PROVIDER:
            return self._resource_root() / "tokenizer" / tokenizer
        return self._resource_root() / tokenizer

    def _token_resource_path(self, tokenizer: str) -> Path:
        if self.provider == _QWEN_PROVIDER:
            return self._resource_path() / "tokenizer" / tokenizer
        return self._resource_path() / tokenizer

    def _resource_root(self) -> Path:
        if self.root is not None:
            return Path(self.root).expanduser()
        return datasets_home() / self._resource_path()

    def _resource_path(self) -> Path:
        if self.provider == _MOSS_PROVIDER:
            return _MOSS_RESOURCE_PATH
        if self.provider == _QWEN_PROVIDER:
            return QWEN_NATIVE_SPEECH_RESOURCE_DIR
        return _SPEECH_RESOURCE_PATH / self.provider

    def _waveform_input_id(self) -> str:
        return _waveform_input_id(
            self.source._dataset_factory(),
            self._provider_factory(),
            provider=self.provider,
            speaker_ids=(
                self._speaker_ids() if self.provider == _QWEN_PROVIDER else None
            ),
        )

    def _input_factory(self) -> DatasetFactory:
        source = self.source._dataset_factory()
        if self.provider != _QWEN_PROVIDER:
            return source
        return _QwenInputFactory(source, self._speaker_ids())

    def _input_id(self) -> str:
        factory = self.source._dataset_factory()
        if self.provider != _QWEN_PROVIDER:
            return _wmt19_input_id(factory)
        payload = {
            "source_spec": factory.spec_id,
            "speaker_assignment": {
                "mode": "pair-cycle",
                "speaker_ids": self._speaker_ids(),
            },
        }
        return _semantic_id("wmt19-qwen-source-speech-input-v1", payload)

    def _speaker_ids(self) -> tuple[str, ...]:
        return _QWEN_DEFAULT_SPEAKERS if self.speaker_ids is None else self.speaker_ids

    def _speech_schema(self, output: AudioView) -> Schema:
        if self.provider != _QWEN_PROVIDER:
            if output is not AudioView.WAVEFORM:
                raise ValueError("WMT19 paired waveform provider output must be waveform audio.")
            return waveform_schema()
        if output is not AudioView.FILE:
            raise ValueError("WMT19 Qwen synthesis provider must output encoded audio files.")
        requirement = AudioReq(
            views=frozenset({AudioView.FILE}),
            meta=frozenset({AudioMeta.DURATION, AudioMeta.SPEAKER_ID}),
        )
        return {
            **text_schema(),
            (Role.SOURCE, Modality.AUDIO): requirement,
            (Role.TARGET, Modality.AUDIO): requirement,
        }

    def _reject_speaker_ids(self) -> None:
        if self.speaker_ids is not None:
            raise ValueError(
                f"WMT19 {self.provider} synthesis does not accept speaker_ids."
            )

    def _validate_qwen_options(self) -> None:
        speakers = self._speaker_ids()
        if not isinstance(speakers, tuple) or not speakers:
            raise ValueError("WMT19 Qwen synthesis speaker_ids must be a non-empty tuple.")
        if any(not isinstance(speaker, str) or not speaker for speaker in speakers):
            raise ValueError("WMT19 Qwen synthesis speaker ids must be non-empty strings.")
        if len(set(speakers)) != len(speakers):
            raise ValueError("WMT19 Qwen synthesis speaker ids must be unique.")
        configured = {
            "reference_seconds": self.reference_seconds,
            "model": self.model,
            "revision": self.revision,
            "model_path": self.model_path,
            "prompt_audio": self.prompt_audio,
            "prompt_text": (
                None if self.prompt_text == DEFAULT_PROMPT_TEXT else self.prompt_text
            ),
            "prompt_id": None if self.prompt_id == DEFAULT_PROMPT_ID else self.prompt_id,
            "load_vllm": self.load_vllm or None,
            "load_trt": self.load_trt or None,
            "fp16": self.fp16 or None,
            "speed": None if self.speed == 1.0 else self.speed,
            "text_frontend": None if self.text_frontend else self.text_frontend,
        }
        names = sorted(name for name, value in configured.items() if value is not None)
        if names:
            raise ValueError(
                "Qwen synthesis does not accept reference/CosyVoice options: "
                f"{', '.join(names)}."
            )

    def _validate_moss_options(self) -> None:
        configured = {
            "model": self.model,
            "revision": self.revision,
            "model_path": self.model_path,
            "prompt_audio": self.prompt_audio,
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only or None,
            "load_vllm": self.load_vllm or None,
            "max_concurrency": (
                None if self.max_concurrency == 1 else self.max_concurrency
            ),
            "load_trt": self.load_trt or None,
            "fp16": self.fp16 or None,
            "speed": None if self.speed == 1.0 else self.speed,
            "text_frontend": None if self.text_frontend else self.text_frontend,
            "prompt_text": (
                None if self.prompt_text == DEFAULT_PROMPT_TEXT else self.prompt_text
            ),
            "prompt_id": None if self.prompt_id == DEFAULT_PROMPT_ID else self.prompt_id,
        }
        names = sorted(name for name, value in configured.items() if value is not None)
        if names:
            raise ValueError(
                "Legacy MOSS synthesis does not accept CosyVoice options: "
                f"{', '.join(names)}."
            )


@dataclass(frozen=True)
class _SynthesisFactory:
    """Open one complete physical synthesis universe."""

    dataset_factory: DatasetFactory
    output_dir: Path
    staging_dir: Path
    split: str
    dataset_id: str
    input_id: str
    provider_factory: SpeechProviderFactory
    keep_schema: Schema
    schema: Schema
    waveform_sample_rate: int | None
    roles: frozenset[Role] | None

    def __call__(self) -> MapStyleABC:
        dataset = self._binding().open()
        if self.waveform_sample_rate is None:
            return dataset
        try:
            return AudioWaveformView(
                dataset,
                (Role.SOURCE, Role.TARGET),
                sample_rate=self.waveform_sample_rate,
                trim_to_duration=True,
            )
        except BaseException:
            dataset.close()
            raise

    def segment_catalog_id(self) -> str | None:
        return self._binding().segment_catalog_id()

    def _binding(self) -> MaterializedModalityBinding | MaterializedSampleBinding:
        common = {
            "output_dir": self.output_dir,
            "access": MaterializedViewAccess.READ,
            "dataset_factory": self.dataset_factory,
            "staging_dir": self.staging_dir,
            "split": self.split,
            "dataset_id": self.dataset_id,
            "keep_schema": self.keep_schema,
            "input_id": self.input_id,
            "provider_id": self.provider_factory.provider_id,
            "output": self.provider_factory.output,
            "schema": self.schema,
        }
        if self.roles is not None:
            return MaterializedModalityBinding(roles=self.roles, **common)
        return MaterializedSampleBinding(**common)


@dataclass(frozen=True)
class _QwenInputFactory:
    source: DatasetFactory
    speaker_ids: tuple[str, ...]

    def __call__(self) -> MapStyleABC:
        dataset = self.source()
        try:
            if not isinstance(dataset, MapStyleABC):
                raise TypeError("WMT19 Qwen synthesis input must be map-style.")
            if not isinstance(dataset, SampleIdentity):
                raise TypeError("WMT19 Qwen synthesis input must provide sample_id().")
            assignment = SpeakerAssignment(self.speaker_ids, mode="cycle")
            wrapped = SpeakerIdDataset(
                dataset,
                {
                    (Role.SOURCE, Modality.TEXT): assignment,
                    (Role.TARGET, Modality.TEXT): assignment,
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
            if dataset is not None:
                _close(dataset)


def _wmt19_input_id(factory: _DatasetFactory) -> str:
    return f"wmt19-source-v1:{factory.spec_id}"


def _waveform_input_id(
    factory: _DatasetFactory,
    provider_factory: SpeechProviderFactory,
    *,
    provider: str,
    speaker_ids: tuple[str, ...] | None = None,
) -> str:
    if provider == _MOSS_PROVIDER:
        recipe = _MOSS_WAVEFORM_RECIPE
    elif provider == _QWEN_PROVIDER:
        recipe = {**_QWEN_WAVEFORM_RECIPE, "speaker_ids": speaker_ids}
    else:
        recipe = _COSYVOICE_WAVEFORM_RECIPE
    payload = {
        "source_spec": factory.spec_id,
        "provider": provider_factory.provider_id,
        "recipe": recipe,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    prefix = (
        "wmt19-moss-waveform-v1"
        if provider == _MOSS_PROVIDER
        else f"wmt19-{provider}-waveform-v1"
    )
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _semantic_id(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _close(dataset: object) -> None:
    close = getattr(dataset, "close", None)
    if callable(close):
        close()


def _split_path(root: Path, split: str) -> Path:
    return root / split


__all__ = ["DEFAULT_PROVIDER", "SpeechSynthesis"]
