"""Derive paired speech and aligned audio-token views from native WMT19.

``SpeechSynthesis`` is an immutable logical resource owned by one
:class:`WMT19` source. Source and speech filters remain decision selections;
waveform synthesis and later tokenization each materialize their complete
universe and apply selections only at the returned dataset boundary.

New CosyVoice stores use provider-neutral roots below
``datasets/wmt19/speech/<provider>``. Explicit legacy ``provider="moss"``
continues to address the existing ``datasets/wmt19/moss_tts`` stores without
changing their identity or layout.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, cast

from anydataset.filter import FilterPipeline, FilterRule, FilterStage
from anydataset.store import (
    MaterializedSampleBinding,
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.types import AudioView

from zhuyin import _runtime, _runtime_bindings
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

if TYPE_CHECKING:
    from anydataset.dataset import MapStyleABC
    from anydataset.filter import FilterLabel
    from anydataset.store import MaterializationStatus

    from .wmt19 import WMT19, _DatasetFactory


DEFAULT_PROVIDER = "cosyvoice3"
_PROVIDERS = ("cosyvoice2", "cosyvoice3", "moss")
_MOSS_PROVIDER = "moss"
_MOSS_RESOURCE_PATH = Path("wmt19") / "moss_tts"
_SPEECH_RESOURCE_PATH = Path("wmt19") / "speech"
_WAVEFORM_VIEW = "waveform"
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

DatasetFactory = Callable[[], Any]


class SpeechProviderFactory(Protocol):
    output: ClassVar[AudioView]

    @property
    def provider_id(self) -> str: ...

    def __call__(self, device: str) -> Any: ...


type SpeechProviderFactoryBuilder = Callable[..., SpeechProviderFactory]


@dataclass(frozen=True)
class SpeechSynthesis:
    """Deferred provider-specific paired waveform universe."""

    source: WMT19
    provider: str = DEFAULT_PROVIDER
    root: str | PathLike[str] | None = None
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
            or self.reference_seconds <= 0
        ):
            raise ValueError("WMT19 synthesis reference_seconds must be positive or None.")
        if any(not isinstance(stage, FilterStage) for stage in self.filters):
            raise TypeError("WMT19 synthesis filters must contain FilterStage values.")
        if self.provider == _MOSS_PROVIDER:
            self._validate_moss_options()
        else:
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
    ) -> MaterializationStatus:
        """Run one explicit bounded provider-specific synthesis step."""

        descriptor = self._provider_factory()
        entry = _runtime_bindings.speech_entry(self.provider)
        resolved = _runtime.resolve(
            entry,
            device,
            overrides=_runtime_bindings.SPEECH_OVERRIDES,
        )
        provider = self._provider_factory(
            builder=cast(SpeechProviderFactoryBuilder, resolved.implementations[0])
        )
        if (
            provider.provider_id != descriptor.provider_id
            or provider.output is not descriptor.output
        ):
            raise ValueError(
                f"runtime implementation for {entry.key!r} changed the published "
                "speech provider contract."
            )
        options = ViewMaterializationOptions(
            max_shard_samples=max_shard_samples,
            batch_size=self._batch_size(batch_size),
            fragment_samples=commit_samples,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            write_workers=write_workers,
            write_prefetch=write_prefetch,
        )
        return self._binding(
            MaterializedViewAccess.WRITE,
            provider_factory=provider,
        ).produce(
            options,
            device=resolved.devices,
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
            / self._resource_path()
            / descriptor.preset,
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
        return self._factory(with_source_selection=False)

    def _selection_factory(self) -> DatasetFactory | None:
        has_source_selection = bool(self.source.filters)
        if not has_source_selection and not self.filters:
            return None
        base = self._factory(with_source_selection=has_source_selection)
        if not self.filters:
            return base
        return FilterPipeline(self.filters).selection_factory(base)

    def _factory(self, *, with_source_selection: bool) -> _SynthesisFactory:
        provider = self._provider_factory()
        dataset_factory = self.source._dataset_factory()
        return _SynthesisFactory(
            dataset_factory=dataset_factory,
            selection_factory=(
                self.source._selection_factory() if with_source_selection else None
            ),
            output_dir=self._output_dir(),
            staging_dir=self._staging_dir(),
            split=self.source.split,
            dataset_id=self.source.split,
            input_id=_wmt19_input_id(dataset_factory),
            provider_factory=provider,
        )

    def _binding(
        self,
        access: MaterializedViewAccess,
        *,
        provider_factory: SpeechProviderFactory | None = None,
    ) -> MaterializedSampleBinding:
        descriptor = self._provider_factory()
        return MaterializedSampleBinding(
            output_dir=self._output_dir(),
            access=access,
            dataset_factory=self.source._dataset_factory(),
            selection_factory=self._selection_factory(),
            staging_dir=self._staging_dir(),
            split=self.source.split,
            dataset_id=self.source.split,
            input_id=_wmt19_input_id(self.source._dataset_factory()),
            provider_id=descriptor.provider_id,
            output=descriptor.output,
            provider_factory=provider_factory,
            keep_schema=text_schema(),
            schema=waveform_schema(),
        )

    def _provider_factory(
        self,
        *,
        builder: SpeechProviderFactoryBuilder | None = None,
    ) -> SpeechProviderFactory:
        if self.provider == _MOSS_PROVIDER:
            factory = MossProviderFactory if builder is None else builder
            return factory(reference_seconds=self.reference_seconds)
        factory = CosyVoiceProviderFactory if builder is None else builder
        return factory(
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
            self._resource_root() / tokenizer,
            self.source.split,
        )

    def _resource_root(self) -> Path:
        if self.root is not None:
            return Path(self.root).expanduser()
        return datasets_home() / self._resource_path()

    def _resource_path(self) -> Path:
        if self.provider == _MOSS_PROVIDER:
            return _MOSS_RESOURCE_PATH
        return _SPEECH_RESOURCE_PATH / self.provider

    def _waveform_input_id(self) -> str:
        return _waveform_input_id(
            self.source._dataset_factory(),
            self._provider_factory(),
            provider=self.provider,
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
    """Open one complete synthesis universe, optionally replaying selection."""

    dataset_factory: DatasetFactory
    selection_factory: DatasetFactory | None
    output_dir: Path
    staging_dir: Path
    split: str
    dataset_id: str
    input_id: str
    provider_factory: SpeechProviderFactory

    def __call__(self) -> MapStyleABC:
        return MaterializedSampleBinding(
            self.output_dir,
            access=MaterializedViewAccess.READ,
            dataset_factory=self.dataset_factory,
            staging_dir=self.staging_dir,
            split=self.split,
            dataset_id=self.dataset_id,
            keep_schema=text_schema(),
            input_id=self.input_id,
            provider_id=self.provider_factory.provider_id,
            output=self.provider_factory.output,
            schema=waveform_schema(),
            selection_factory=self.selection_factory,
        ).open()


def _wmt19_input_id(factory: _DatasetFactory) -> str:
    return f"wmt19-source-v1:{factory.spec_id}"


def _waveform_input_id(
    factory: _DatasetFactory,
    provider_factory: SpeechProviderFactory,
    *,
    provider: str,
) -> str:
    recipe = (
        _MOSS_WAVEFORM_RECIPE
        if provider == _MOSS_PROVIDER
        else _COSYVOICE_WAVEFORM_RECIPE
    )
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


def _split_path(root: Path, split: str) -> Path:
    return root / split


# Compatibility alias for callers that imported the old concrete class name.
MossSynthesis = SpeechSynthesis

__all__ = ["DEFAULT_PROVIDER", "MossSynthesis", "SpeechSynthesis"]
