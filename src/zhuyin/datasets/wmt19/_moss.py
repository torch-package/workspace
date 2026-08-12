"""Adapt one lazy MOSS-TTS backend to paired WMT19 speech synthesis.

``MossProviderFactory`` is a frozen, process-safe materializer factory.  Its
identity describes only the logical MOSS backend and this paired-reference
adapter; dataset, filter, sample, device and physical cache paths belong to
other layers.  AnyDataset's MOSS provider and AnyTrain are imported only when
the factory is called.

``PairedMossProvider`` binds MOSS batch/reference conversion to AnyDataset's
shared source-reference provider. The shared provider synthesizes all sources,
then all targets with aligned pair-local references. It returns only the two
generated audio items; a
``SampleMaterializer`` should retain source text with :func:`text_schema`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from anydataset.dataset.collate import SchemaBatch, collate_fn
from anydataset.provider import SourceReferenceTTSProvider
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Reference,
    Requirement,
    Role,
    Sample,
    Schema,
    TextItem,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin.models import MOSS_AUDIO_TOKENIZER, MOSS_TTS, Artifact

DEFAULT_MODEL = MOSS_TTS.repo
DEFAULT_CODEC_MODEL = MOSS_AUDIO_TOKENIZER.repo
DEFAULT_MODEL_REVISION = MOSS_TTS.revision
DEFAULT_CODEC_REVISION = MOSS_AUDIO_TOKENIZER.revision

_BACKEND_ID = "anytrain-moss-tts-v1.5"
_PAIRED_ADAPTER_ID = "anydataset-paired-moss-reference-v1"


class _MossProvider(Protocol):
    reference_role: Role | None

    def call_batch(
        self,
        batch: SchemaBatch,
    ) -> Sequence[Any] | Mapping[tuple[Role, Modality], Sequence[Any]]: ...


@dataclass(frozen=True)
class MossProviderFactory:
    """Lazy global MOSS backend plus paired-reference adapter descriptor.

    ``model`` and ``codec_model`` plus their pinned revisions are logical
    artifact identities. Optional ``*_path`` values may point at
    location-specific snapshots without changing provider identity; callers are
    responsible for ensuring those snapshots contain the declared artifacts.
    Without explicit ``*_path`` values, provider construction resolves both
    repos to their pinned snapshots before handing them to AnyTrain. MOSS's
    remote processor requires a concrete model directory after its custom code
    is loaded, so passing the logical model id through is not sufficient.
    """

    reference_seconds: float | None = None
    model: str = DEFAULT_MODEL
    codec_model: str = DEFAULT_CODEC_MODEL
    revision: str = DEFAULT_MODEL_REVISION
    codec_revision: str = DEFAULT_CODEC_REVISION
    model_path: str | PathLike[str] | None = None
    codec_model_path: str | PathLike[str] | None = None
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = False
    trust_remote_code: bool = True
    dtype: str | None = "auto"
    attn_implementation: str | None = "sdpa"
    sample_rate: int | None = None
    max_new_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    seed: int | None = None
    do_sample: bool | None = None
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    output: ClassVar[AudioView] = AudioView.WAVEFORM

    def __post_init__(self) -> None:
        _roles(self.source_role, self.target_role)
        _non_empty("model", self.model)
        _non_empty("codec_model", self.codec_model)
        _non_empty("revision", self.revision)
        _non_empty("codec_revision", self.codec_revision)
        _positive_float("reference_seconds", self.reference_seconds)
        _positive_int("sample_rate", self.sample_rate)
        _positive_int("max_new_tokens", self.max_new_tokens)
        _positive_float("temperature", self.temperature)
        if self.top_p is not None and (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("MOSS top_p must be in (0, 1] when set.")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("MOSS seed must be an integer when set.")
        if self.do_sample is not None and not isinstance(self.do_sample, bool):
            raise TypeError("MOSS do_sample must be a bool or None.")
        for name, value in (
            ("dtype", self.dtype),
            ("attn_implementation", self.attn_implementation),
        ):
            if value is not None:
                _non_empty(name, value)

    @property
    def provider_id(self) -> str:
        """Return global backend+adapter provenance without importing AnyTrain."""

        payload = {
            "adapter": {
                "name": _PAIRED_ADAPTER_ID,
                "reference_seconds": _optional_float(self.reference_seconds),
                "source_role": self.source_role.value,
                "target_role": self.target_role.value,
            },
            "backend": {
                "name": _BACKEND_ID,
                "model": self.model,
                "codec_model": self.codec_model,
                "revision": self.revision,
                "codec_revision": self.codec_revision,
                "dtype": self.dtype,
                "attn_implementation": self.attn_implementation,
                "options": {
                    "sample_rate": self.sample_rate,
                    "max_new_tokens": self.max_new_tokens,
                    "temperature": _optional_float(self.temperature),
                    "top_p": _optional_float(self.top_p),
                    "seed": self.seed,
                    "do_sample": self.do_sample,
                },
            },
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"paired-moss-tts-v1:{hashlib.sha256(encoded).hexdigest()}"

    def __call__(self, device: str) -> PairedMossProvider:
        """Load the declared backend on ``device`` and bind pair synthesis."""

        if not isinstance(device, str) or not device:
            raise ValueError("MOSS provider device must be a non-empty string.")
        try:
            from anydataset.provider import MossTTSProvider
            from anytrain.tts import TTSOptions
        except ImportError as exc:
            raise ImportError(
                "Online paired MOSS synthesis requires AnyDataset's MOSS "
                "provider and the AnyTrain MOSS-TTS runtime."
            ) from exc

        option_values = {
            "sample_rate": self.sample_rate,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        options = TTSOptions(
            **{name: value for name, value in option_values.items() if value is not None}
        )
        runtime_kwargs = None if self.do_sample is None else {"do_sample": self.do_sample}
        model_source = self._model_source()
        codec_source = self._codec_source()
        load_options: dict[str, Any] = {
            "codec_model": codec_source,
            "device": device,
            "local_files_only": self.local_files_only,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.cache_dir is not None:
            load_options["cache_dir"] = str(Path(self.cache_dir).expanduser())
        # The snapshot path already binds the revision. MOSS's custom processor
        # forwards a non-None revision into ProcessorMixin, which Transformers 5
        # rejects as an unexpected constructor argument.
        load_options["revision"] = None
        if self.dtype is not None:
            load_options["dtype"] = self.dtype
        if self.attn_implementation is not None:
            load_options["attn_implementation"] = self.attn_implementation
        provider = MossTTSProvider(
            model_source,
            options=options,
            reference_role=None,
            runtime_kwargs=runtime_kwargs,
            **load_options,
        )
        return PairedMossProvider(
            provider=cast(_MossProvider, provider),
            reference_seconds=self.reference_seconds,
            source_role=self.source_role,
            target_role=self.target_role,
        )

    def _model_source(self) -> str:
        return str(self._artifact("model").ensure(
            path=self.model_path,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        ))

    def _codec_source(self) -> str:
        return str(self._artifact("codec").ensure(
            path=self.codec_model_path,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        ))

    def _artifact(self, kind: str) -> Artifact:
        if kind == "model":
            if self.model == DEFAULT_MODEL and self.revision == DEFAULT_MODEL_REVISION:
                return MOSS_TTS
            return Artifact.custom("moss-tts", self.model, self.revision)
        if kind == "codec":
            if (
                self.codec_model == DEFAULT_CODEC_MODEL
                and self.codec_revision == DEFAULT_CODEC_REVISION
            ):
                return MOSS_AUDIO_TOKENIZER
            return Artifact.custom(
                "moss-audio-tokenizer",
                self.codec_model,
                self.codec_revision,
            )
        raise ValueError(f"unsupported MOSS artifact kind {kind!r}.")


@dataclass
class _MossSourceReferenceBackend:
    provider: _MossProvider
    reference_seconds: float | None
    source_role: Role
    target_role: Role

    def synthesize_source_batch(
        self,
        texts: Sequence[str],
    ) -> Sequence[AudioItem]:
        return self._synthesize_batch(
            texts,
            role=self.source_role,
            reference_role=None,
            reference_audio=None,
        )

    def synthesize_target_batch(
        self,
        texts: Sequence[str],
        *,
        source_texts: Sequence[str],
        source_audio: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        del source_texts
        return self._synthesize_batch(
            texts,
            role=self.target_role,
            reference_role=self.source_role,
            reference_audio=tuple(
                _reference(audio, self.reference_seconds) for audio in source_audio
            ),
        )

    def _synthesize_batch(
        self,
        texts: Sequence[str],
        *,
        role: Role,
        reference_role: Role | None,
        reference_audio: Sequence[AudioItem] | None,
    ) -> Sequence[AudioItem]:
        text_ref = (role, Modality.TEXT)
        schema: dict[Reference, Requirement] = {
            text_ref: TextReq(views=frozenset({TextView.TEXT})),
        }
        samples: tuple[Sample, ...]
        if reference_role is not None:
            schema[reference_role, Modality.AUDIO] = AudioReq(
                views=frozenset({AudioView.WAVEFORM}),
            )
            if reference_audio is None:
                raise ValueError("MOSS target synthesis requires reference audio.")
            samples = tuple(
                {
                    text_ref: TextItem(views={TextView.TEXT: text}),
                    (reference_role, Modality.AUDIO): audio,
                }
                for text, audio in zip(texts, reference_audio, strict=True)
            )
        else:
            samples = tuple({text_ref: TextItem(views={TextView.TEXT: text})} for text in texts)
        batch = collate_fn(schema)(samples)
        previous_role = self.provider.reference_role
        self.provider.reference_role = reference_role
        try:
            outputs = self.provider.call_batch(batch)
        finally:
            self.provider.reference_role = previous_role
        return _batch_audio(outputs, text_ref)


class PairedMossProvider(SourceReferenceTTSProvider):
    """Bind MOSS reference conversion to shared source-reference orchestration."""

    def __init__(
        self,
        provider: _MossProvider,
        reference_seconds: float | None = None,
        source_role: Role = Role.SOURCE,
        target_role: Role = Role.TARGET,
    ) -> None:
        if not callable(getattr(provider, "call_batch", None)):
            raise TypeError("Paired MOSS provider must define call_batch().")
        _positive_float("reference_seconds", reference_seconds)
        self.provider = provider
        self.reference_seconds = reference_seconds
        super().__init__(
            backend=_MossSourceReferenceBackend(
                provider=provider,
                reference_seconds=reference_seconds,
                source_role=source_role,
                target_role=target_role,
            ),
            source_role=source_role,
            target_role=target_role,
        )


def text_schema(
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Schema:
    """Return the source/target text contract retained during synthesis."""

    _roles(source_role, target_role)
    requirement = TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
    return {
        (source_role, Modality.TEXT): requirement,
        (target_role, Modality.TEXT): requirement,
    }


def waveform_schema(
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Schema:
    """Return the complete paired text plus waveform store contract."""

    return _audio_schema(AudioView.WAVEFORM, source_role, target_role)


def token_schema(
    output: AudioView,
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Schema:
    """Return the complete paired text plus one audio-token view contract."""

    if not isinstance(output, AudioView):
        raise TypeError("MOSS token output must be an AudioView.")
    return _audio_schema(output, source_role, target_role)


def _audio_schema(
    output: AudioView,
    source_role: Role,
    target_role: Role,
) -> Schema:
    _roles(source_role, target_role)
    requirement = AudioReq(
        views=frozenset({output}),
        meta=frozenset({AudioMeta.DURATION}),
    )
    return {
        **text_schema(source_role, target_role),
        (source_role, Modality.AUDIO): requirement,
        (target_role, Modality.AUDIO): requirement,
    }


def _reference(item: AudioItem, seconds: float | None) -> AudioItem:
    if seconds is None:
        return item
    waveform, sample_rate = _waveform(item)
    import torch

    tensor = torch.as_tensor(waveform)
    sample_count = max(1, int(round(seconds * sample_rate)))
    clipped = tensor[..., :sample_count]
    return AudioItem(
        views={AudioView.WAVEFORM: (clipped, sample_rate)},
        meta={
            **item.meta,
            AudioMeta.DURATION: float(clipped.shape[-1]) / float(sample_rate),
        },
    )


def _batch_audio(
    outputs: Sequence[Any] | Mapping[tuple[Role, Modality], Sequence[Any]],
    text_ref: tuple[Role, Modality],
) -> Sequence[AudioItem]:
    if isinstance(outputs, Mapping):
        try:
            values = outputs[text_ref]
        except KeyError as exc:
            raise ValueError(f"MOSS batch output is missing {text_ref!r}.") from exc
    else:
        values = outputs
    return cast(Sequence[AudioItem], values)


def _waveform(item: AudioItem) -> tuple[Any, int]:
    try:
        value = item.views[AudioView.WAVEFORM]
    except KeyError as exc:
        raise ValueError("MOSS reference audio is missing waveform audio.") from exc
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("MOSS waveform view must be a (waveform, sample_rate) tuple.")
    waveform, sample_rate = value
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
        raise TypeError("MOSS waveform sample rate must be an integer.")
    if sample_rate <= 0:
        raise ValueError("MOSS waveform sample rate must be positive.")
    return waveform, sample_rate


def _roles(source_role: Role, target_role: Role) -> None:
    if not isinstance(source_role, Role) or not isinstance(target_role, Role):
        raise TypeError("MOSS source_role and target_role must be Role values.")
    if source_role is target_role:
        raise ValueError("MOSS source_role and target_role must differ.")


def _non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"MOSS {name} must be a non-empty string.")


def _positive_int(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"MOSS {name} must be an integer when set.")
    if value <= 0:
        raise ValueError(f"MOSS {name} must be positive when set.")


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"MOSS {name} must be numeric when set.")
    if value <= 0:
        raise ValueError(f"MOSS {name} must be positive when set.")


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


__all__ = [
    "DEFAULT_CODEC_MODEL",
    "DEFAULT_CODEC_REVISION",
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "MossProviderFactory",
    "PairedMossProvider",
    "text_schema",
    "token_schema",
    "waveform_schema",
]
