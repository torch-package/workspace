"""Adapt one lazy MOSS-TTS backend to paired WMT19 speech synthesis.

``MossProviderFactory`` is a frozen, process-safe materializer factory.  Its
identity describes only the logical MOSS backend and this paired-reference
adapter; dataset, filter, sample, device and physical cache paths belong to
other layers.  AnyDataset's MOSS provider and AnyTrain are imported only when
the factory is called.

``PairedMossProvider`` consumes source/target text pairs.  It first synthesizes
the source waveform, then uses that role-local waveform as the target
reference. Batched calls synthesize all sources together, then synthesize all
targets together with aligned pair-local references. It returns only the two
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

from anydataset.dataset.collate import Batch, collate_fn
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

DEFAULT_MODEL = "OpenMOSS-Team/MOSS-TTS-v1.5"
DEFAULT_CODEC_MODEL = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
DEFAULT_MODEL_REVISION = "cdd3b911b1585e3f2dbc7775ef10f9926f58850a"
DEFAULT_CODEC_REVISION = "3cd226ba2947efa357ef453bcad111b6eafba782"

_BACKEND_ID = "anytrain-moss-tts-v1.5"
_PAIRED_ADAPTER_ID = "anydataset-paired-moss-reference-v1"


class _MossProvider(Protocol):
    reference_role: Role | None

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem: ...

    def call_batch(
        self,
        batch: Batch,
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
        if self.model_path is not None:
            return str(Path(self.model_path).expanduser())
        return self._snapshot_source(self.model, self.revision)

    def _codec_source(self) -> str:
        if self.codec_model_path is not None:
            return str(Path(self.codec_model_path).expanduser())
        return self._snapshot_source(self.codec_model, self.codec_revision)

    def _snapshot_source(self, repo_id: str, revision: str) -> str:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Resolving pinned MOSS snapshots requires `huggingface-hub`."
            ) from exc
        return snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=(None if self.cache_dir is None else str(Path(self.cache_dir).expanduser())),
            local_files_only=self.local_files_only,
        )


@dataclass
class PairedMossProvider:
    """Generate a source waveform and its pair-local referenced target."""

    provider: _MossProvider
    reference_seconds: float | None = None
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    output = AudioView.WAVEFORM

    def __post_init__(self) -> None:
        if not callable(self.provider):
            raise TypeError("Paired MOSS provider must be callable.")
        _positive_float("reference_seconds", self.reference_seconds)
        _roles(self.source_role, self.target_role)

    def __call__(self, sample: Sample) -> Sample:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> tuple[Sample, ...]:
        """Batch sources, then batch targets with aligned pair-local references."""

        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise TypeError("Paired MOSS call_batch expects a sample sequence.")
        if not samples:
            return ()
        for sample in samples:
            _text(sample, self.source_role)
            _text(sample, self.target_role)

        source_audio = self._synthesize_batch(
            samples,
            role=self.source_role,
            reference_role=None,
        )
        target_samples = tuple(
            {
                **sample,
                (self.source_role, Modality.AUDIO): _reference(
                    audio,
                    self.reference_seconds,
                ),
            }
            for sample, audio in zip(samples, source_audio, strict=True)
        )
        target_audio = self._synthesize_batch(
            target_samples,
            role=self.target_role,
            reference_role=self.source_role,
        )
        return tuple(
            {
                (self.source_role, Modality.AUDIO): source,
                (self.target_role, Modality.AUDIO): target,
            }
            for source, target in zip(source_audio, target_audio, strict=True)
        )

    def _synthesize_batch(
        self,
        samples: Sequence[Sample],
        *,
        role: Role,
        reference_role: Role | None,
    ) -> tuple[AudioItem, ...]:
        text_ref = (role, Modality.TEXT)
        schema: dict[Reference, Requirement] = {
            text_ref: TextReq(views=frozenset({TextView.TEXT})),
        }
        if reference_role is not None:
            schema[reference_role, Modality.AUDIO] = AudioReq(
                views=frozenset({AudioView.WAVEFORM}),
            )
        batch = collate_fn(schema)(samples)
        previous_role = self.provider.reference_role
        self.provider.reference_role = reference_role
        try:
            outputs = self.provider.call_batch(batch)
        finally:
            self.provider.reference_role = previous_role
        return _batch_audio(outputs, text_ref, len(samples))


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


def _text(sample: Sample, role: Role) -> str:
    ref = (role, Modality.TEXT)
    try:
        item = sample[ref]
    except KeyError as exc:
        raise ValueError(f"MOSS sample is missing {role.value!r} text.") from exc
    if not isinstance(item, TextItem):
        raise TypeError(f"MOSS {role.value} text must be a TextItem.")
    try:
        text = item.views[TextView.TEXT]
    except KeyError as exc:
        raise ValueError(f"MOSS {role.value} text is missing TextView.TEXT.") from exc
    if not isinstance(text, str):
        raise TypeError(f"MOSS {role.value} text view must be a string.")
    return text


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
    expected: int,
) -> tuple[AudioItem, ...]:
    if isinstance(outputs, Mapping):
        try:
            values = outputs[text_ref]
        except KeyError as exc:
            raise ValueError(f"MOSS batch output is missing {text_ref!r}.") from exc
    else:
        values = outputs
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError("MOSS batch provider must return an audio sequence.")
    if len(values) != expected:
        raise ValueError(
            f"MOSS batch provider returned {len(values)} outputs for {expected} inputs."
        )
    return tuple(_audio(output) for output in values)


def _audio(output: Any) -> AudioItem:
    if not isinstance(output, AudioItem):
        raise TypeError("MOSS provider must return an AudioItem.")
    if AudioView.WAVEFORM not in output.views:
        raise ValueError("MOSS provider output is missing waveform audio.")
    return output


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
