"""Bind pinned CosyVoice providers to paired WMT19 speech synthesis.

This module owns only immutable workspace descriptors, logical provider
identity, location-neutral prompt resolution and the paired text/audio schema.
AnyTrain owns model inference and AnyDataset owns provider behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from math import isfinite
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar

from anydataset.types import (
    AudioMeta,
    AudioReq,
    AudioView,
    Modality,
    Role,
    Schema,
    TextMeta,
    TextReq,
    TextView,
)

from zhuyin.models import COSYVOICE2, COSYVOICE3, Artifact

DEFAULT_MODEL_V2 = COSYVOICE2.repo
DEFAULT_MODEL_V3 = COSYVOICE3.repo
DEFAULT_REVISION_V2 = COSYVOICE2.revision
DEFAULT_REVISION_V3 = COSYVOICE3.revision
DEFAULT_PROMPT_ID = "cosyvoice-official-zero-shot-v1"
DEFAULT_PROMPT_TEXT = "希望你以后能够做的比我还好呦。"
PROMPT_AUDIO_ENV = "COSYVOICE_PROMPT_AUDIO"

_PROVIDERS = ("cosyvoice2", "cosyvoice3")
_BACKEND_ID = "anytrain-cosyvoice-v1"
_PAIRED_ADAPTER_ID = "anydataset-paired-cosyvoice-zero-shot-v1"


@dataclass(frozen=True)
class CosyVoiceProviderFactory:
    """Lazy CosyVoice backend and paired zero-shot provider descriptor."""

    provider: str = "cosyvoice3"
    reference_seconds: float | None = None
    model: str | None = None
    revision: str | None = None
    model_path: str | PathLike[str] | None = None
    prompt_audio_path: str | PathLike[str] | None = None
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
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    output: ClassVar[AudioView] = AudioView.WAVEFORM

    def __post_init__(self) -> None:
        if self.provider not in _PROVIDERS:
            available = ", ".join(_PROVIDERS)
            raise ValueError(
                f"Unsupported CosyVoice provider {self.provider!r}; "
                f"available providers: {available}."
            )
        _roles(self.source_role, self.target_role)
        _positive_float("reference_seconds", self.reference_seconds)
        _non_empty("prompt_text", self.prompt_text)
        _non_empty("prompt_id", self.prompt_id)
        if self.model is not None:
            _non_empty("model", self.model)
        if self.revision is not None:
            _non_empty("revision", self.revision)
        if self.model is not None and self.revision is None:
            raise ValueError(
                "Custom CosyVoice models require a pinned revision."
            )
        for name, value in (
            ("load_trt", self.load_trt),
            ("fp16", self.fp16),
            ("local_files_only", self.local_files_only),
            ("text_frontend", self.text_frontend),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"CosyVoice {name} must be a bool.")
        validate_cosyvoice_batching(self.load_vllm, self.max_concurrency)
        _positive_float("speed", self.speed)

    @property
    def version(self) -> str:
        return "v2" if self.provider == "cosyvoice2" else "v3"

    @property
    def provider_id(self) -> str:
        """Return global backend, prompt and paired-adapter provenance."""

        payload = {
            "adapter": {
                "name": _PAIRED_ADAPTER_ID,
                "prompt_id": self.prompt_id,
                "prompt_text": self.prompt_text,
                "reference_seconds": _optional_float(self.reference_seconds),
                "source_role": self.source_role.value,
                "target_role": self.target_role.value,
            },
            "backend": {
                "name": _BACKEND_ID,
                "version": self.version,
                "model": self._model_id(),
                "revision": self._model_revision(),
                "load": {
                    "load_vllm": self.load_vllm,
                    "load_trt": self.load_trt,
                    "fp16": self.fp16,
                },
                "runtime": {
                    "speed": self.speed,
                    "text_frontend": self.text_frontend,
                },
            },
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"paired-cosyvoice-tts-v1:{hashlib.sha256(encoded).hexdigest()}"

    def __call__(self, device: str) -> Any:
        """Load the declared backend on ``device`` and bind pair synthesis."""

        if not isinstance(device, str) or not device:
            raise ValueError("CosyVoice provider device must be a non-empty string.")
        prompt_audio = self._prompt_audio_path()
        try:
            from anydataset.provider import (
                CosyVoiceTTSProvider,
                PairedCosyVoiceTTSProvider,
            )
            from anytrain.tts import TTSOptions
        except ImportError as exc:
            raise ImportError(
                "Online paired CosyVoice synthesis requires AnyDataset's "
                "CosyVoice providers and AnyTrain's CosyVoice backend."
            ) from exc
        provider = CosyVoiceTTSProvider(
            self._model_source(),
            version=self.version,
            options=TTSOptions(),
            device=device,
            max_concurrency=self.max_concurrency,
            runtime_kwargs={
                "speed": self.speed,
                "text_frontend": self.text_frontend,
            },
            load_vllm=self.load_vllm,
            load_trt=self.load_trt,
            fp16=self.fp16,
        )
        return PairedCosyVoiceTTSProvider(
            provider,
            prompt_audio=prompt_audio,
            prompt_text=self.prompt_text,
            reference_seconds=self.reference_seconds,
            source_role=self.source_role,
            target_role=self.target_role,
        )

    def _model_id(self) -> str:
        if self.model is not None:
            return self.model
        return DEFAULT_MODEL_V2 if self.provider == "cosyvoice2" else DEFAULT_MODEL_V3

    def _model_revision(self) -> str | None:
        if self.revision is not None or self.model is not None:
            return self.revision
        return (
            DEFAULT_REVISION_V2
            if self.provider == "cosyvoice2"
            else DEFAULT_REVISION_V3
        )

    def _model_source(self) -> str:
        artifact = self._artifact()
        return str(artifact.ensure(
            path=self.model_path,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        ))

    def _artifact(self) -> Artifact:
        default = COSYVOICE2 if self.provider == "cosyvoice2" else COSYVOICE3
        model = self._model_id()
        revision = self._model_revision()
        if revision is None:
            raise ValueError("Custom CosyVoice models require a pinned revision.")
        if model == default.repo and revision == default.revision:
            return default
        return Artifact.custom(self.provider, model, revision)

    def _prompt_audio_path(self) -> str:
        value: str | PathLike[str] | None = self.prompt_audio_path
        if value is None:
            value = os.environ.get(PROMPT_AUDIO_ENV)
        if value is None:
            raise RuntimeError(
                "CosyVoice synthesis requires a seed prompt audio path. Pass "
                "prompt_audio=... or set COSYVOICE_PROMPT_AUDIO."
            )
        path = Path(value).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"CosyVoice prompt audio does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"CosyVoice prompt audio is not a file: {path}")
        return str(path)


def text_schema(
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Schema:
    """Return the paired text contract retained during synthesis."""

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
    """Return the complete paired text plus waveform contract."""

    return _audio_schema(AudioView.WAVEFORM, source_role, target_role)


def token_schema(
    output: AudioView,
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Schema:
    """Return the complete paired text plus one audio-token contract."""

    if not isinstance(output, AudioView):
        raise TypeError("CosyVoice token output must be an AudioView.")
    return _audio_schema(output, source_role, target_role)


def _audio_schema(output: AudioView, source_role: Role, target_role: Role) -> Schema:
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


def _roles(source_role: Role, target_role: Role) -> None:
    if not isinstance(source_role, Role) or not isinstance(target_role, Role):
        raise TypeError("CosyVoice source_role and target_role must be Role values.")
    if source_role is target_role:
        raise ValueError("CosyVoice source_role and target_role must differ.")


def _non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"CosyVoice {name} must be a non-empty string.")


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"CosyVoice {name} must be a number when set.")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"CosyVoice {name} must be finite and positive when set.")


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"CosyVoice {name} must be an integer.")
    if value <= 0:
        raise ValueError(f"CosyVoice {name} must be positive.")


def validate_cosyvoice_batching(load_vllm: bool, max_concurrency: int) -> None:
    """Validate the shared CosyVoice backend batching contract."""

    if not isinstance(load_vllm, bool):
        raise TypeError("CosyVoice load_vllm must be a bool.")
    _positive_int("max_concurrency", max_concurrency)
    if max_concurrency > 1 and not load_vllm:
        raise ValueError(
            "CosyVoice max_concurrency greater than 1 requires load_vllm=True."
        )


def _optional_float(value: float | None) -> float | None:
    return None if value is None else float(value)


__all__ = [
    "DEFAULT_MODEL_V2",
    "DEFAULT_MODEL_V3",
    "DEFAULT_REVISION_V2",
    "DEFAULT_REVISION_V3",
    "DEFAULT_PROMPT_ID",
    "DEFAULT_PROMPT_TEXT",
    "PROMPT_AUDIO_ENV",
    "CosyVoiceProviderFactory",
    "text_schema",
    "token_schema",
    "waveform_schema",
]
