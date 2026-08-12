"""Adapt Spark-TTS reference cloning to paired WMT19 speech synthesis.

The caller supplies one real bootstrap reference audio and its transcript.
Each pair first clones the source text from that reference, then clones the
target text from the generated source waveform and source transcript. No
speaker id or synthetic speaker assignment is introduced.

Spark's current Python runtime executes every batch serially. This workspace
adapter is intentionally limited to smoke tests and short probes; do not use it
for long-running dataset materialization.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from anydataset.provider import SourceReferenceTTSProvider
from anydataset.types import (
    AudioItem,
    AudioView,
    Role,
    TextView,
)

from zhuyin.models import SPARK_TTS, Artifact

DEFAULT_MODEL = SPARK_TTS.repo
DEFAULT_REVISION = SPARK_TTS.revision

_BACKEND_ID = "anytrain-spark-tts-0.5b"
_PAIRED_ADAPTER_ID = "anydataset-paired-spark-reference-v2"


class _SparkProvider(Protocol):
    prompt_text: str | None

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem: ...


@dataclass(frozen=True)
class SparkProviderFactory:
    """Load Spark-TTS and bind one explicit bootstrap reference."""

    reference_audio: str | PathLike[str]
    reference_text: str
    reference_id: str
    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    model_path: str | PathLike[str] | None = None
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    output: ClassVar[AudioView] = AudioView.WAVEFORM

    def __post_init__(self) -> None:
        _roles(self.source_role, self.target_role)
        _non_empty("model", self.model)
        _non_empty("revision", self.revision)
        _non_empty("reference_id", self.reference_id)
        _non_empty("reference_text", self.reference_text)
        reference = Path(self.reference_audio).expanduser()
        if not str(reference):
            raise ValueError("Spark reference_audio must be a non-empty path.")
        _positive_float("temperature", self.temperature)
        if self.top_p is not None and (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("Spark top_p must be in (0, 1] when set.")
        if self.top_k is not None and (
            isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0
        ):
            raise ValueError("Spark top_k must be positive when set.")

    @property
    def provider_id(self) -> str:
        payload = {
            "adapter": {
                "name": _PAIRED_ADAPTER_ID,
                "source_role": self.source_role.value,
                "target_role": self.target_role.value,
                "reference_id": self.reference_id,
                "reference_text": self.reference_text,
            },
            "backend": {
                "name": _BACKEND_ID,
                "model": self.model,
                "revision": self.revision,
                "options": {
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "top_k": self.top_k,
                },
            },
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return f"paired-spark-tts-v2:{hashlib.sha256(encoded).hexdigest()}"

    def __call__(self, device: str) -> PairedSparkProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("Spark provider device must be a non-empty string.")
        try:
            from anydataset.provider import SparkTTSProvider
            from anytrain.tts import TTSOptions
        except ImportError as exc:
            raise ImportError(
                "Online paired Spark synthesis requires AnyDataset's Spark "
                "provider and the AnyTrain Spark-TTS runtime."
            ) from exc

        extra = {} if self.top_k is None else {"top_k": self.top_k}
        options = TTSOptions(
            temperature=self.temperature,
            top_p=self.top_p,
            extra=extra,
        )
        load_options: dict[str, Any] = {
            "device": device,
            "local_files_only": True,
            "revision": None,
        }
        provider = SparkTTSProvider(
            self._model_source(),
            options=options,
            prompt_text=self.reference_text,
            **load_options,
        )
        return PairedSparkProvider(
            provider=cast(_SparkProvider, provider),
            reference_audio=str(Path(self.reference_audio).expanduser()),
            reference_text=self.reference_text,
            source_role=self.source_role,
            target_role=self.target_role,
        )

    def _model_source(self) -> str:
        artifact = (
            SPARK_TTS
            if self.model == DEFAULT_MODEL and self.revision == DEFAULT_REVISION
            else Artifact.custom("spark-tts", self.model, self.revision)
        )
        return str(artifact.ensure(
            path=self.model_path,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        ))


@dataclass
class _SparkSourceReferenceBackend:
    provider: _SparkProvider
    reference_audio: str
    reference_text: str

    def synthesize_source_batch(
        self,
        texts: Sequence[str],
    ) -> Sequence[AudioItem]:
        return tuple(
            self._synthesize(
                text,
                reference={AudioView.FILE: self.reference_audio},
                prompt_text=self.reference_text,
            )
            for text in texts
        )

    def synthesize_target_batch(
        self,
        texts: Sequence[str],
        *,
        source_texts: Sequence[str],
        source_audio: Sequence[AudioItem],
    ) -> Sequence[AudioItem]:
        return tuple(
            self._synthesize(
                text,
                reference=audio.views,
                prompt_text=source_text,
            )
            for text, source_text, audio in zip(
                texts,
                source_texts,
                source_audio,
                strict=True,
            )
        )

    def _synthesize(
        self,
        text: str,
        *,
        reference: Mapping[Any, Any],
        prompt_text: str,
    ) -> AudioItem:
        previous = self.provider.prompt_text
        self.provider.prompt_text = prompt_text
        try:
            output = self.provider(
                {
                    TextView.TEXT: text,
                    **reference,
                }
            )
        finally:
            self.provider.prompt_text = previous
        if not isinstance(output, AudioItem):
            raise TypeError("Spark provider must return an AudioItem.")
        if AudioView.WAVEFORM not in output.views:
            raise ValueError("Spark provider output is missing waveform audio.")
        return output


class PairedSparkProvider(SourceReferenceTTSProvider):
    """Bind Spark reference cloning to shared source-reference orchestration."""

    def __init__(
        self,
        provider: _SparkProvider,
        reference_audio: str,
        reference_text: str,
        source_role: Role = Role.SOURCE,
        target_role: Role = Role.TARGET,
    ) -> None:
        if not callable(provider):
            raise TypeError("Paired Spark provider must be callable.")
        _non_empty("reference_audio", reference_audio)
        _non_empty("reference_text", reference_text)
        self.provider = provider
        self.reference_audio = reference_audio
        self.reference_text = reference_text
        super().__init__(
            backend=_SparkSourceReferenceBackend(
                provider=provider,
                reference_audio=reference_audio,
                reference_text=reference_text,
            ),
            source_role=source_role,
            target_role=target_role,
        )


def _roles(source_role: Role, target_role: Role) -> None:
    if not isinstance(source_role, Role) or not isinstance(target_role, Role):
        raise TypeError("Spark source_role and target_role must be Role values.")
    if source_role is target_role:
        raise ValueError("Spark source_role and target_role must differ.")


def _non_empty(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"Spark {name} must be a non-empty string.")


def _positive_float(name: str, value: float | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Spark {name} must be numeric when set.")
    if value <= 0:
        raise ValueError(f"Spark {name} must be positive when set.")


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_REVISION",
    "PairedSparkProvider",
    "SparkProviderFactory",
]
