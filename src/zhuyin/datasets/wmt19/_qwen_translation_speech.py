"""Pinned Qwen CustomVoice provider for translated WMT19 speech pairs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar

from anydataset.provider import (
    OpusEncoder,
    QwenTTSProvider,
    WaveformToFileProvider,
)
from anydataset.types import (
    AudioView,
    Modality,
    Role,
    TextItem,
    TextView,
)

DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
DEFAULT_MODEL_REVISION = "0c0e3051f131929182e2c023b9537f8b1c68adfe"
DEFAULT_SAMPLE_RATE = 24_000
DEFAULT_DTYPE = "bfloat16"
DEFAULT_ATTN_IMPLEMENTATION = "flash_attention_2"
DEFAULT_OPUS_SAMPLE_RATE = 48_000
DEFAULT_OPUS_BIT_RATE = 64_000
DEFAULT_OPUS_VBR = "on"

_ADAPTER_ID = "workspace-wmt19-translation-qwen-tts-pair-v2"

# The v2 PyAV/libopus path omitted this option; libopus defaults to VBR on.
# Pinning it makes the shared encoder explicit without changing v2 semantics.
DEFAULT_OPUS_ENCODER = OpusEncoder(
    sample_rate=DEFAULT_OPUS_SAMPLE_RATE,
    bit_rate=DEFAULT_OPUS_BIT_RATE,
    vbr=DEFAULT_OPUS_VBR,
)


def _provider_id() -> str:
    payload = {
        "adapter": _ADAPTER_ID,
        "audio": {
            "format": "ogg-opus",
            "sample_rate": DEFAULT_OPUS_SAMPLE_RATE,
            "bit_rate": DEFAULT_OPUS_BIT_RATE,
        },
        "backend": {
            "model": DEFAULT_MODEL,
            "revision": DEFAULT_MODEL_REVISION,
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "dtype": DEFAULT_DTYPE,
            "attn_implementation": DEFAULT_ATTN_IMPLEMENTATION,
            "language": "Auto",
            "instruct": None,
            "runtime_kwargs": {},
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"qwen-translation-speech-v2:{hashlib.sha256(encoded).hexdigest()}"


DEFAULT_PROVIDER_ID = _provider_id()


def qwen_speech_provider_id(*, prefix: str, adapter: str) -> str:
    """Build a versioned identity for new pinned Qwen/Opus compositions."""

    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Qwen speech provider identity prefix must be non-empty.")
    if not isinstance(adapter, str) or not adapter:
        raise ValueError("Qwen speech provider adapter must be non-empty.")
    payload = {
        "adapter": adapter,
        "audio": {
            "format": "ogg-opus",
            "sample_rate": DEFAULT_OPUS_ENCODER.sample_rate,
            "bit_rate": DEFAULT_OPUS_ENCODER.bit_rate,
            "vbr": DEFAULT_OPUS_ENCODER.vbr,
        },
        "backend": {
            "model": DEFAULT_MODEL,
            "revision": DEFAULT_MODEL_REVISION,
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "dtype": DEFAULT_DTYPE,
            "attn_implementation": DEFAULT_ATTN_IMPLEMENTATION,
            "language": "Auto",
            "instruct": None,
            "runtime_kwargs": {},
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


@dataclass
class QwenSpeechPromptCost:
    """Estimate one speech pair by its larger role-local Qwen prompt length."""

    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True
    _estimator: Any = field(default=None, init=False, repr=False)

    def __call__(self, row: Any) -> int:
        if not isinstance(row, Mapping):
            raise TypeError("Qwen speech cost row must be a mapping.")
        estimator = self._load_estimator()
        costs: list[int] = []
        for role in (Role.SOURCE, Role.TARGET):
            item = row.get((role, Modality.TEXT))
            if not isinstance(item, TextItem):
                raise TypeError(
                    f"Qwen speech cost row requires a TextItem for role {role.value!r}."
                )
            text = item.views.get(TextView.TEXT)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Qwen speech text for role {role.value!r} must be non-empty."
                )
            costs.append(estimator.estimate(text))
        return max(costs)

    @property
    def identity(self) -> str:
        return self._load_estimator().identity

    def _load_estimator(self) -> Any:
        if self._estimator is None:
            try:
                from anytrain.tts.qwen import QwenCustomVoicePromptEstimator
            except ImportError as exc:
                raise ImportError(
                    "Qwen speech prompt costs require anytrain[qwen-tts]."
                ) from exc
            self._estimator = QwenCustomVoicePromptEstimator(
                model=DEFAULT_MODEL,
                revision=DEFAULT_MODEL_REVISION,
                cache_dir=None if self.cache_dir is None else Path(self.cache_dir),
                local_files_only=self.local_files_only,
            )
        return self._estimator


@dataclass(frozen=True)
class QwenSpeechProviderFactory:
    """Resolve one pinned local Qwen snapshot and construct an Opus provider."""

    speaker_ids: tuple[str, ...]
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True
    provider_id: str = DEFAULT_PROVIDER_ID

    output: ClassVar[AudioView] = AudioView.FILE

    def __post_init__(self) -> None:
        if not self.speaker_ids or any(
            not isinstance(speaker, str) or not speaker
            for speaker in self.speaker_ids
        ):
            raise ValueError("Qwen speech speaker_ids must be non-empty strings.")
        if len(set(self.speaker_ids)) != len(self.speaker_ids):
            raise ValueError("Qwen speech speaker_ids must be unique.")
        if not isinstance(self.local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")
        if not isinstance(self.provider_id, str) or not self.provider_id:
            raise ValueError("Qwen speech provider_id must be a non-empty string.")

    def __call__(self, device: str) -> WaveformToFileProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("Qwen speech device must be a non-empty string.")
        import torch

        source = _snapshot_source(
            DEFAULT_MODEL,
            DEFAULT_MODEL_REVISION,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )
        provider = QwenTTSProvider(
            source,
            default_language="Auto",
            runtime_kwargs={},
            device_map=device,
            dtype=torch.bfloat16,
            attn_implementation=DEFAULT_ATTN_IMPLEMENTATION,
        )
        supported = tuple(provider.tts.supported_speakers())
        if supported:
            missing = sorted(set(self.speaker_ids) - set(supported))
            if missing:
                raise ValueError(
                    "unsupported Qwen speech speaker ids: "
                    f"{', '.join(missing)}; available speakers: "
                    f"{', '.join(supported)}."
                )
        return WaveformToFileProvider(provider, DEFAULT_OPUS_ENCODER)


def _snapshot_source(
    model: str,
    revision: str,
    *,
    cache_dir: str | PathLike[str] | None,
    local_files_only: bool,
) -> str:
    path = Path(model).expanduser()
    if path.exists():
        return str(path.resolve())
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Resolving the pinned Qwen TTS snapshot requires huggingface-hub."
        ) from exc
    return snapshot_download(
        repo_id=model,
        revision=revision,
        cache_dir=(
            None
            if cache_dir is None
            else str(Path(cache_dir).expanduser())
        ),
        local_files_only=local_files_only,
    )


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_OPUS_BIT_RATE",
    "DEFAULT_OPUS_ENCODER",
    "DEFAULT_OPUS_SAMPLE_RATE",
    "DEFAULT_OPUS_VBR",
    "DEFAULT_PROVIDER_ID",
    "DEFAULT_SAMPLE_RATE",
    "QwenSpeechPromptCost",
    "QwenSpeechProviderFactory",
    "qwen_speech_provider_id",
]
