"""Pinned Qwen CustomVoice providers for paired WMT19 speech resources."""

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

from zhuyin.models import QWEN_TTS

DEFAULT_MODEL = QWEN_TTS.repo
DEFAULT_MODEL_REVISION = QWEN_TTS.revision
DEFAULT_SAMPLE_RATE = 24_000
DEFAULT_DTYPE = "bfloat16"
DEFAULT_ATTN_IMPLEMENTATION = "flash_attention_2"
DEFAULT_OPUS_SAMPLE_RATE = 48_000
DEFAULT_OPUS_BIT_RATE = 64_000
DEFAULT_OPUS_VBR = "on"
DEFAULT_OMNI_MAX_CONCURRENCY = 4
DEFAULT_OMNI_GPU_MEMORY_UTILIZATION = 0.45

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


def _omni_provider_id() -> str:
    return qwen_omni_speech_provider_id(
        prefix="qwen-translation-speech-v3",
        adapter="workspace-wmt19-translation-qwen-tts-pair-v3",
    )


def qwen_omni_speech_provider_id(*, prefix: str, adapter: str) -> str:
    """Build a versioned identity for a pinned Qwen vLLM-Omni composition."""

    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Qwen speech provider identity prefix must be non-empty.")
    if not isinstance(adapter, str) or not adapter:
        raise ValueError("Qwen speech provider adapter must be non-empty.")
    payload = {
        "adapter": adapter,
        "audio": {
            "format": "ogg-opus",
            "sample_rate": DEFAULT_OPUS_SAMPLE_RATE,
            "bit_rate": DEFAULT_OPUS_BIT_RATE,
            "vbr": DEFAULT_OPUS_VBR,
        },
        "backend": {
            "model": DEFAULT_MODEL,
            "revision": DEFAULT_MODEL_REVISION,
            "sample_rate": DEFAULT_SAMPLE_RATE,
            "dtype": DEFAULT_DTYPE,
            "language": "Auto",
            "instruct": None,
            "runtime_kwargs": {},
            "inference": {
                "transformer_engine": "vllm_omni",
                "acoustic_engine": "torch",
            },
        },
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


OMNI_PROVIDER_ID = _omni_provider_id()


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


VLLM_OMNI_PROVIDER_ID = qwen_speech_provider_id(
    prefix="qwen-tts-vllm-omni-translation-speech-v1",
    adapter="workspace-wmt19-qwen-vllm-omni-translation-speech-v1",
)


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
        if self._estimator is not None:
            return self._estimator.identity
        return _qwen_prompt_delegate().identity

    def _load_estimator(self) -> Any:
        if self._estimator is None:
            source = QWEN_TTS.ensure(
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
            self._estimator = _QwenPromptEstimator(source)
        return self._estimator


@dataclass
class _QwenPromptEstimator:
    source: Path
    _estimator: Any = field(default=None, init=False, repr=False)
    _processor: Any = field(default=None, init=False, repr=False)

    @property
    def identity(self) -> str:
        return self._delegate().identity

    def estimate(self, text: str) -> int:
        estimator = self._delegate()
        if not estimator.processor_loaded:
            estimator._processor = self._load_processor()
        return estimator.estimate(text)

    def _delegate(self) -> Any:
        if self._estimator is None:
            self._estimator = _qwen_prompt_delegate()
        return self._estimator

    def _load_processor(self) -> Any:
        if self._processor is None:
            try:
                from transformers import AutoProcessor
            except ImportError as exc:
                raise ImportError(
                    "Qwen speech prompt costs require transformers; install "
                    "anytrain[qwen-tts]."
                ) from exc
            self._processor = AutoProcessor.from_pretrained(
                str(self.source),
                fix_mistral_regex=True,
                local_files_only=True,
            )
        return self._processor

    def __getstate__(self) -> dict[str, object]:
        return {"source": self.source, "_estimator": None, "_processor": None}


def _qwen_prompt_delegate() -> Any:
    try:
        from anytrain.tts.qwen import QwenCustomVoicePromptEstimator
    except ImportError as exc:
        raise ImportError(
            "Qwen speech prompt costs require anytrain[qwen-tts]."
        ) from exc
    return QwenCustomVoicePromptEstimator(
        model=DEFAULT_MODEL,
        revision=DEFAULT_MODEL_REVISION,
        local_files_only=True,
    )


@dataclass(frozen=True)
class QwenSpeechProviderFactory:
    """Resolve one pinned Qwen snapshot and construct a Torch or Omni provider."""

    speaker_ids: tuple[str, ...]
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True
    provider_id: str = DEFAULT_PROVIDER_ID
    load_vllm: bool = False
    max_concurrency: int = 1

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
        if type(self.load_vllm) is not bool:
            raise TypeError("Qwen speech load_vllm must be a bool.")
        if isinstance(self.max_concurrency, bool) or not isinstance(
            self.max_concurrency, int
        ) or self.max_concurrency <= 0:
            raise ValueError("Qwen speech max_concurrency must be positive.")

    def __call__(self, device: str) -> WaveformToFileProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("Qwen speech device must be a non-empty string.")
        import torch

        source = QWEN_TTS.ensure(
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )
        if self.load_vllm:
            from anytrain.tts import TTSInferenceConfig, TTSTransformerEngine

            provider = QwenTTSProvider(
                # vLLM-Omni's snapshot resolver writes HF lock/ref metadata even
                # for an already cached repo.  Pass the verified local artifact
                # so formal offline jobs never touch a read-only HF cache.
                str(source),
                default_language="Auto",
                runtime_kwargs={},
                local_files_only=True,
                revision=DEFAULT_MODEL_REVISION,
                inference=TTSInferenceConfig(
                    transformer_engine=TTSTransformerEngine.VLLM_OMNI,
                    max_concurrency=self.max_concurrency,
                ),
                omni_kwargs={
                    "gpu_memory_utilization": 0.45,
                    "init_timeout": 1200,
                    "stage_init_timeout": 1200,
                },
            )
        else:
            provider = QwenTTSProvider(
                str(source),
                default_language="Auto",
                runtime_kwargs={},
                local_files_only=True,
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


@dataclass(frozen=True)
class QwenOmniSpeechProviderFactory:
    """Construct the pinned Qwen vLLM-Omni provider for one model replica."""

    speaker_ids: tuple[str, ...]
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True
    provider_id: str = OMNI_PROVIDER_ID
    max_concurrency: int = DEFAULT_OMNI_MAX_CONCURRENCY
    gpu_memory_utilization: float = DEFAULT_OMNI_GPU_MEMORY_UTILIZATION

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
        if (
            isinstance(self.max_concurrency, bool)
            or not isinstance(self.max_concurrency, int)
            or self.max_concurrency <= 0
        ):
            raise ValueError("max_concurrency must be a positive integer.")
        if (
            isinstance(self.gpu_memory_utilization, bool)
            or not isinstance(self.gpu_memory_utilization, (int, float))
            or not 0 < self.gpu_memory_utilization <= 1
        ):
            raise ValueError("gpu_memory_utilization must be in (0, 1].")

    def __call__(self, device: str) -> WaveformToFileProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("Qwen speech device must be a non-empty string.")
        from anytrain.tts import TTSInferenceConfig, TTSTransformerEngine

        source = QWEN_TTS.ensure(
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
        )
        provider = QwenTTSProvider(
            str(source),
            default_language="Auto",
            runtime_kwargs={},
            local_files_only=True,
            inference=TTSInferenceConfig(
                transformer_engine=TTSTransformerEngine.VLLM_OMNI,
                max_concurrency=self.max_concurrency,
            ),
            omni_kwargs={
                "gpu_memory_utilization": float(self.gpu_memory_utilization),
            },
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

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_OMNI_GPU_MEMORY_UTILIZATION",
    "DEFAULT_OMNI_MAX_CONCURRENCY",
    "DEFAULT_OPUS_BIT_RATE",
    "DEFAULT_OPUS_ENCODER",
    "DEFAULT_OPUS_SAMPLE_RATE",
    "DEFAULT_OPUS_VBR",
    "DEFAULT_PROVIDER_ID",
    "OMNI_PROVIDER_ID",
    "VLLM_OMNI_PROVIDER_ID",
    "DEFAULT_SAMPLE_RATE",
    "QwenOmniSpeechProviderFactory",
    "QwenSpeechPromptCost",
    "QwenSpeechProviderFactory",
    "qwen_omni_speech_provider_id",
    "qwen_speech_provider_id",
]
