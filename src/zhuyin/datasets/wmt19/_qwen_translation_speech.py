"""Pinned Qwen CustomVoice provider for translated WMT19 speech pairs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, ClassVar

from anydataset.provider import QwenTTSProvider
from anydataset.types import (
    AudioItem,
    AudioView,
    FileBytes,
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

_ADAPTER_ID = "workspace-wmt19-translation-qwen-tts-pair-v2"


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


@dataclass
class QwenSpeechPromptCost:
    """Estimate one speech pair by its larger role-local Qwen prompt length."""

    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True
    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __call__(self, row: Any) -> int:
        if not isinstance(row, Mapping):
            raise TypeError("Qwen speech cost row must be a mapping.")
        tokenizer = self._load_tokenizer()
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
            encoded = tokenizer(_assistant_prompt(text), add_special_tokens=True)
            if not isinstance(encoded, Mapping):
                raise TypeError("Qwen speech tokenizer output must be a mapping.")
            input_ids = encoded.get("input_ids")
            if isinstance(input_ids, (str, bytes)) or not isinstance(
                input_ids,
                Sequence,
            ):
                raise TypeError("Qwen speech tokenizer input_ids must be a sequence.")
            costs.append(len(input_ids))
        return max(costs)

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                import transformers
            except ImportError as exc:
                raise ImportError(
                    "Qwen speech prompt costs require transformers."
                ) from exc
            source = _snapshot_source(
                DEFAULT_MODEL,
                DEFAULT_MODEL_REVISION,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                source,
                fix_mistral_regex=True,
                local_files_only=True,
            )
        return self._tokenizer


@dataclass(frozen=True)
class QwenSpeechProviderFactory:
    """Resolve one pinned local Qwen snapshot and construct an Opus provider."""

    speaker_ids: tuple[str, ...]
    cache_dir: str | PathLike[str] | None = None
    local_files_only: bool = True

    output: ClassVar[AudioView] = AudioView.FILE
    provider_id: ClassVar[str] = DEFAULT_PROVIDER_ID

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

    def __call__(self, device: str) -> QwenOpusProvider:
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
        return QwenOpusProvider(provider)


class QwenOpusProvider:
    """Encode role-local Qwen waveform outputs as Ogg/Opus payloads."""

    output = AudioView.FILE
    batch_only = True

    def __init__(self, provider: QwenTTSProvider) -> None:
        self.provider = provider

    def __call__(self, views: Mapping[Any, Any]) -> AudioItem:
        return _encode_opus(self.provider(views))

    def call_batch(
        self,
        batch: Any,
    ) -> Sequence[AudioItem] | Mapping[Any, Sequence[AudioItem]]:
        outputs = self.provider.call_batch(batch)
        if isinstance(outputs, Mapping):
            return {
                ref: tuple(_encode_opus(item) for item in items)
                for ref, items in outputs.items()
            }
        return tuple(_encode_opus(item) for item in outputs)

    def close(self) -> None:
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()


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


def _assistant_prompt(text: str) -> str:
    return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"


def _encode_opus(item: AudioItem) -> AudioItem:
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("Qwen Opus encoding requires a waveform view.")
    waveform, sample_rate = value
    import torch

    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2:
        raise ValueError("Qwen waveform must have shape [channel, time].")
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate <= 0
    ):
        raise ValueError("Qwen waveform sample rate must be a positive integer.")

    channels = int(waveform.shape[0])
    if channels == 1:
        layout = "mono"
    elif channels == 2:
        layout = "stereo"
    else:
        raise ValueError("Qwen Opus encoding supports one or two channels.")

    audio = (
        waveform.detach()
        .to(device="cpu", dtype=torch.float32)
        .clamp(-1.0, 1.0)
        .contiguous()
    )
    av = _av()
    frame = av.AudioFrame.from_ndarray(
        audio.numpy(),
        format="fltp",
        layout=layout,
    )
    frame.sample_rate = sample_rate
    resampler = av.AudioResampler(
        format="fltp",
        layout=layout,
        rate=DEFAULT_OPUS_SAMPLE_RATE,
    )
    output = BytesIO()
    with av.open(output, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=DEFAULT_OPUS_SAMPLE_RATE)
        stream.layout = layout
        stream.bit_rate = DEFAULT_OPUS_BIT_RATE
        for resampled in resampler.resample(frame):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for resampled in resampler.resample(None):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    payload = output.getvalue()
    return AudioItem(
        views={AudioView.FILE: FileBytes(payload, ".opus")},
        meta=item.meta,
    )


def _av() -> Any:
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "Qwen Opus encoding requires PyAV with the libopus encoder."
        ) from exc
    return av


__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_MODEL_REVISION",
    "DEFAULT_OPUS_BIT_RATE",
    "DEFAULT_OPUS_SAMPLE_RATE",
    "DEFAULT_PROVIDER_ID",
    "DEFAULT_SAMPLE_RATE",
    "QwenSpeechPromptCost",
    "QwenOpusProvider",
    "QwenSpeechProviderFactory",
]
