"""Workspace runtime entries for model-backed logical resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from anydataset.provider import AudioTokenizerSpec
from anydataset.types import AudioView, TextView

from ._audio_tokenizer_bindings import (
    audio_tokenizer_binding,
    audio_tokenizer_names,
)
from ._runtime import Entry, Overrides

type ProviderFactory = Callable[[str], Any]
type ProviderFactoryBuilder = Callable[..., ProviderFactory]
type BPEImplementation = Callable[[], type[Any]]

_QWEN_TRANSLATION_PROVIDER_ID = (
    "qwen-translation-v1:Qwen/Qwen3-0.6B:"
    "c1899de289a04d12100db370d81485cdf75e47ca:max-new-tokens=256"
)


@dataclass(frozen=True)
class _AudioTokenizerCapability:
    provider_id: str
    output: AudioView
    spec: AudioTokenizerSpec


@dataclass(frozen=True)
class _SpeechFactoryCapability:
    provider_identity: str
    output: AudioView


@dataclass(frozen=True)
class _TranslationFactoryCapability:
    provider_id: str
    output: TextView


@dataclass(frozen=True)
class _AudioBPECapability:
    provider_id: str
    stream: tuple[str, int, float | None, int | None]
    state: tuple[str, str]
    contract: tuple[str, ...]


def _qwen_speech_factory(*args: Any, **kwargs: Any) -> ProviderFactory:
    from .datasets.wmt19._qwen_translation_speech import QwenSpeechProviderFactory

    return QwenSpeechProviderFactory(*args, **kwargs)


def _moss_speech_factory(*args: Any, **kwargs: Any) -> ProviderFactory:
    from .datasets.wmt19._moss import MossProviderFactory

    return MossProviderFactory(*args, **kwargs)


def _spark_speech_factory(*args: Any, **kwargs: Any) -> ProviderFactory:
    from .datasets.wmt19._spark import SparkProviderFactory

    return SparkProviderFactory(*args, **kwargs)


def _cosyvoice_speech_factory(*args: Any, **kwargs: Any) -> ProviderFactory:
    from .datasets.wmt19._cosyvoice import CosyVoiceProviderFactory

    return CosyVoiceProviderFactory(*args, **kwargs)


def _qwen_translation_factory(load_options: Any) -> ProviderFactory:
    from .datasets.wmt19.translation import qwen_spec

    return qwen_spec().factory(load_options)


def _audio_tokenizer_entries() -> Mapping[str, Entry[ProviderFactory]]:
    entries: dict[str, Entry[ProviderFactory]] = {}
    for name in audio_tokenizer_names():
        binding = audio_tokenizer_binding(name)
        key = f"audio_tokenizer.{name}"
        entries[name] = Entry(
            key=key,
            capability=_AudioTokenizerCapability(
                provider_id=binding.provider_id,
                output=binding.output,
                spec=binding.spec,
            ),
            base=binding,
        )
    return MappingProxyType(entries)


_AUDIO_TOKENIZERS = _audio_tokenizer_entries()
AUDIO_TOKENIZER_OVERRIDES: Overrides[ProviderFactory] = Overrides()


def _speech_entries() -> Mapping[str, Entry[ProviderFactoryBuilder]]:
    entries: dict[str, Entry[ProviderFactoryBuilder]] = {}
    values: tuple[
        tuple[str, str, AudioView, ProviderFactoryBuilder],
        ...,
    ] = (
        ("qwen", "qwen-translation-speech-v2", AudioView.FILE, _qwen_speech_factory),
        ("moss", "paired-moss-tts-v1", AudioView.WAVEFORM, _moss_speech_factory),
        ("spark", "paired-spark-tts-v2", AudioView.WAVEFORM, _spark_speech_factory),
        (
            "cosyvoice2",
            "paired-cosyvoice-tts-v1:cosyvoice2",
            AudioView.WAVEFORM,
            _cosyvoice_speech_factory,
        ),
        (
            "cosyvoice3",
            "paired-cosyvoice-tts-v1:cosyvoice3",
            AudioView.WAVEFORM,
            _cosyvoice_speech_factory,
        ),
    )
    for name, identity, output, factory in values:
        entries[name] = Entry(
            key=f"wmt19.translation_speech.{name}",
            capability=_SpeechFactoryCapability(
                provider_identity=identity,
                output=output,
            ),
            base=factory,
        )
    return MappingProxyType(entries)


_SPEECH = _speech_entries()
SPEECH_OVERRIDES: Overrides[ProviderFactoryBuilder] = Overrides()
QWEN_SPEECH_OVERRIDES = SPEECH_OVERRIDES


_QWEN_TRANSLATION = Entry[ProviderFactoryBuilder](
    key="wmt19.translation.qwen",
    capability=_TranslationFactoryCapability(
        provider_id=_QWEN_TRANSLATION_PROVIDER_ID,
        output=TextView.TEXT,
    ),
    base=_qwen_translation_factory,
)
QWEN_TRANSLATION_OVERRIDES: Overrides[ProviderFactoryBuilder] = Overrides()


def _codec_bpe() -> type[Any]:
    from anytrain.audio.bpe import CodecBPE

    return CodecBPE


def _audio_bpe_entry() -> Entry[BPEImplementation]:
    binding = audio_tokenizer_binding("bicodec")
    stream = next(stream for stream in binding.spec.streams if stream.name == "semantic")
    return Entry(
        key="audio_bpe.bicodec.semantic",
        capability=_AudioBPECapability(
            provider_id=binding.provider_id,
            stream=(stream.name, stream.vocab_size, stream.frame_rate, stream.fixed_units),
            state=("codec_bpe.json", "anytrain-codec-bpe-state-v1"),
            contract=(
                "train_from_spec",
                "evaluate",
                "save_pretrained",
                "from_pretrained",
            ),
        ),
        base=_codec_bpe,
    )


_AUDIO_BPE = _audio_bpe_entry()
AUDIO_BPE_OVERRIDES: Overrides[BPEImplementation] = Overrides()


def audio_tokenizer_entry(name: str) -> Entry[ProviderFactory]:
    """Return the runtime entry for one workspace-approved tokenizer."""

    audio_tokenizer_binding(name)
    return _AUDIO_TOKENIZERS[name]


def speech_entry(name: str) -> Entry[ProviderFactoryBuilder]:
    """Return one runtime entry shared by WMT19 speech resources."""

    try:
        return _SPEECH[name]
    except KeyError as exc:
        available = ", ".join(_SPEECH)
        raise ValueError(
            f"unsupported WMT19 speech runtime {name!r}; available: {available}."
        ) from exc


def qwen_speech_entry() -> Entry[ProviderFactoryBuilder]:
    """Return the runtime entry for the pinned Qwen waveform factory."""

    return speech_entry("qwen")


def qwen_translation_entry() -> Entry[ProviderFactoryBuilder]:
    """Return the runtime entry for pinned Qwen translation."""

    return _QWEN_TRANSLATION


def audio_bpe_entry() -> Entry[BPEImplementation]:
    """Return the runtime entry for BiCodec semantic BPE operations."""

    return _AUDIO_BPE


__all__ = [
    "AUDIO_BPE_OVERRIDES",
    "AUDIO_TOKENIZER_OVERRIDES",
    "QWEN_SPEECH_OVERRIDES",
    "QWEN_TRANSLATION_OVERRIDES",
    "SPEECH_OVERRIDES",
    "audio_bpe_entry",
    "audio_tokenizer_entry",
    "qwen_speech_entry",
    "qwen_translation_entry",
    "speech_entry",
]
