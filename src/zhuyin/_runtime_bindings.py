"""Workspace runtime entries for model-backed logical resources."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from anydataset.provider import AudioTokenizerSpec
from anydataset.types import AudioView, TextView

from ._audio_tokenizer_bindings import (
    audio_tokenizer_binding,
    audio_tokenizer_names,
)
from ._audio_tokenizer_runtime import artifact_audio_tokenizer_factory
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
    from .models import QWEN_TRANSLATION

    return _QwenTranslationArtifactFactory(qwen_spec(), load_options, QWEN_TRANSLATION)


def qwen_translation_estimator(load_options: Any) -> _QwenTranslationArtifactEstimator:
    """Return a lazy token estimator backed by the workspace artifact path."""

    from .datasets.wmt19.translation import qwen_spec
    from .models import QWEN_TRANSLATION

    return _QwenTranslationArtifactEstimator(qwen_spec(), load_options, QWEN_TRANSLATION)


@dataclass(frozen=True)
class _QwenTranslationArtifactFactory:
    spec: Any
    load_options: Any
    artifact: Any

    def __call__(self, device: str) -> Any:
        import torch
        from anytrain.translation.qwen import QwenTranslator
        from transformers import AutoModelForCausalLM, AutoTokenizer

        source = _qwen_translation_source(self.artifact, self.load_options)
        tokenizer = _qwen_translation_tokenizer(source, AutoTokenizer)
        options: dict[str, Any] = {
            "device_map": device,
            "local_files_only": True,
        }
        if self.spec.dtype is not None:
            options["dtype"] = getattr(torch, self.spec.dtype)
        model = AutoModelForCausalLM.from_pretrained(str(source), **options).eval()
        return QwenTranslator(
            model=model,
            tokenizer=tokenizer,
            spec=self.spec,
            device=torch.device(device),
            model_loaded_from="workspace-artifact",
        )


@dataclass
class _QwenTranslationArtifactEstimator:
    spec: Any
    load_options: Any
    artifact: Any
    _tokenizer: Any = field(default=None, init=False, repr=False)

    @property
    def tokenizer_loaded(self) -> bool:
        return self._tokenizer is not None

    def prompt_tokens(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> int:
        from anytrain.translation.qwen import translation_prompt

        tokenizer = self._load_tokenizer()
        prompt = translation_prompt(
            text,
            source_language=source_language,
            target_language=target_language,
            tokenizer=tokenizer,
        )
        return _qwen_token_count(tokenizer, prompt)

    def planned_tokens(
        self,
        text: str,
        *,
        source_language: str,
        target_language: str,
    ) -> int:
        return self.prompt_tokens(
            text,
            source_language=source_language,
            target_language=target_language,
        ) + self.spec.max_new_tokens

    def decoded_target_tokens(self, text: str) -> int:
        return _qwen_token_count(self._load_tokenizer(), _qwen_text(text))

    def _load_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            source = _qwen_translation_source(self.artifact, self.load_options)
            self._tokenizer = _qwen_translation_tokenizer(source, AutoTokenizer)
        return self._tokenizer

    def __getstate__(self) -> dict[str, Any]:
        return {
            "spec": self.spec,
            "load_options": self.load_options,
            "artifact": self.artifact,
            "_tokenizer": None,
        }


def _qwen_translation_source(artifact: Any, load_options: Any) -> Any:
    return artifact.ensure(
        cache_dir=load_options.cache_dir,
        local_files_only=load_options.local_files_only,
    )


def _qwen_translation_tokenizer(source: Any, auto_tokenizer: Any) -> Any:
    tokenizer = auto_tokenizer.from_pretrained(str(source), local_files_only=True)
    if getattr(tokenizer, "padding_side", None) != "left":
        tokenizer.padding_side = "left"
    return tokenizer


def _qwen_token_count(tokenizer: Any, text: str) -> int:
    from collections.abc import Mapping, Sequence

    from torch import Tensor

    encoded = tokenizer(text, add_special_tokens=True)
    if not isinstance(encoded, Mapping):
        raise TypeError("Qwen tokenizer output must be a mapping.")
    input_ids = encoded.get("input_ids")
    if isinstance(input_ids, Tensor):
        if input_ids.ndim != 1:
            raise TypeError("Qwen tokenizer input_ids must be rank 1 for one text.")
        count = input_ids.numel()
    elif isinstance(input_ids, Sequence) and not isinstance(
        input_ids,
        (str, bytes, bytearray),
    ):
        count = len(input_ids)
    else:
        raise TypeError("Qwen tokenizer input_ids must be a sequence.")
    if count <= 0:
        raise ValueError("Qwen tokenizer input_ids must not be empty.")
    return count


def _qwen_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("text must be a string.")
    if not value.strip():
        raise ValueError("text must not be empty.")
    return value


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
            base=artifact_audio_tokenizer_factory(binding),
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
    "qwen_translation_estimator",
    "speech_entry",
]
