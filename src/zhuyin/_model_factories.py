"""Construct workspace-pinned model implementations for resource workflows.

This module owns artifact-backed factories whose physical model source is a
workspace concern.  Device resolution and materialization lifecycle remain in
AnyDataset; callers select one of these concrete factories directly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ._audio_tokenizer_bindings import audio_tokenizer_binding
from ._audio_tokenizer_runtime import audio_tokenizer_runtime_factory

type ProviderFactory = Callable[[str], Any]

def qwen_translation_factory(load_options: Any) -> ProviderFactory:
    """Return the pinned Qwen translation provider factory."""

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


def audio_tokenizer_factory(name: str, *, non_blocking: bool = False) -> ProviderFactory:
    """Return the runtime factory for one approved tokenizer.

    ``non_blocking`` is an experiment-level BiCodec transfer option.  Other
    tokenizer backends reject it rather than silently ignoring the setting.
    """

    return audio_tokenizer_runtime_factory(
        audio_tokenizer_binding(name),
        non_blocking=non_blocking,
    )


def audio_bpe() -> type[Any]:
    """Return the pinned BiCodec semantic BPE implementation."""

    binding = audio_tokenizer_binding("bicodec")
    if not any(stream.name == "semantic" for stream in binding.spec.streams):
        raise ValueError("BiCodec tokenizer binding has no semantic stream.")
    from anytrain.audio.bpe import CodecBPE

    return CodecBPE


__all__ = [
    "audio_bpe",
    "audio_tokenizer_factory",
    "qwen_translation_factory",
    "qwen_translation_estimator",
]


def bicodec_detokenizer(device: str) -> Any:
    from anytrain.audio.codec import audio_backend_identity, audio_spec
    from anytrain.audio.codec.bicodec.codec import BiCodec
    from anytrain.audio.codec.bicodec.detokenizer import represent_detokenizer

    from .models import BICODEC

    source = BICODEC.ensure(local_files_only=True)
    backend = BiCodec.from_pretrained(
        model_dir=source,
        revision=BICODEC.revision,
        device=device,
        local_files_only=True,
    )
    return represent_detokenizer(backend, audio_spec("bicodec"), audio_backend_identity("bicodec"))
