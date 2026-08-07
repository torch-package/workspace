"""Concrete model adapters for the WMT19 streaming-S2ST producer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    TextItem,
    TextMeta,
    TextView,
)
from torch import Tensor

if TYPE_CHECKING:
    from speech_to_speech.synthesis import CodecPair

_LANGUAGE_NAMES = {
    Lang.ZH: "Chinese",
    Lang.EN: "English",
}


class QwenSourceTTS:
    """Batch Qwen CustomVoice synthesis for seed-side speech."""

    def __init__(
        self,
        *,
        model: str | Path,
        revision: str,
        device: str,
        zh_speaker: str,
        en_speaker: str,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        runtime_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        from anytrain.tts.qwen import QwenCustomVoiceTTS

        load_options: dict[str, object] = {
            "device_map": device,
            "dtype": _dtype(dtype),
            "revision": _string(revision, "Qwen source TTS revision"),
        }
        if attn_implementation is not None:
            load_options["attn_implementation"] = attn_implementation
        loader = cast(Any, QwenCustomVoiceTTS.from_pretrained)
        self.tts = loader(
            _snapshot_source(model, revision),
            runtime_kwargs=None if runtime_kwargs is None else dict(runtime_kwargs),
            **load_options,
        )
        self.speakers = {
            Lang.ZH: _string(zh_speaker, "Qwen Chinese source speaker"),
            Lang.EN: _string(en_speaker, "Qwen English source speaker"),
        }

    def __call__(self, texts: Sequence[TextItem]) -> Sequence[AudioItem]:
        values = [_text(item, "source TTS") for item in texts]
        language_ids = [_language(item, "source TTS") for item in texts]
        languages = [_language_name(language) for language in language_ids]
        speakers = [self.speakers[language] for language in language_ids]
        outputs = self.tts.synthesize_custom_voice(
            values,
            speakers=speakers,
            languages=languages,
        )
        return _audio_outputs(outputs, expected=len(values), speakers=speakers)


class QwenTranslation:
    """Deterministic Qwen chat translation that returns only generated text."""

    def __init__(
        self,
        *,
        model: str | Path,
        revision: str,
        device: str,
        dtype: str = "bfloat16",
        attn_implementation: str | None = None,
        max_new_tokens: int = 256,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("translation max_new_tokens must be positive.")
        load_options: dict[str, object] = {
            "device_map": device,
            "dtype": _dtype(dtype),
            "revision": _string(revision, "translation model revision"),
        }
        if attn_implementation is not None:
            load_options["attn_implementation"] = attn_implementation
        resolved_model = _snapshot_source(model, revision)
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved_model,
            revision=revision,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        loader = cast(Any, AutoModelForCausalLM.from_pretrained)
        self.model = loader(resolved_model, **load_options).eval()
        self.device = torch.device(device)
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def __call__(
        self,
        texts: Sequence[TextItem],
        target_languages: Sequence[Lang],
    ) -> Sequence[TextItem]:
        if len(texts) != len(target_languages):
            raise ValueError("translation language count must match the text batch.")
        prompts = [
            translation_prompt(
                _text(item, "translation"),
                source_language=_language(item, "translation"),
                target_language=target,
                tokenizer=self.tokenizer,
            )
            for item, target in zip(texts, target_languages)
        ]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        ).to(self.device)
        input_tokens = int(inputs["input_ids"].shape[1])
        generated = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if not isinstance(generated, Tensor) or generated.ndim != 2:
            raise TypeError("translation model generate() must return a rank-2 Tensor.")
        if generated.shape[0] != len(texts):
            raise ValueError("translation output count must match the input batch.")
        decoded = self.tokenizer.batch_decode(
            generated[:, input_tokens:],
            skip_special_tokens=True,
        )
        return [
            TextItem(
                views={TextView.TEXT: _translation_text(text)},
                meta={TextMeta.LANG: language},
            )
            for text, language in zip(decoded, target_languages)
        ]


class LongCatCodec:
    """Encode complete source/target waveform pairs with one LongCat model."""

    def __init__(
        self,
        *,
        device: str,
        revision: str,
        cache_dir: str | Path | None = None,
    ) -> None:
        from anytrain.codec.longcat import LongCat

        self.codec = LongCat.from_pretrained(
            cache_dir=cache_dir,
            revision=_string(revision, "LongCat revision"),
            device=device,
        )

    def __call__(
        self,
        sources: Sequence[AudioItem],
        targets: Sequence[AudioItem],
    ) -> Sequence[CodecPair]:
        from speech_to_speech.synthesis import CodecPair

        if len(sources) != len(targets):
            raise ValueError("codec source and target batch sizes must match.")
        return [
            CodecPair(self._encode(source), self._encode(target))
            for source, target in zip(sources, targets)
        ]

    def _encode(self, item: AudioItem) -> AudioItem:
        waveform, sample_rate = _waveform(item, "LongCat codec")
        if waveform.shape[0] != 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        codes = self.codec.encode(waveform.unsqueeze(0), sample_rate)
        if not isinstance(codes, Tensor) or codes.ndim != 3 or codes.shape[0] != 1:
            raise TypeError(
                "LongCat encode() must return one [batch, frame, codebook] Tensor."
            )
        return AudioItem(
            views={AudioView.LONGCAT: codes[0].detach().to(device="cpu").contiguous()}
        )


def translation_prompt(
    text: str,
    *,
    source_language: Lang,
    target_language: Lang,
    tokenizer: Any,
) -> str:
    """Build a no-reference prompt whose answer is the teacher label."""

    source = _language_name(source_language)
    target = _language_name(target_language)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise translation engine. Return only the translated "
                "text, without explanations, labels, or quotation marks."
            ),
        },
        {
            "role": "user",
            "content": f"Translate this {source} text into {target}:\n{text}",
        },
    ]
    template = tokenizer.apply_chat_template
    options: dict[str, object] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if _accepts_keyword(template, "enable_thinking"):
        options["enable_thinking"] = False
    prompt = template(messages, **options)
    if not isinstance(prompt, str) or not prompt:
        raise TypeError("translation tokenizer chat template must return a string.")
    return prompt


def _audio_outputs(
    values: object,
    *,
    expected: int,
    speakers: Sequence[str] | None = None,
) -> list[AudioItem]:
    if isinstance(values, Sequence):
        outputs = list(values)
    else:
        raise TypeError("TTS batch inference must return a sequence.")
    if len(outputs) != expected:
        raise ValueError("TTS output count must match the input batch.")
    if speakers is not None and len(speakers) != expected:
        raise ValueError("TTS speaker count must match the output batch.")
    result: list[AudioItem] = []
    for index, output in enumerate(outputs):
        waveform = getattr(output, "waveform", None)
        sample_rate = getattr(output, "sample_rate", None)
        if not isinstance(waveform, Tensor):
            raise TypeError("TTS output waveform must be a Tensor.")
        if type(sample_rate) is not int or sample_rate <= 0:
            raise TypeError("TTS output sample_rate must be a positive integer.")
        meta: dict[AudioMeta, object] = {
            AudioMeta.DURATION: float(waveform.shape[-1]) / sample_rate,
        }
        if speakers is not None:
            meta[AudioMeta.SPEAKER_ID] = speakers[index]
        result.append(
            AudioItem(
                views={
                    AudioView.WAVEFORM: (
                        waveform.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                        sample_rate,
                    )
                },
                meta=meta,
            )
        )
    return result


def _waveform(item: AudioItem, name: str) -> tuple[Tensor, int]:
    value = item.views.get(AudioView.WAVEFORM)
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} requires AudioView.WAVEFORM=(Tensor, sample_rate).")
    waveform, sample_rate = value
    if not isinstance(waveform, Tensor):
        raise TypeError(f"{name} waveform must be a Tensor.")
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2 or not waveform.shape[0] or not waveform.shape[-1]:
        raise ValueError(f"{name} waveform must have shape [channel, time].")
    if type(sample_rate) is not int or sample_rate <= 0:
        raise TypeError(f"{name} sample rate must be a positive integer.")
    return waveform, sample_rate


def _text(item: TextItem, name: str) -> str:
    value = item.views.get(TextView.TEXT)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} requires non-empty TextView.TEXT.")
    return value


def _language(item: TextItem, name: str) -> Lang:
    value = item.meta.get(TextMeta.LANG)
    if not isinstance(value, Lang):
        raise TypeError(f"{name} requires TextMeta.LANG.")
    return value


def _language_name(language: Lang) -> str:
    try:
        return _LANGUAGE_NAMES[language]
    except KeyError as error:
        supported = ", ".join(item.value for item in _LANGUAGE_NAMES)
        raise ValueError(
            f"streaming S2ST supports translation languages: {supported}."
        ) from error


def _translation_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("translation decoder outputs must be strings.")
    text = value.rsplit("</think>", 1)[-1].strip()
    if not text:
        raise ValueError("translation model generated empty text.")
    return text


def _accepts_keyword(method: Any, name: str) -> bool:
    parameters = signature(method).parameters.values()
    return any(
        parameter.name == name or parameter.kind is Parameter.VAR_KEYWORD
        for parameter in parameters
    )


def _snapshot_source(model: str | Path, revision: str) -> str:
    value = str(model)
    resolved_revision = _string(revision, "Hugging Face model revision")
    path = Path(value).expanduser()
    if path.exists():
        return str(path.resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=value,
        revision=resolved_revision,
    )


def _dtype(value: str) -> torch.dtype:
    name = _string(value, "model dtype")
    if name != "bfloat16":
        raise ValueError("streaming S2ST model dtype must be 'bfloat16'.")
    return torch.bfloat16


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


__all__ = [
    "LongCatCodec",
    "QwenSourceTTS",
    "QwenTranslation",
    "translation_prompt",
]
