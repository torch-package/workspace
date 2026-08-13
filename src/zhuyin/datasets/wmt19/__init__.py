"""WMT19 source and lazily loaded derived-resource entrances."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .wmt19 import WMT19

if TYPE_CHECKING:
    from ._qwen_speaker_grid import (
        LoadedQwenSpeakerGrid,
        QwenSpeakerGrid,
        SpeakerGridTokenizer,
        qwen_speaker_grid,
    )
    from .translation import WMT19TranslationDirection, WMT19Translations, translations
    from .translation_speech import (
        WMT19TranslationSpeech,
        WMT19TranslationSpeechCollection,
        translation_speech_dataset,
    )


def __getattr__(name: str) -> object:
    if name in {
        "LoadedQwenSpeakerGrid",
        "QwenSpeakerGrid",
        "SpeakerGridTokenizer",
        "qwen_speaker_grid",
    }:
        from ._qwen_speaker_grid import (
            LoadedQwenSpeakerGrid,
            QwenSpeakerGrid,
            SpeakerGridTokenizer,
            qwen_speaker_grid,
        )

        value = {
            "LoadedQwenSpeakerGrid": LoadedQwenSpeakerGrid,
            "QwenSpeakerGrid": QwenSpeakerGrid,
            "SpeakerGridTokenizer": SpeakerGridTokenizer,
            "qwen_speaker_grid": qwen_speaker_grid,
        }[name]
        globals()[name] = value
        return value
    if name in {"WMT19TranslationDirection", "WMT19Translations", "translations"}:
        from .translation import WMT19TranslationDirection, WMT19Translations, translations

        value = {
            "WMT19TranslationDirection": WMT19TranslationDirection,
            "WMT19Translations": WMT19Translations,
            "translations": translations,
        }[name]
        globals()[name] = value
        return value
    if name in {
        "WMT19TranslationSpeech",
        "WMT19TranslationSpeechCollection",
        "translation_speech_dataset",
    }:
        from .translation_speech import (
            WMT19TranslationSpeech,
            WMT19TranslationSpeechCollection,
            translation_speech_dataset,
        )

        value = {
            "WMT19TranslationSpeech": WMT19TranslationSpeech,
            "WMT19TranslationSpeechCollection": WMT19TranslationSpeechCollection,
            "translation_speech_dataset": translation_speech_dataset,
        }[name]
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "WMT19",
    "LoadedQwenSpeakerGrid",
    "QwenSpeakerGrid",
    "SpeakerGridTokenizer",
    "WMT19TranslationSpeech",
    "WMT19TranslationSpeechCollection",
    "WMT19TranslationDirection",
    "WMT19Translations",
    "translation_speech_dataset",
    "translations",
    "qwen_speaker_grid",
]
