"""Load waveform and tokenizer views of prepared Qwen TTS speaker grids."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import auto
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, Union, cast

import torch
from anydataset import AnyDataset, Source, Spec
from anydataset.dataset.speaker import SpeakerAudioGrid, TextRef
from anydataset.types import (
    AudioItem,
    AudioView,
    Lang,
    Modality,
    Role,
    Sample,
    TextItem,
    TextMeta,
)

from zhuyin._compat import StrEnum
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_DEFAULT_VARIANT,
    SPEAKER_GRID_MANIFEST_NAME,
    SPEAKER_GRID_SUMMARY_MANIFEST_NAME,
    copy_speaker_grid_manifest,
    load_speaker_grid_manifest,
    speaker_grid_manifest_path,
    speaker_grid_resource,
    speaker_grid_root,
    speaker_grid_summary_manifest_path,
    speaker_grid_variant,
)
from zhuyin.datasets.wmt19._qwen_tts_selection import apply as _apply_selection

DEFAULT_VARIANT = SPEAKER_GRID_DEFAULT_VARIANT


class Tokenizer(StrEnum):
    """Audio-tokenizer view stored over a Qwen TTS speaker grid."""

    BICODEC = auto()
    GLM4 = auto()
    LONGCAT = auto()


@dataclass(frozen=True)
class SpeakerGridView:
    """Deferred Qwen TTS speaker-grid view.

    The view captures path, tokenizer, language and optional grid-selection options.
    Call load() to open the physical store. Grid selections are independent of
    WMT19 source-filter revisions and are bound to this exact physical grid.
    """

    root: str | PathLike[str] | None
    tokenizer: Tokenizer | None
    split: str
    text_ref: TextRef
    audio_ref: tuple[Role, Modality]
    source_lang: Lang
    target_lang: Lang
    filter_revision: str | None = None

    def filter(self, revision: str | None) -> SpeakerGridView:
        """Bind an immutable grid source-selection revision, or None for all sources."""

        if revision is not None and (not isinstance(revision, str) or not revision):
            raise TypeError("Qwen TTS grid filter revision must be a non-empty str or None.")
        return replace(self, filter_revision=revision)

    def load(self) -> SpeakerAudioGrid:
        """Open the selected waveform or tokenizer speaker grid."""

        root = _root_for_tokenizer(self.root, self.tokenizer)
        grid = _grid(
            root=root,
            split=self.split,
            text_ref=self.text_ref,
            audio_ref=self.audio_ref,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )
        if self.filter_revision is None:
            return grid
        return _apply_selection(
            grid,
            root=root,
            revision=self.filter_revision,
            split=self.split,
        )


def speaker_grid(
    *,
    root: str | PathLike[str] | None = None,
    tokenizer: Tokenizer | str | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
) -> SpeakerGridView:
    """Select one prepared Qwen TTS speaker grid.

    tokenizer=None selects the waveform store. Passing "longcat", "bicodec",
    or "glm4" selects the corresponding token-view sibling store while preserving
    the same source × text × speaker grid contract. Call .load() to open it.
    """

    return SpeakerGridView(
        root=root,
        tokenizer=None if tokenizer is None else Tokenizer(tokenizer),
        split=split,
        text_ref=text_ref,
        audio_ref=audio_ref,
        source_lang=Lang(source_lang),
        target_lang=Lang(target_lang),
    )


def _grid(
    *,
    root: str | PathLike[str],
    split: str,
    text_ref: TextRef,
    audio_ref: tuple[Role, Modality],
    source_lang: Lang,
    target_lang: Lang,
) -> SpeakerAudioGrid:
    store_root = Path(root).expanduser()
    speaker_ids, row_specs = load_speaker_grid_manifest(store_root)
    dataset = AnyDataset(
        Spec(
            source=Source.STORE,
            path=str(store_root),
            split=split,
        ),
        parse_fn=_SpeakerGridParser(
            text_ref=text_ref,
            audio_ref=audio_ref,
            languages=frozenset({source_lang, target_lang}),
        ),
    )
    return SpeakerAudioGrid(
        dataset,
        speaker_ids,
        text_ref=text_ref,
        audio_ref=audio_ref,
        row_specs=row_specs,
    )


@dataclass(frozen=True)
class _SpeakerGridParser:
    text_ref: TextRef
    audio_ref: tuple[Role, Modality]
    languages: frozenset[Lang]

    def __call__(self, row: Any) -> Sample:
        if not isinstance(row, Mapping):
            raise TypeError("Qwen TTS speaker cell must be a sample mapping.")
        sample = cast(Sample, row)
        _require_text_language(sample, self.text_ref, languages=self.languages)
        return _decode_audio_file(sample, self.audio_ref)


def _require_text_language(
    sample: Sample,
    text_ref: TextRef,
    *,
    languages: frozenset[Lang],
) -> None:
    text = sample.get(text_ref)
    if not isinstance(text, TextItem):
        raise TypeError(f"Qwen TTS speaker cell must contain text at {text_ref!r}.")
    language = text.meta.get(TextMeta.LANG)
    if language is None:
        raise ValueError(
            f"Qwen TTS speaker cell text at {text_ref!r} is missing TextMeta.LANG."
        )
    if not isinstance(language, Lang):
        raise TypeError(
            f"Qwen TTS speaker cell text at {text_ref!r} has non-Lang language metadata."
        )
    if language not in languages:
        expected = ", ".join(sorted(lang.value for lang in languages))
        raise ValueError(
            f"Qwen TTS speaker cell language {language.value!r} is not one of: {expected}."
        )


def _root_for_tokenizer(
    root: str | PathLike[str] | None,
    tokenizer: Tokenizer | str | None,
) -> Path:
    if tokenizer is None:
        return speaker_grid_root(root)
    resolved = Tokenizer(tokenizer)
    return speaker_grid_root(root, tokenizer=resolved.value)


def _decode_audio_file(
    sample: Sample,
    audio_ref: tuple[Role, Modality],
) -> Sample:
    audio = sample.get(audio_ref)
    if not isinstance(audio, AudioItem) or AudioView.FILE not in audio.views:
        return sample
    if AudioView.WAVEFORM in audio.views:
        raise ValueError(
            "Qwen TTS speaker cell contains both file and waveform audio views."
        )
    payload = audio.views[AudioView.FILE]
    payload_bytes = _audio_file_payload_bytes(payload)

    torchaudio = _torchaudio()
    try:
        waveform, sample_rate = torchaudio.load(
            BytesIO(payload_bytes),
            format="ogg",
            channels_first=True,
        )
    except ImportError as exc:
        raise ImportError(
            "Qwen TTS file audio stores require torchaudio with torchcodec."
        ) from exc
    except Exception as exc:
        raise ValueError("Failed to decode Qwen TTS audio file.") from exc
    views = {
        key: value
        for key, value in audio.views.items()
        if key is not AudioView.FILE
    }
    views[AudioView.WAVEFORM] = (
        torch.as_tensor(waveform, dtype=torch.float32),
        int(sample_rate),
    )
    result = dict(sample)
    result[audio_ref] = AudioItem(views=views, meta=audio.meta)
    return result


def _audio_file_payload_bytes(payload: object) -> bytes:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return bytes(payload)
    if isinstance(payload, (str, PathLike)):
        path = Path(cast(Union[str, PathLike[str]], payload)).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"Qwen TTS speaker cell file view path does not exist: {path}"
            )
        if not path.is_file():
            raise ValueError(
                f"Qwen TTS speaker cell file view path is not a file: {path}"
            )
        return path.read_bytes()
    raise TypeError(
        "Qwen TTS speaker cell file view must contain bytes-like data or a file path."
    )


def _torchaudio() -> Any:
    try:
        import torchaudio
    except ImportError as exc:
        raise ImportError(
            "Qwen TTS file audio stores require torchaudio with torchcodec."
        ) from exc
    return torchaudio


__all__ = [
    "DEFAULT_VARIANT",
    "Tokenizer",
    "SPEAKER_GRID_DEFAULT_VARIANT",
    "SPEAKER_GRID_MANIFEST_NAME",
    "SPEAKER_GRID_SUMMARY_MANIFEST_NAME",
    "SpeakerGridView",
    "copy_speaker_grid_manifest",
    "load_speaker_grid_manifest",
    "speaker_grid",
    "speaker_grid_manifest_path",
    "speaker_grid_resource",
    "speaker_grid_root",
    "speaker_grid_summary_manifest_path",
    "speaker_grid_variant",
]
