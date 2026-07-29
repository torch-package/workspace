"""Load waveform and codec views of prepared Qwen TTS speaker grids."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from enum import auto
from os import PathLike
from pathlib import Path
from typing import Protocol

from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import MapStyleABC, SpeakerAudioGrid, SpeakerAudioRow, TextRef
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta

from zhuyin._compat import StrEnum
from zhuyin.datasets._qwen_tts_grid import load_role_speaker_grid
from zhuyin.env import dynamic_home

QWEN_TTS_GRID_ROOT_ENV = "WMT19_QWEN_TTS_ROLE_SPEAKER_ROOT"
_CODEC_ROOT_ENVS = {
    "bicodec": "WMT19_QWEN_TTS_ROLE_SPEAKER_BICODEC_ROOT",
    "longcat": "WMT19_QWEN_TTS_ROLE_SPEAKER_LONGCAT_ROOT",
}


class QwenCodec(StrEnum):
    """Codec view stored over a Qwen TTS speaker grid."""

    BICODEC = auto()
    LONGCAT = auto()


class _Cells(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


def qwen_tts_speaker_grid(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
) -> SpeakerAudioGrid:
    """Load the waveform view of one prepared Qwen TTS speaker grid."""

    return _grid(
        root=_root(root, env=QWEN_TTS_GRID_ROOT_ENV, suffix=""),
        split=split,
        text_ref=text_ref,
        audio_ref=audio_ref,
        source_lang=Lang(source_lang),
        target_lang=Lang(target_lang),
    )


def qwen_tts_speaker_codec_grid(
    *,
    codec: QwenCodec | str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
) -> SpeakerAudioGrid:
    """Load one codec view with the same text-by-speaker grid contract."""

    resolved = QwenCodec(codec)
    return _grid(
        root=_root(
            root,
            env=_CODEC_ROOT_ENVS[resolved.value],
            suffix=f"_{resolved.value}",
        ),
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
    speaker_ids, row_specs = load_role_speaker_grid(store_root)
    dataset = _LanguageCells(
        AnyDataset(
            Spec(
                source=Source.STORE,
                path=str(store_root),
                split=split,
            )
        ),
        row_specs=row_specs,
        speaker_count=len(speaker_ids),
        text_ref=text_ref,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    return SpeakerAudioGrid(
        dataset,
        speaker_ids,
        text_ref=text_ref,
        audio_ref=audio_ref,
        row_specs=row_specs,
    )


class _LanguageCells(MapStyleABC):
    def __init__(
        self,
        dataset: _Cells,
        *,
        row_specs: tuple[SpeakerAudioRow, ...],
        speaker_count: int,
        text_ref: TextRef,
        source_lang: Lang,
        target_lang: Lang,
    ) -> None:
        self.dataset = dataset
        self.row_specs = row_specs
        self.speaker_count = speaker_count
        self.text_ref = text_ref
        self.languages = {
            Role.SOURCE: source_lang,
            Role.TARGET: target_lang,
        }

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        sample = self.dataset[index]
        role = self.row_specs[index // self.speaker_count].role
        language = self.languages.get(role)
        if language is None:
            return sample
        text = sample.get(self.text_ref)
        if not isinstance(text, TextItem):
            raise TypeError(
                f"Qwen TTS speaker cell {index} must contain text at {self.text_ref!r}."
            )
        existing = text.meta.get(TextMeta.LANG)
        if existing is not None and existing is not language:
            raise ValueError(
                f"Qwen TTS speaker cell {index} language {existing!r} conflicts "
                f"with manifest role {role.value!r}."
            )
        if existing is language:
            return sample
        result = dict(sample)
        result[self.text_ref] = TextItem(
            views=text.views,
            meta={**text.meta, TextMeta.LANG: language},
        )
        return result

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        if isinstance(self.dataset, MapStyleABC):
            yield from self.dataset._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        yield from super()._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )


def _root(
    root: str | PathLike[str] | None,
    *,
    env: str,
    suffix: str,
) -> Path:
    if root is not None:
        return Path(root).expanduser()
    value = os.environ.get(env)
    if value is not None:
        if not value:
            raise ValueError(f"{env} must not be empty.")
        return Path(value).expanduser()
    return (
        dynamic_home()
        / "datasets"
        / f"wmt19_qwen_tts_role_speaker{suffix}"
        / "train_0_1000"
    )
__all__ = [
    "QwenCodec",
    "QWEN_TTS_GRID_ROOT_ENV",
    "qwen_tts_speaker_codec_grid",
    "qwen_tts_speaker_grid",
]
