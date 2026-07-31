"""Load waveform and codec views of prepared Qwen TTS speaker grids."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import auto
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Any, Protocol

import torch
from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import MapStyleABC
from anydataset.dataset.speaker import (
    SpeakerAudioGrid,
    SpeakerAudioRow,
    TextRef,
)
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
from zhuyin.datasets._qwen_tts_grid import load_speaker_grid_manifest
from zhuyin.env import datasets_home

SPEAKER_GRID_ROOT_ENV = "WMT19_QWEN_TTS_SPEAKER_GRID_ROOT"
DEFAULT_VARIANT = "train_0_10000"
_DATASETS_HOME_ENV = "WMT19_QWEN_TTS_DATASETS_HOME"
_CODEC_ROOT_ENVS = {
    "bicodec": "WMT19_QWEN_TTS_SPEAKER_GRID_BICODEC_ROOT",
    "longcat": "WMT19_QWEN_TTS_SPEAKER_GRID_LONGCAT_ROOT",
}


class Codec(StrEnum):
    """Codec view stored over a Qwen TTS speaker grid."""

    BICODEC = auto()
    LONGCAT = auto()


class _Cells(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


@dataclass(frozen=True)
class SpeakerGridView:
    """Deferred Qwen TTS speaker-grid view.

    The view captures path, codec and language options. Call load() to open the
    physical store. Qwen grid filtering is intentionally not mapped to WMT19
    source filtering; source selection belongs to the materialization workflow.
    """

    root: str | PathLike[str] | None
    codec: Codec | None
    split: str
    text_ref: TextRef
    audio_ref: tuple[Role, Modality]
    source_lang: Lang
    target_lang: Lang

    def filter(self, value: object) -> SpeakerGridView:
        """Return an unfiltered grid view or reject undefined grid filters."""

        if value is None:
            return self
        raise NotImplementedError(
            "Qwen TTS speaker-grid filters are not defined yet. "
            "Use source_filter in the materialization workflow for WMT19 "
            "source selection; add a grid-level selection artifact before "
            "filtering generated grid cells."
        )

    def load(self) -> SpeakerAudioGrid:
        """Open the selected waveform or codec speaker grid."""

        return _grid(
            root=_root_for_codec(self.root, self.codec),
            split=self.split,
            text_ref=self.text_ref,
            audio_ref=self.audio_ref,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
        )


def speaker_grid(
    *,
    root: str | PathLike[str] | None = None,
    codec: Codec | str | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
    source_lang: Lang | str = Lang.ZH,
    target_lang: Lang | str = Lang.EN,
) -> SpeakerGridView:
    """Select one prepared Qwen TTS speaker grid.

    codec=None selects the waveform store. Passing "longcat" or "bicodec"
    selects the corresponding codec-view sibling store while preserving the same
    text × speaker grid contract. Call .load() to open the selected store.
    """

    return SpeakerGridView(
        root=root,
        codec=None if codec is None else Codec(codec),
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
        audio_ref=audio_ref,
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
        audio_ref: tuple[Role, Modality],
        source_lang: Lang,
        target_lang: Lang,
    ) -> None:
        self.dataset = dataset
        self.row_specs = row_specs
        self.speaker_count = speaker_count
        self.text_ref = text_ref
        self.audio_ref = audio_ref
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
        sample = _decode_audio_file(self.dataset[index], self.audio_ref, index=index)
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
        _datasets_root()
        / f"wmt19_qwen_tts_speaker_grid{suffix}"
        / DEFAULT_VARIANT
    )


def _root_for_codec(
    root: str | PathLike[str] | None,
    codec: Codec | str | None,
) -> Path:
    if codec is None:
        return _root(root, env=SPEAKER_GRID_ROOT_ENV, suffix="")
    resolved = Codec(codec)
    return _root(
        root,
        env=_CODEC_ROOT_ENVS[resolved.value],
        suffix=f"_{resolved.value}",
    )


def _datasets_root() -> Path:
    value = os.environ.get(_DATASETS_HOME_ENV)
    if value is None:
        return datasets_home()
    if not value:
        raise ValueError(f"{_DATASETS_HOME_ENV} must not be empty.")
    return Path(value).expanduser()


def _decode_audio_file(
    sample: Sample,
    audio_ref: tuple[Role, Modality],
    *,
    index: int,
) -> Sample:
    audio = sample.get(audio_ref)
    if not isinstance(audio, AudioItem) or AudioView.FILE not in audio.views:
        return sample
    if AudioView.WAVEFORM in audio.views:
        raise ValueError(
            f"Qwen TTS speaker cell {index} contains both file and waveform audio views."
        )
    payload = audio.views[AudioView.FILE]
    if not isinstance(payload, bytes):
        raise TypeError(f"Qwen TTS speaker cell {index} file view must contain bytes.")

    torchaudio = _torchaudio()
    try:
        waveform, sample_rate = torchaudio.load(
            BytesIO(payload),
            format="ogg",
            channels_first=True,
        )
    except ImportError as exc:
        raise ImportError(
            "Qwen TTS file audio stores require torchaudio with torchcodec."
        ) from exc
    except Exception as exc:
        raise ValueError(f"Failed to decode Qwen TTS audio file at cell {index}.") from exc
    views = {key: value for key, value in audio.views.items() if key is not AudioView.FILE}
    views[AudioView.WAVEFORM] = (torch.as_tensor(waveform, dtype=torch.float32), int(sample_rate))
    result = dict(sample)
    result[audio_ref] = AudioItem(views=views, meta=audio.meta)
    return result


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
    "Codec",
    "SPEAKER_GRID_ROOT_ENV",
    "SpeakerGridView",
    "speaker_grid",
]
