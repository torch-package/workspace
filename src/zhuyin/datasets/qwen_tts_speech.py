"""Load waveform and codec views of prepared Qwen TTS speaker grids."""

from __future__ import annotations

import os
from enum import auto
from os import PathLike
from pathlib import Path

from anydataset import AnyDataset, Source, Spec
from anydataset.dataset import SpeakerAudioGrid, TextRef
from anydataset.types import Modality, Role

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


def qwen_tts_speaker_grid(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
) -> SpeakerAudioGrid:
    """Load the waveform view of one prepared Qwen TTS speaker grid."""

    return _grid(
        root=_root(root, env=QWEN_TTS_GRID_ROOT_ENV, suffix=""),
        split=split,
        text_ref=text_ref,
        audio_ref=audio_ref,
    )


def qwen_tts_speaker_codec_grid(
    *,
    codec: QwenCodec | str,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    text_ref: TextRef = (Role.DEFAULT, Modality.TEXT),
    audio_ref: tuple[Role, Modality] = (Role.DEFAULT, Modality.AUDIO),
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
    )


def _grid(
    *,
    root: str | PathLike[str],
    split: str,
    text_ref: TextRef,
    audio_ref: tuple[Role, Modality],
) -> SpeakerAudioGrid:
    store_root = Path(root).expanduser()
    speaker_ids, row_specs = load_role_speaker_grid(store_root)
    dataset = AnyDataset(
        Spec(
            source=Source.STORE,
            path=str(store_root),
            split=split,
        )
    )
    return SpeakerAudioGrid(
        dataset,
        speaker_ids,
        text_ref=text_ref,
        audio_ref=audio_ref,
        row_specs=row_specs,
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
