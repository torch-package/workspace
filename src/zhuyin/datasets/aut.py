"""Load prepared Qwen2.5-Omni audio-tower targets for WMT19 TTS.

`prepared_aut()` returns a map-style dataset whose samples contain a 16 kHz
mono ``[1, time]`` waveform and its aligned, offline Qwen2.5-Omni audio
features. The loader accepts only the pinned teacher, Transformers runtime,
feature layout and timing schema defined by this module. It reads an immutable
prepared store and does not run the teacher, resample audio or recover omitted
text metadata.

An explicit ``root`` is the ``prepared_aut/wmt19_tts`` dataset root. Without
one, the root is resolved below ``zhuyin.env.datasets_home()``. ``store_path()``
resolves the exact revision/split directory without opening any artifact.
"""

from __future__ import annotations

import re
from os import PathLike
from pathlib import Path
from typing import TypedDict

from torch import Tensor
from torch.utils.data import Dataset

from zhuyin.env import datasets_home

CHECKPOINT = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_REVISION = "ae9e1690543ffd5c0221dc27f79834d0294cba00"
TRANSFORMERS_VERSION = "5.14.1"
FEATURE_DIM = 3584
SAMPLE_RATE = 16_000
_MODEL_DIR = "qwen2_5-omni-7b"
_REVISION = re.compile(r"[0-9a-f]{40}")


class Sample(TypedDict):
    """One validated waveform and aligned Qwen2.5-Omni AuT target."""

    sample_id: str
    audio_sha256: str
    waveform: Tensor
    waveform_length: Tensor
    sample_rate: int
    aut_features: Tensor
    aut_feature_mask: Tensor
    audio_placeholders: Tensor


def prepared_aut(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    revision: str = DEFAULT_REVISION,
) -> Dataset[Sample]:
    """Load one split of the pinned WMT19 TTS prepared AuT store."""

    from zhuyin.datasets._aut_store import PreparedAuTStore

    return PreparedAuTStore(root=root, split=split, revision=revision)


def store_path(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    revision: str = DEFAULT_REVISION,
) -> Path:
    """Resolve the exact prepared AuT split store without opening it."""

    _component(split, "split")
    _component(revision, "revision")
    dataset_root = (
        Path(root).expanduser()
        if root is not None
        else datasets_home() / "prepared_aut" / "wmt19_tts"
    )
    return dataset_root / _MODEL_DIR / revision / split


def _component(value: str, label: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{label} must be a string")
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError(f"{label} must be one non-empty path component")
    if label == "revision" and _REVISION.fullmatch(value) is None:
        raise ValueError("revision must be a 40-character lowercase hexadecimal commit hash")


__all__ = [
    "CHECKPOINT",
    "DEFAULT_REVISION",
    "FEATURE_DIM",
    "SAMPLE_RATE",
    "TRANSFORMERS_VERSION",
    "Sample",
    "prepared_aut",
    "store_path",
]
