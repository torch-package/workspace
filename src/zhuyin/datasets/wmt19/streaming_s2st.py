"""Load published bidirectional S2ST synthesis stores derived from WMT19 seeds.

The resource is separate from :mod:`zhuyin.datasets.wmt19.moss_tts`: every
accepted WMT19 pair is expanded upstream into two translation seeds, and each
published waveform or codec store therefore contains one sample per direction.
This loader never applies the original WMT19 TTS selections and never expands
samples again.  Explicit roots use the standard ``base/`` plus codec-sibling
layout; the default root lives under the workspace datasets home.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from anydataset.dataset import MapStyleABC

from zhuyin.env import datasets_home

from . import moss_tts

STREAMING_S2ST = "streaming_s2st"
Codec = moss_tts.Codec
StableQuantizer = moss_tts.StableQuantizer
DEFAULT_STABLE_QUANTIZER = moss_tts.DEFAULT_STABLE_QUANTIZER


@dataclass(frozen=True)
class View:
    """Deferred view over one immutable streaming-S2ST store snapshot."""

    _view: moss_tts.View

    def load(self) -> MapStyleABC:
        """Open the complete published view without a WMT19 selection."""

        return self._view.filter(None).load()


def waveform(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select the synthesized source/target waveform view."""

    return View(moss_tts.waveform(root=dataset_root(root), split=split))


def codec(
    codec: Codec | str = Codec.LONGCAT,
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
) -> View:
    """Select one synthesized source/target codec view."""

    return View(moss_tts.codec(codec, root=dataset_root(root), split=split))


def stable(
    *,
    root: str | PathLike[str] | None = None,
    split: str = "train",
    quantizer: StableQuantizer | str = DEFAULT_STABLE_QUANTIZER,
) -> View:
    """Select one posthoc-quantized Stable Codec view."""

    return View(
        moss_tts.stable(
            root=dataset_root(root),
            split=split,
            quantizer=quantizer,
        )
    )


def dataset_root(root: str | PathLike[str] | None = None) -> Path:
    """Resolve the standard streaming-S2ST snapshot root."""

    if root is not None:
        return Path(root).expanduser()
    return datasets_home() / STREAMING_S2ST


__all__ = [
    "Codec",
    "DEFAULT_STABLE_QUANTIZER",
    "STREAMING_S2ST",
    "StableQuantizer",
    "View",
    "codec",
    "dataset_root",
    "stable",
    "waveform",
]
