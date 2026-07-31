"""Standard WMT19 TTS store root and dataset factory."""

from __future__ import annotations

from pathlib import Path
from typing import cast

from anydataset.dataset import AnyDataset

from zhuyin.datasets.wmt19_tts import dataset_root, wmt19_tts, wmt19_tts_text


class StoreFactory:
    """Picklable factory for one standard WMT19 TTS store split."""

    __slots__ = ("root", "split", "text_only")

    def __init__(self, root: Path | None, split: str, *, text_only: bool = False) -> None:
        self.root = root
        self.split = split
        self.text_only = text_only

    def __call__(self) -> AnyDataset:
        loader = wmt19_tts_text if self.text_only else wmt19_tts
        if self.root is None:
            return cast(AnyDataset, loader(split=self.split, filter=None))
        return cast(AnyDataset, loader(root=self.root, split=self.split, filter=None))


def resolve_root(root: Path | None) -> Path:
    """Resolve a standard WMT19 TTS root for a script invocation."""

    return dataset_root(root).resolve()


__all__ = ["StoreFactory", "resolve_root"]
