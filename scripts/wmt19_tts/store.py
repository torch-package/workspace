"""Standard WMT19 TTS store root and dataset factory."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Union, cast

from anydataset.dataset import AnyDataset
from anydataset.filter import FilterPredicate

from zhuyin.datasets.wmt19._wmt19_tts_store import dataset_root, text, waveform

_FilterStep = Union[str, FilterPredicate]
Filter = Union[_FilterStep, Sequence[_FilterStep], None]


class StoreFactory:
    """Picklable factory for one standard WMT19 TTS store split."""

    __slots__ = ("root", "split", "text_only", "filter")

    def __init__(
        self,
        root: Path | None,
        split: str,
        *,
        text_only: bool = False,
        filter: Filter = None,
    ) -> None:
        self.root = root
        self.split = split
        self.text_only = text_only
        self.filter = filter

    def __call__(self) -> AnyDataset:
        loader = text if self.text_only else waveform
        if self.root is None:
            view = loader(split=self.split)
        else:
            view = loader(root=self.root, split=self.split)
        return cast(AnyDataset, view.filter(self.filter).load())


def resolve_root(root: Path | None) -> Path:
    """Resolve a standard WMT19 TTS root for a script invocation."""

    return dataset_root(root).resolve()


__all__ = ["StoreFactory", "resolve_root"]
