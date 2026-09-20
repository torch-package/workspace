"""Provide the published UniST paired codec-token resource."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from anydataset.dataset import MapStyleABC

if TYPE_CHECKING:
    from anydataset import AnyDataset

    from .unist_reconstruction import UniSTDecodedWaveform


DEFAULT_SPLIT = "train"
DEFAULT_DATASET_REVISION = "9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f"
_DISTRIBUTION_REPOSITORY = "cmots/UniST"
_SPLITS = frozenset({"train", "validation", "test"})


@dataclass(frozen=True)
class UniST:
    """Immutable UniST logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or not self.split:
            error = TypeError if not isinstance(self.split, str) else ValueError
            raise error("UniST split must be a non-empty string.")
        if self.split not in _SPLITS:
            raise ValueError("UniST split must be one of: test, train, validation.")
        if not isinstance(self.revision, str) or not self.revision:
            error = TypeError if not isinstance(self.revision, str) else ValueError
            raise error("UniST revision must be a non-empty string.")
        if self.revision.strip() != self.revision:
            raise ValueError("UniST revision must be a non-empty string.")

    def load(self) -> MapStyleABC:
        """Open the complete published all-fields-nonempty selection."""

        from ._unist_filter import open_published

        return open_published(split=self.split, revision=self.revision)

    def decode_bicodec(
        self,
        *,
        root: str | PathLike[str] | None = None,
    ) -> UniSTDecodedWaveform:
        """Derive an independently materialized waveform view from BiCodec."""

        from .unist_reconstruction import UniSTDecodedWaveform

        return UniSTDecodedWaveform(self, None if root is None else Path(root).expanduser())


def _dataset(*, split: str, revision: str, parsed: bool) -> AnyDataset:
    """Construct one physical UniST universe for readers or filter producers."""

    from anydataset import AnyDataset, Preset

    preset = AnyDataset.preset(
        Preset.UNIST,
        split=split,
        repository=_DISTRIBUTION_REPOSITORY,
        revision=revision,
    )
    parse_fn = preset.parse_fn if parsed else None
    return AnyDataset(preset.spec, parse_fn=parse_fn)


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "UniST",
]
