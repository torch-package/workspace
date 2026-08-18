"""Provide the upstream UniST paired codec-token resource.

``UniST`` exposes logical split and revision selection while the AnyDataset
preset owns the official distribution and canonical source/target mapping.
Each row contains paired English/Chinese text plus GLM4 and BiCodec token views;
no waveform is inferred. ``load()`` only constructs the lazy dataset, and
source preparation starts on first length, index, or iteration access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "train"
DEFAULT_DATASET_REVISION = "9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f"
_DISTRIBUTION_REPOSITORY = "cmots/UniST"


@dataclass(frozen=True)
class UniST:
    """Immutable UniST logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the lazy canonical dataset from the upstream distribution."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.UNIST,
            split=self.split,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "UniST",
]
