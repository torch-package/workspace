"""Provide the upstream UniST paired codec-token resource.

``UniST`` exposes logical split and revision selection while the AnyDataset
preset owns the official distribution and canonical source/target mapping.
Each row contains paired English/Chinese text plus GLM4 and BiCodec token views;
no waveform is inferred. ``load()`` only constructs the lazy dataset, and
source preparation starts on first length, index, or iteration access.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ._unist_filter import UNIST_FILTER_REVISION, LazyFilteredView

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "train"
DEFAULT_DATASET_REVISION = "9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f"
_DISTRIBUTION_REPOSITORY = "cmots/UniST"
DEFAULT_FILTER_REVISION = UNIST_FILTER_REVISION


@dataclass(frozen=True)
class UniST:
    """Immutable UniST logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION
    filter_revision: str | None = DEFAULT_FILTER_REVISION

    def __post_init__(self) -> None:
        if not isinstance(self.split, str) or not self.split:
            error = TypeError if not isinstance(self.split, str) else ValueError
            raise error("UniST split must be a non-empty string.")
        if not isinstance(self.revision, str) or not self.revision:
            error = TypeError if not isinstance(self.revision, str) else ValueError
            raise error("UniST revision must be a non-empty string.")
        if self.filter_revision is not None and not isinstance(self.filter_revision, str):
            raise TypeError("UniST filter revision must be a string or None.")
        if self.filter_revision not in (None, DEFAULT_FILTER_REVISION):
            raise ValueError("unsupported UniST filter revision.")

    def load(self) -> AnyDataset:
        """Construct the lazy canonical dataset from the upstream distribution."""

        from anydataset import AnyDataset, Preset
        dataset = AnyDataset.preset(
            Preset.UNIST,
            split=self.split,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )
        if self.filter_revision is None:
            return dataset
        return LazyFilteredView(dataset)

    def raw(self) -> AnyDataset:
        """Load the complete UniST source universe without filtering."""

        return replace(self, filter_revision=None).load()

    def filter(self, revision: str | None) -> UniST:
        """Select the default committed filter or the complete raw universe."""

        if revision is not None and not isinstance(revision, str):
            raise TypeError("UniST filter revision must be a string or None.")
        if revision not in (None, DEFAULT_FILTER_REVISION):
            raise ValueError("unsupported UniST filter revision.")
        return replace(self, filter_revision=revision)



__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_FILTER_REVISION",
    "DEFAULT_SPLIT",
    "UniST",
]
