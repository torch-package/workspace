"""Provide the pinned UniST codec-token speech-translation resource.

``UniST`` delegates physical loading and canonical row parsing to the
AnyDataset ``UniST`` preset.  ``load()`` returns a lazy map-style dataset with
paired source/target text and GLM4/BiCodec audio-token views; it does not
decode waveforms or materialize a second workspace-owned store.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "train"
DEFAULT_DATASET_REVISION = "9bf56fcbe6ab930e94b95152a42a0bfb994ebe8f"


@dataclass(frozen=True)
class UniST:
    """Immutable UniST logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the lazy canonical AnyDataset UniST source."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.UNIST,
            split=self.split,
            revision=self.revision,
        )


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "UniST",
]
