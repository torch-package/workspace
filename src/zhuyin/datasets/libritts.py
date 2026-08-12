"""Provide a pinned LibriTTS text-to-speech resource.

``LibriTTS`` fixes the automatically loadable distribution and revision while
the AnyDataset preset owns official split mapping and canonical row mapping.
``load()`` only constructs the lazy dataset; source preparation starts on first
length, index, or iteration access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "dev-clean"
DEFAULT_DATASET_REVISION = "35f26bdafa9883b5524f17931216af78632db8eb"
_DISTRIBUTION_REPOSITORY = "mythicinfinity/libritts"


@dataclass(frozen=True)
class LibriTTS:
    """Immutable LibriTTS logical resource."""

    split: str = DEFAULT_SPLIT
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the pinned lazy canonical dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.LIBRITTS,
            split=self.split,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )


__all__ = [
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SPLIT",
    "LibriTTS",
]
