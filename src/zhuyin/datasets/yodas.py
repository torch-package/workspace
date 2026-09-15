"""Provide the pinned upstream YODAS broad-speech resource.

``YODAS`` fixes the public distribution revision while AnyDataset owns Hub
archive discovery, physical WebDataset selection, and canonical audio rows.
``catalog()`` is metadata-only; ``load()`` constructs the lazy waveform
dataset and may download selected archives only when it is consumed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from anydataset import AnyDataset
    from anydataset.presets import YODASCatalog


DEFAULT_REVISION = "52c5a1b9730a136bfd7c4513d4962c70d4e50530"
DEFAULT_SPLIT = "train"

Caption = Literal["all", "manual", "automatic"]
Subset = str | tuple[str, ...]


@dataclass(frozen=True)
class YODAS:
    """Immutable YODAS logical resource pinned to one Hub snapshot."""

    split: str = DEFAULT_SPLIT
    languages: tuple[str, ...] = ()
    subset: Subset = "all"
    caption: Caption = "all"
    revision: str = DEFAULT_REVISION

    def load(self) -> AnyDataset:
        """Construct the lazy canonical audio-only dataset."""

        from anydataset.presets import YODAS as YODASPreset

        return YODASPreset(
            split=self.split,
            languages=self.languages or None,
            subset=self.subset,
            caption=self.caption,
            revision=self.revision,
        )

    def catalog(self) -> YODASCatalog:
        """Resolve the selected archive catalog without downloading audio."""

        from anydataset.presets import YODAS as YODASPreset

        return YODASPreset.catalog(
            languages=self.languages or None,
            subset=self.subset,
            caption=self.caption,
            revision=self.revision,
        )


__all__ = ["DEFAULT_REVISION", "DEFAULT_SPLIT", "YODAS"]
