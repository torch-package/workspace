"""Provide the original Emilia speech resource without the YODAS edition.

``Emilia`` delegates physical loading, Hugging Face caching, and canonical
audio/text row parsing to the AnyDataset preset.  The workspace entrance keeps
split, language, edition, and revision independent, defaults to the original
``Emilia`` edition, and always uses the supported map-style loading mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anydataset import AnyDataset, Lang


DEFAULT_SPLIT = "train"
DEFAULT_SUBSET = "emilia"
_DISTRIBUTION_REPOSITORY = "amphion/Emilia-Dataset"


@dataclass(frozen=True)
class Emilia:
    """Immutable original Emilia resource."""

    split: str = DEFAULT_SPLIT
    language: Lang | str | None = None
    subset: str = DEFAULT_SUBSET
    revision: str | None = None

    def load(self) -> AnyDataset:
        """Construct the lazy canonical Emilia dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.EMILIA,
            split=self.split,
            language=self.language,
            subset=self.subset,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
            streaming=False,
        )


__all__ = [
    "DEFAULT_SPLIT",
    "DEFAULT_SUBSET",
    "Emilia",
]
