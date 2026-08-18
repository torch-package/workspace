"""Provide the upstream Emilia multilingual speech resource.

``Emilia`` exposes logical split, language, edition, and revision selection
while the AnyDataset preset owns the official distribution, WebDataset shard
mapping, and canonical audio/text row mapping. ``load()`` only constructs the
lazy dataset; source preparation starts on first length, index, or iteration
access and may require Hugging Face access to the gated upstream repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anydataset import AnyDataset, Lang


DEFAULT_SPLIT = "train"
DEFAULT_SUBSET = "all"
_DISTRIBUTION_REPOSITORY = "amphion/Emilia-Dataset"


@dataclass(frozen=True)
class Emilia:
    """Immutable Emilia logical resource."""

    split: str = DEFAULT_SPLIT
    language: Lang | str | None = None
    subset: str = DEFAULT_SUBSET
    revision: str | None = None

    def load(self) -> AnyDataset:
        """Construct the lazy canonical dataset from the official distribution."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.EMILIA,
            split=self.split,
            language=self.language,
            subset=self.subset,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )


__all__ = [
    "DEFAULT_SPLIT",
    "DEFAULT_SUBSET",
    "Emilia",
]
