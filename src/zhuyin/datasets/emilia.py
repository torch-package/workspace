"""Provide the original Emilia speech resource without the YODAS edition.

``Emilia`` delegates physical loading, Hugging Face caching, and canonical
audio/text row parsing to the AnyDataset preset.  The workspace entrance fixes
the original ``Emilia`` edition, defaults to English and Chinese, and always
uses the supported map-style loading mode; it does not expose the YODAS
edition or streaming as public options.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from anydataset import Lang

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "train"
DEFAULT_LANGUAGES = (Lang.EN, Lang.ZH)
_DISTRIBUTION_REPOSITORY = "amphion/Emilia-Dataset"


@dataclass(frozen=True)
class Emilia:
    """Immutable original Emilia resource."""

    split: str = DEFAULT_SPLIT
    languages: tuple[Lang | str, ...] = DEFAULT_LANGUAGES
    revision: str | None = None

    def load(self) -> AnyDataset:
        """Construct the lazy canonical English/Chinese Emilia dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.EMILIA,
            split=self.split,
            languages=self.languages,
            subset="emilia",
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
            streaming=False,
        )


__all__ = [
    "DEFAULT_LANGUAGES",
    "DEFAULT_SPLIT",
    "Emilia",
]
