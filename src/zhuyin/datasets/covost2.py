"""Provide a pinned CoVoST 2 speech-to-text translation resource.

``CoVoST2`` fixes the automatically loadable distribution and revision while
the AnyDataset preset owns released directions, upstream configuration aliases,
split validation, and canonical row mapping. ``load()`` only constructs the
lazy dataset; source preparation starts on first length, index, or iteration
access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from anydataset import Lang

if TYPE_CHECKING:
    from anydataset import AnyDataset


DEFAULT_SPLIT = "validation"
DEFAULT_SOURCE_LANG = Lang.ZH
DEFAULT_TARGET_LANG = Lang.EN
DEFAULT_DATASET_REVISION = "17c8c81e331e7a6929118121771a58c7ef7331d8"
_DISTRIBUTION_REPOSITORY = "fixie-ai/covost2"


@dataclass(frozen=True)
class CoVoST2:
    """Immutable CoVoST 2 logical resource."""

    split: str = DEFAULT_SPLIT
    source_lang: Lang | str = DEFAULT_SOURCE_LANG
    target_lang: Lang | str = DEFAULT_TARGET_LANG
    revision: str = DEFAULT_DATASET_REVISION

    def load(self) -> AnyDataset:
        """Construct the pinned lazy canonical dataset."""

        from anydataset import AnyDataset, Preset

        return AnyDataset.preset(
            Preset.COVOST2,
            split=self.split,
            source_lang=self.source_lang,
            target_lang=self.target_lang,
            repository=_DISTRIBUTION_REPOSITORY,
            revision=self.revision,
        )


__all__ = [
    "CoVoST2",
    "DEFAULT_DATASET_REVISION",
    "DEFAULT_SOURCE_LANG",
    "DEFAULT_SPLIT",
    "DEFAULT_TARGET_LANG",
]
