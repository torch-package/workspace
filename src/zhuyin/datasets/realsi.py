"""Declare the RealSI en<->zh speech-to-speech evaluation resource.

``RealSI`` is a test-only evaluation set. Each direction (``en2zh`` or
``zh2en``) is read as a LongCat token view over the SOURCE speech with the
transcript and the translation kept as text, so downstream S2TT task
factories validate direction and split against this resource.

The source tree and its materialized token stores existed only in a checkout
that is no longer available. This module keeps the logical resource and its
contract; ``tokenize()`` fails explicitly until the evaluation set is
re-sourced and materialized.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from typing import NoReturn

from anydataset.types import Lang

DEFAULT_SPLIT = "test"
DIRECTIONS: Mapping[str, tuple[Lang, Lang]] = {
    "en2zh": (Lang.EN, Lang.ZH),
    "zh2en": (Lang.ZH, Lang.EN),
}
_UNAVAILABLE = (
    "RealSI source and token stores are not available in this workspace "
    "checkout; re-source the evaluation set before opening a view."
)


@dataclass(frozen=True)
class RealSI:
    """Immutable RealSI evaluation resource for one translation direction."""

    direction: str

    def __post_init__(self) -> None:
        if not isinstance(self.direction, str) or self.direction not in DIRECTIONS:
            expected = ", ".join(sorted(DIRECTIONS))
            raise ValueError(f"RealSI direction must be one of: {expected}.")

    @property
    def split(self) -> str:
        """Return the only split the evaluation set materializes."""

        return DEFAULT_SPLIT

    @property
    def source_lang(self) -> Lang:
        """Return the language of the SOURCE speech."""

        return DIRECTIONS[self.direction][0]

    @property
    def target_lang(self) -> Lang:
        """Return the language of the TARGET translation."""

        return DIRECTIONS[self.direction][1]

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> NoReturn:
        """Fail explicitly: no RealSI source can be bound from this checkout."""

        raise RuntimeError(_UNAVAILABLE)


__all__ = ["DIRECTIONS", "DEFAULT_SPLIT", "RealSI"]
