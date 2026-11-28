"""Declare the centralized ASR corpus family.

``CentralizedASR`` names one monolingual ASR corpus tree (``dataset``, for
example ``en_ted`` or ``en_yodas_granary``): DEFAULT-role speech with its
transcript, opened as a map-style dataset (``style="map"``) or read through the
LongCat token view that ASR/TTS training consumes. ``root`` overrides the
source tree root for isolated production.

The corpus trees and their tokenized stores existed only in a checkout that is
no longer available. This module keeps the resource and its parameter
contract; ``load()`` and ``tokenize()`` fail explicitly until a corpus is
re-sourced.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import NoReturn

DEFAULT_STYLE = "map"
STYLES: frozenset[str] = frozenset({"map"})
_UNAVAILABLE = (
    "Centralized ASR corpus trees and token stores are not available in this "
    "workspace checkout; re-source the corpus before opening it."
)


@dataclass(frozen=True)
class CentralizedASR:
    """Immutable logical resource for one centralized ASR corpus tree."""

    dataset: str
    root: str | PathLike[str] | None = None
    style: str = DEFAULT_STYLE

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("CentralizedASR dataset must be a non-empty string.")
        if self.style not in STYLES:
            expected = ", ".join(sorted(STYLES))
            raise ValueError(f"CentralizedASR style must be one of: {expected}.")
        if self.root is not None and not isinstance(self.root, (str, PathLike)):
            raise TypeError("CentralizedASR root must be a filesystem path.")

    def load(self) -> NoReturn:
        """Fail explicitly: no corpus source can be bound from this checkout."""

        raise RuntimeError(_UNAVAILABLE)

    def tokenize(
        self,
        tokenizer: str,
        *,
        root: str | PathLike[str] | None = None,
    ) -> NoReturn:
        """Fail explicitly: no corpus token store can be bound from this checkout."""

        raise RuntimeError(_UNAVAILABLE)


__all__ = ["DEFAULT_STYLE", "STYLES", "CentralizedASR"]
