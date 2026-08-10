"""Shared enum helpers with stable workspace value semantics."""

from __future__ import annotations

from enum import Enum


class StrEnum(str, Enum):  # noqa: UP042
    """String enum whose automatic values are lower-case member names."""

    @staticmethod
    def _generate_next_value_(
        name: str,
        start: int,
        count: int,
        last_values: list[object],
    ) -> str:
        return name.lower()

    def __str__(self) -> str:
        return self.value
