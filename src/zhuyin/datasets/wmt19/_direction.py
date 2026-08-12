"""Canonical branch, language, and role mapping for WMT19 translations."""

from __future__ import annotations

from dataclasses import dataclass

from anydataset import Lang
from anydataset.types import Role


@dataclass(frozen=True)
class Direction:
    """One persisted translation branch and its canonical role mapping."""

    branch_id: str
    source_language: Lang
    target_language: Lang
    source_role: Role
    target_role: Role


DIRECTIONS = (
    Direction("zh-en", Lang.ZH, Lang.EN, Role.SOURCE, Role.TARGET),
    Direction("en-zh", Lang.EN, Lang.ZH, Role.TARGET, Role.SOURCE),
)


def branch(value: str) -> Direction:
    """Return the direction persisted under ``value``."""

    for direction in DIRECTIONS:
        if direction.branch_id == value:
            return direction
    raise ValueError(f"unsupported WMT19 translation branch: {value!r}.")


def language(value: Lang | str) -> Direction:
    """Return the direction that generates ``value`` as its target language."""

    target = Lang(value)
    for direction in DIRECTIONS:
        if direction.target_language is target:
            return direction
    raise ValueError("WMT19 machine translation only contains generated en and zh.")


def pair(source: Lang | str, target: Lang | str) -> Direction:
    """Return the direction for one declared source/target language pair."""

    source_language = Lang(source)
    target_language = Lang(target)
    for direction in DIRECTIONS:
        if (
            direction.source_language is source_language
            and direction.target_language is target_language
        ):
            return direction
    raise ValueError("WMT19 machine translation directions must be zh->en or en->zh.")


__all__ = ["DIRECTIONS", "Direction", "branch", "language", "pair"]
