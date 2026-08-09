"""Fudan workspace location defaults.

Fudan defaults live on shared ``/mnt`` storage. Individual servers may keep
independent Python/conda environments, but workspace code and assets should
resolve through mounted roots instead of local home directories.
"""

from __future__ import annotations

from pathlib import Path

from ._types import LocationProfile

LOCATION = "fudan"
STATIC_HOME = Path("/mnt/pami202/zhuyin")
DYNAMIC_HOME = Path("/mnt/pami202/zhuyin/dynamic")
CODE_HOME = DYNAMIC_HOME / "repos"
FILTER_CACHE_ROOTS = (
    STATIC_HOME / "anydataset" / "cache" / "filters",
    Path("/mnt/pami201/zhuyin/anydataset/cache/filters"),
)
MARKER = Path("/mnt")


def profile() -> LocationProfile:
    """Return Fudan workspace roots."""

    return {
        "static_home": STATIC_HOME,
        "dynamic_home": DYNAMIC_HOME,
        "filter_cache_roots": FILTER_CACHE_ROOTS,
    }


def markers() -> tuple[Path, ...]:
    """Return filesystem markers for Fudan auto-detection."""

    return (MARKER,)


__all__ = [
    "DYNAMIC_HOME",
    "CODE_HOME",
    "FILTER_CACHE_ROOTS",
    "LOCATION",
    "MARKER",
    "STATIC_HOME",
    "markers",
    "profile",
]
