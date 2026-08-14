"""US workspace location defaults and dataset sources."""

from __future__ import annotations

from pathlib import Path

from ._types import LocationProfile

LOCATION = "us"
STATIC_HOME = Path("/zoomai/video/yin.zhu")
DYNAMIC_HOME = Path("/share5_video/users/yin.zhu")
FILTER_CACHE_ROOTS = (STATIC_HOME / "anydataset" / "cache" / "filters",)
MARKER = Path("/share5_video")


def profile() -> LocationProfile:
    """Return US workspace roots."""

    return {
        "static_home": STATIC_HOME,
        "dynamic_home": DYNAMIC_HOME,
        "filter_cache_roots": FILTER_CACHE_ROOTS,
    }


def markers() -> tuple[Path, ...]:
    """Return filesystem markers for US auto-detection."""

    return (MARKER,)


__all__ = [
    "DYNAMIC_HOME",
    "FILTER_CACHE_ROOTS",
    "LOCATION",
    "MARKER",
    "STATIC_HOME",
    "markers",
    "profile",
]
