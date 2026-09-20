"""Shared contracts for the workspace location and asset registry."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

ASSET_PARENTS = ("static", "dynamic")

# A declared call parameter: a fixed value, or ``None`` when the caller supplies it.
AssetParameter = str | int | float | bool | None


class LocationProfile(TypedDict):
    """Physical workspace roots for one location."""

    static_home: Path
    dynamic_home: Path
    code_home: Path
    filter_cache_roots: tuple[Path, ...]


class AssetDeclaration(TypedDict, total=False):
    """One logical asset's physical declaration.

    ``parent`` names the workspace home the asset hangs under and ``relative``
    is the path below it (absolute when a location keeps the asset elsewhere);
    both are required unless ``locations`` restricts the asset to locations that
    supply them. ``format`` optionally names the storage variant a location
    keeps, and ``locations`` marks an asset that only exists on some machines.

    ``entrance`` optionally names the workspace entrance that produces or reads
    this asset (a dotted method name); ``parameters`` records that entrance's
    call parameters, keyed by parameter name, with the fixed value used for this
    asset or ``None`` when the caller must supply it.
    """

    parent: str
    relative: str
    format: str | None
    locations: tuple[str, ...]
    entrance: str
    parameters: Mapping[str, AssetParameter]


class ResolvedAsset(TypedDict):
    """One logical asset resolved for a location.

    ``parent`` and ``relative`` are guaranteed present, so consumers never
    re-check the declaration's optional fields.
    """

    parent: str
    relative: str
    format: str | None
    locations: tuple[str, ...] | None
    entrance: str | None
    parameters: Mapping[str, AssetParameter] | None


__all__ = [
    "ASSET_PARENTS",
    "AssetDeclaration",
    "AssetParameter",
    "LocationProfile",
    "ResolvedAsset",
]
