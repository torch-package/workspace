"""Workspace location and logical-asset configuration registry.

Physical roots live in YAML beside this module: one document per location
carrying the top-level homes, the detection marker and optional per-location
asset overrides, plus ``assets.yaml`` declaring every logical asset once as
``parent`` + ``relative``. This registry is the only reader, so each location
maintains only what actually differs and callers never restate physical paths.

Path fields expand the ``{static}``, ``{dynamic}`` and ``{code}`` placeholders.
An asset ``relative`` may also be absolute, which is how one location can keep
a logical asset outside both homes without renaming the asset.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from zhuyin._locations._types import AssetParameter

from ._types import (
    ASSET_PARENTS,
    AssetDeclaration,
    LocationProfile,
    ResolvedAsset,
)

DEFAULT_LOCATION = "local"
DETECTION_PRIORITY = ("hz", "fudan", "local")

_NAMES = ("fudan", "hz", "local")
_DIRECTORY = Path(__file__).parent
_ASSETS_DOCUMENT = "assets.yaml"
_LOCATION_FIELDS = frozenset(
    {
        "location",
        "marker",
        "static",
        "dynamic",
        "code",
        "colddata",
        "filter_cache_roots",
        "assets",
    }
)
_ASSET_FIELDS = frozenset({"parent", "relative", "format", "locations", "entrance", "parameters"})
_ENTRANCE = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+$")
_PARAMETER = re.compile(r"^[A-Za-z_]\w*$")


def names() -> tuple[str, ...]:
    """Return known location names in registry order."""

    return _NAMES


def profile(name: str) -> LocationProfile:
    """Return one location profile, raising if that profile is not implemented."""

    source = f"{name}.yaml"
    document = _document(name)
    static = _text(document, "static", source)
    dynamic = _text(document, "dynamic", source)
    if static is None or dynamic is None:
        raise NotImplementedError(
            f"{name} location defaults are not implemented; set STATIC_HOME and "
            f"DYNAMIC_HOME explicitly or declare static and dynamic in {source}."
        )
    homes = {"static": _path(static, source), "dynamic": _path(dynamic, source)}
    code = _text(document, "code", source)
    return LocationProfile(
        static_home=homes["static"],
        dynamic_home=homes["dynamic"],
        code_home=(homes["dynamic"] / "repos" if code is None else _expand(code, homes, source)),
        filter_cache_roots=tuple(
            _expand(entry, homes, source)
            for entry in _strings(document, "filter_cache_roots", source)
        ),
    )


def markers() -> tuple[tuple[Path, str], ...]:
    """Return detection markers for all locations that declare one."""

    items: list[tuple[Path, str]] = []
    for name in DETECTION_PRIORITY:
        marker = _text(_document(name), "marker", f"{name}.yaml")
        if marker is not None:
            items.append((_path(marker, f"{name}.yaml"), name))
    return tuple(items)


def implemented_profiles() -> dict[str, LocationProfile]:
    """Return only profiles with concrete default homes."""

    profiles: dict[str, LocationProfile] = {}
    for name in names():
        try:
            profiles[name] = profile(name)
        except NotImplementedError:
            continue
    return profiles


def asset(name: str, location: str) -> ResolvedAsset:
    """Return one logical asset's declaration with this location's overrides.

    The result stays home-relative: binding ``parent`` to a concrete home is the
    caller's job because environment overrides outrank the location default.
    """

    declarations = _asset_declarations()
    if name not in declarations:
        choices = ", ".join(sorted(declarations))
        raise KeyError(f"unknown workspace asset {name!r}; known assets: {choices}.")
    declaration: dict[str, Any] = dict(declarations[name])
    declaration.update(_location_assets(location).get(name, {}))
    locations = declaration.get("locations")
    if locations is not None and location not in locations:
        available = ", ".join(locations)
        raise LookupError(
            f"workspace asset {name!r} is only declared for locations: {available}; "
            f"current location is {location!r}."
        )
    missing = [key for key in ("parent", "relative") if key not in declaration]
    if missing:
        raise ValueError(
            f"workspace asset {name!r} has no {', '.join(missing)} for location "
            f"{location!r}; declare it in {location}.yaml."
        )
    parameters = declaration.get("parameters")
    return ResolvedAsset(
        parent=declaration["parent"],
        relative=declaration["relative"],
        format=declaration.get("format"),
        locations=locations,
        entrance=declaration.get("entrance"),
        parameters=None if parameters is None else dict(parameters),
    )


@cache
def _document(name: str) -> Mapping[str, Any]:
    if name not in _NAMES:
        choices = ", ".join(_NAMES)
        raise ValueError(f"location must be one of: {choices}.")
    try:
        document = _load(f"{name}.yaml")
    except FileNotFoundError as error:
        raise NotImplementedError(f"{name}.yaml is not implemented.") from error
    unknown = sorted(set(document) - _LOCATION_FIELDS)
    if unknown:
        raise ValueError(f"{name}.yaml has unknown fields: {', '.join(unknown)}.")
    declared = _text(document, "location", f"{name}.yaml")
    if declared != name:
        raise ValueError(f"{name}.yaml must declare location: {name}, got {declared!r}.")
    return document


def _entrance(entry: Mapping[str, Any], source: str) -> str:
    value = entry.get("entrance")
    if not isinstance(value, str) or not _ENTRANCE.match(value):
        raise ValueError(
            f"{source} entrance must be a dotted workspace entrance name such as "
            f"'zhuyin.datasets.emilia.Emilia', got {value!r}."
        )
    return value


def _parameters(value: object, *, source: str) -> dict[str, AssetParameter]:
    """Normalise declared call parameters to parameter name -> fixed value (or None)."""

    if isinstance(value, Mapping):
        items = list(value.items())
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = [(name, None) for name in value]
    else:
        raise TypeError(
            f"{source} parameters must be a mapping or a sequence of parameter names."
        )
    if not items:
        raise ValueError(f"{source} parameters must name at least one parameter.")
    normalized: dict[str, AssetParameter] = {}
    for name, item in items:
        if not isinstance(name, str) or not _PARAMETER.match(name):
            raise ValueError(f"{source} parameters keys must be parameter names, got {name!r}.")
        if name in normalized:
            raise ValueError(f"{source} repeats parameter {name!r}.")
        if item is not None and not isinstance(item, (str, int, float, bool)):
            raise TypeError(
                f"{source} parameter {name!r} must be a scalar or null, got {type(item).__name__}."
            )
        normalized[name] = item
    return normalized


@cache
def _asset_declarations() -> dict[str, AssetDeclaration]:
    document = _load(_ASSETS_DOCUMENT)
    unknown = sorted(set(document) - {"assets"})
    if unknown:
        raise ValueError(f"{_ASSETS_DOCUMENT} has unknown fields: {', '.join(unknown)}.")
    entries = document.get("assets")
    if not isinstance(entries, Mapping) or not entries:
        raise ValueError(f"{_ASSETS_DOCUMENT} must declare a non-empty assets mapping.")
    declarations: dict[str, AssetDeclaration] = {}
    for name, entry in entries.items():
        fields = _asset_fields(entry, source=f"assets.{name}", require_root=True)
        declaration = AssetDeclaration(format=fields.get("format"))
        # A location-restricted asset defers parent/relative to its locations,
        # and only a restricted declaration carries a location list.
        if "locations" in fields:
            declaration["locations"] = fields["locations"]
        if "parent" in fields:
            declaration["parent"] = fields["parent"]
        if "relative" in fields:
            declaration["relative"] = fields["relative"]
        if "entrance" in fields:
            declaration["entrance"] = fields["entrance"]
        if "parameters" in fields:
            declaration["parameters"] = fields["parameters"]
        declarations[_key(name, _ASSETS_DOCUMENT)] = declaration
    return declarations


@cache
def _location_assets(location: str) -> dict[str, dict[str, Any]]:
    entries = _document(location).get("assets")
    if entries is None:
        return {}
    if not isinstance(entries, Mapping):
        raise TypeError(f"{location}.yaml assets must be a mapping.")
    overrides: dict[str, dict[str, Any]] = {}
    for name, entry in entries.items():
        source = f"{location}.yaml assets.{_key(name, f'{location}.yaml')}"
        if name not in _asset_declarations():
            choices = ", ".join(sorted(_asset_declarations()))
            raise ValueError(f"{source} is not a declared asset; known assets: {choices}.")
        overrides[name] = _asset_fields(
            entry,
            source=source,
            require_root=False,
            allow_locations=False,
        )
    return overrides


def _asset_fields(
    entry: object,
    *,
    source: str,
    require_root: bool,
    allow_locations: bool = True,
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise TypeError(f"{source} must be a mapping, got {type(entry).__name__}.")
    unknown = sorted(set(entry) - _ASSET_FIELDS)
    if unknown:
        raise ValueError(f"{source} has unknown fields: {', '.join(unknown)}.")
    values: dict[str, Any] = {}
    if "locations" in entry:
        if not allow_locations:
            raise ValueError(f"{source} must not restrict locations; declare them in assets.yaml.")
        locations = entry["locations"]
        if isinstance(locations, (str, bytes)) or not isinstance(locations, Sequence):
            raise TypeError(f"{source} locations must be a sequence of location names.")
        names: list[str] = []
        for name in locations:
            if name not in _NAMES:
                raise ValueError(
                    f"{source} locations entries must be one of {', '.join(_NAMES)}, got {name!r}."
                )
            if name in names:
                raise ValueError(f"{source} repeats location {name!r}.")
            names.append(name)
        if not names:
            raise ValueError(f"{source} locations must list at least one location.")
        values["locations"] = tuple(names)
    parent = entry.get("parent")
    if parent is not None:
        if parent not in ASSET_PARENTS:
            raise ValueError(
                f"{source} parent must be one of {', '.join(ASSET_PARENTS)}, got {parent!r}."
            )
        values["parent"] = parent
    relative = _text(entry, "relative", source)
    if relative is not None:
        values["relative"] = relative
    if "format" in entry:
        values["format"] = _text(entry, "format", source)
    if "entrance" in entry:
        if not allow_locations:
            raise ValueError(f"{source} must not change the logical entrance; declare it in assets.yaml.")
        values["entrance"] = _entrance(entry, source)
    if "parameters" in entry:
        if "entrance" not in values:
            raise ValueError(f"{source} must declare entrance together with parameters.")
        values["parameters"] = _parameters(entry["parameters"], source=source)
    if require_root and "locations" not in values and not {"parent", "relative"} <= set(values):
        raise ValueError(f"{source} must declare parent and relative.")
    if not require_root and not values:
        raise ValueError(f"{source} must override at least one field.")
    return values


@cache
def _load(filename: str) -> Mapping[str, Any]:
    loaded = yaml.safe_load((_DIRECTORY / filename).read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, Mapping):
        raise TypeError(f"{filename} must contain a mapping, got {type(loaded).__name__}.")
    return loaded


def _text(document: Mapping[str, Any], key: str, source: str) -> str | None:
    value = document.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{source}: {key} must be a non-empty string, got {value!r}.")
    return value


def _strings(document: Mapping[str, Any], key: str, source: str) -> tuple[str, ...]:
    value = document.get(key, ())
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{source}: {key} must be a sequence of strings.")
    texts: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise TypeError(f"{source}: {key} entries must be non-empty strings, got {entry!r}.")
        texts.append(entry)
    return tuple(texts)


def _key(value: object, source: str) -> str:
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise TypeError(f"{source}: asset name must be a trimmed non-empty string, got {value!r}.")
    return value


def _path(value: str, source: str) -> Path:
    if not value.strip():
        raise ValueError(f"{source}: path must not be empty.")
    return Path(value).expanduser()


def _expand(value: str, homes: Mapping[str, Path], source: str) -> Path:
    try:
        text = value.format(**{name: str(path) for name, path in homes.items()})
    except KeyError as error:
        raise ValueError(
            f"{source}: unknown location placeholder {error.args[0]!r} in {value!r}."
        ) from error
    return _path(text, source)


__all__ = [
    "DEFAULT_LOCATION",
    "DETECTION_PRIORITY",
    "asset",
    "implemented_profiles",
    "markers",
    "names",
    "profile",
]
