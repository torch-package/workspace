"""Resolve workspace machine locations, physical roots and environment injection.

This module owns the public `Location` values. Each location's homes, markers
and logical asset paths come from the YAML documents beside
`zhuyin._locations`, which are the single source of truth for physical paths.
Path helpers resolve explicit arguments, environment overrides or location
defaults without modifying the process environment. `context()` temporarily
injects the same resolved values for code that requires environment variables.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from enum import StrEnum, auto
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

from ._locations import (
    DEFAULT_LOCATION,
    implemented_profiles,
    markers,
    names,
)
from ._locations import (
    asset as _asset,
)

if TYPE_CHECKING:
    from ._locations._types import AssetParameter

LOCATION_ENV = "LOCATION"
STATIC_HOME_ENV = "STATIC_HOME"
DYNAMIC_HOME_ENV = "DYNAMIC_HOME"

WORKSPACE_ENV_NAMES = (
    LOCATION_ENV,
    STATIC_HOME_ENV,
    DYNAMIC_HOME_ENV,
)
EnvValue = str | PathLike[str] | None


class Location(StrEnum):
    """Known machine locations."""

    FUDAN = auto()
    HZ = auto()
    LOCAL = auto()

    @property
    def static_home(self) -> Path:
        return _default_home(STATIC_HOME_ENV, self)

    @property
    def dynamic_home(self) -> Path:
        return _default_home(DYNAMIC_HOME_ENV, self)


_HOMES: dict[Location, dict[str, Path]] = {
    Location(name): {
        STATIC_HOME_ENV: profile["static_home"],
        DYNAMIC_HOME_ENV: profile["dynamic_home"],
    }
    for name, profile in implemented_profiles().items()
}
_FILTER_CACHE_ROOTS = {
    Location(name): profile["filter_cache_roots"]
    for name, profile in implemented_profiles().items()
}

# Detection markers are checked in order; unmatched hosts use the YAML default.
_MARKERS = tuple((marker, Location(name)) for marker, name in markers())


@contextmanager
def context(**overrides: EnvValue) -> Generator[None]:
    """Temporarily apply resolved workspace environment variables.

    Each workspace variable resolves in one fixed order: explicit keyword
    override, current process environment, then the default of the resolved
    `Location` (with a `RuntimeWarning`). Extra keywords are injected as
    plain environment variables; `None` unsets a non-workspace variable and
    re-resolves a workspace variable from the remaining sources.
    """

    source = dict(os.environ)
    unset_names: set[str] = set()
    for name, value in overrides.items():
        if value is None:
            _ = source.pop(name, None)
            if name not in WORKSPACE_ENV_NAMES:
                unset_names.add(name)
        else:
            source[name] = _env_string(name, value)

    resolved = _location(source)
    updates = {LOCATION_ENV: resolved.value}
    for name in (STATIC_HOME_ENV, DYNAMIC_HOME_ENV):
        updates[name] = str(_home(name, source, resolved))
    for name, value in overrides.items():
        if name in WORKSPACE_ENV_NAMES or value is None:
            continue
        updates[name] = _env_string(name, value)

    previous = {name: os.environ.get(name) for name in set(updates) | unset_names}
    try:
        for name in unset_names:
            _ = os.environ.pop(name, None)
        os.environ.update(updates)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                _ = os.environ.pop(name, None)
            else:
                os.environ[name] = value


def location() -> Location:
    """Return the configured workspace location."""

    return _location(os.environ)


def dynamic_home() -> Path:
    """Resolve the dynamic workspace home without modifying the environment."""

    return _workspace_home(DYNAMIC_HOME_ENV)


def static_home() -> Path:
    """Resolve the static workspace home without modifying the environment."""

    return _workspace_home(STATIC_HOME_ENV)


def datasets_home() -> Path:
    """Return the root containing prepared datasets."""

    return static_home() / "datasets"


def asset_root(name: str, *, root: str | PathLike[str] | None = None) -> Path:
    """Resolve one logical asset's physical root.

    An explicit ``root`` keeps the documented manual entrance and wins over an
    exported ``STATIC_HOME``/``DYNAMIC_HOME``, which in turn wins over the
    location's YAML default. A declared absolute path bypasses the home, which
    is how one location keeps an asset outside both homes.
    """

    if root is not None:
        return Path(root).expanduser()
    declaration = _asset(name, location().value)
    path = Path(declaration["relative"]).expanduser()
    if path.is_absolute():
        return path
    home = {"static": static_home, "dynamic": dynamic_home}[declaration["parent"]]
    return home() / path


def asset_format(name: str) -> str | None:
    """Return the storage variant the current location keeps for one asset.

    ``None`` means the resource's default entrance; callers own how a named
    variant is read.
    """

    return _asset(name, location().value)["format"]


def asset_entrance(name: str) -> str | None:
    """Return the declared workspace entrance for one logical asset.

    The entrance is the dotted method a producer calls to obtain or publish this
    asset (for example ``zhuyin.datasets.emilia.Emilia.tokenize``). ``None``
    means the asset is a plain physical root such as a cache or a model
    directory, declared without a data entrance.
    """

    return _asset(name, location().value)["entrance"]


def asset_parameters(name: str) -> dict[str, AssetParameter] | None:
    """Return the declared call parameters for one asset's entrance.

    Keys are the entrance's parameter names; a value is the fixed argument used
    for this asset, or ``None`` when the caller supplies it. ``None`` means the
    asset declares no entrance parameters; the actual values used by a producer
    stay in its job or config.
    """

    parameters = _asset(name, location().value)["parameters"]
    return None if parameters is None else dict(parameters)


def filter_cache_roots() -> tuple[Path, ...]:
    """Return source-owned filter cache roots for read-only discovery.

    The first path is the canonical cache below ``ANYDATASET_HOME``. Additional
    paths are location-owned historical roots and are included only when the
    canonical root matches the location default.
    """

    resolved = location()
    defaults = _FILTER_CACHE_ROOTS.get(resolved)
    configured = os.environ.get("ANYDATASET_HOME")
    if configured is not None:
        if not configured:
            raise ValueError("ANYDATASET_HOME must not be empty.")
        primary = Path(configured).expanduser() / "cache" / "filters"
    elif os.environ.get(STATIC_HOME_ENV) is not None:
        primary = static_home() / "anydataset" / "cache" / "filters"
    elif defaults is not None:
        primary = defaults[0]
    else:
        primary = static_home() / "anydataset" / "cache" / "filters"

    if defaults is None or primary != defaults[0]:
        return (primary,)
    return tuple(dict.fromkeys((primary, *defaults[1:])))


def train_home(project: str | PathLike[str] | None = None) -> Path:
    """Return the workspace training output root.

    `project` is an optional relative child directory under
    ``dynamic_home()/train``. It is validated here so experiment repos can rely
    on one workspace path contract instead of maintaining project-specific
    training-root environment fallbacks.
    """

    root = dynamic_home() / "train"
    if project is None:
        return root
    subdir = Path(project)
    if subdir == Path(".") or subdir.is_absolute() or ".." in subdir.parts:
        raise ValueError("project must be a non-empty relative path without '..'.")
    return root / subdir


def _workspace_home(name: str) -> Path:
    source = os.environ
    return _home(name, source, _location(source))


def _location(environ: Mapping[str, str]) -> Location:
    value = environ.get(LOCATION_ENV)
    if value is None:
        return _detected_location()
    if not value:
        raise ValueError(f"{LOCATION_ENV} must not be empty.")
    try:
        return Location(value)
    except ValueError as e:
        choices = ", ".join(names())
        raise ValueError(f"{LOCATION_ENV} must be one of: {choices}.") from e


def _detected_location() -> Location:
    for marker, item in _MARKERS:
        if marker.exists():
            return item
    return Location(DEFAULT_LOCATION)


def _home(name: str, environ: Mapping[str, str], resolved: Location) -> Path:
    value = environ.get(name)
    if value is not None:
        if not value:
            raise ValueError(f"{name} must not be empty.")
        return Path(value).expanduser()
    default = _default_home(name, resolved)
    warnings.warn(
        f"{name} is not set; using {resolved.value} default {default}.",
        RuntimeWarning,
        stacklevel=3,
    )
    return default


def _default_home(name: str, resolved: Location) -> Path:
    defaults = _HOMES.get(resolved)
    if defaults is None:
        raise NotImplementedError(
            f"{resolved.value} location defaults are not implemented; set {name} explicitly or add the corresponding location profile."
        )
    return defaults[name]


def _env_string(name: str, value: str | PathLike[str]) -> str:
    if isinstance(value, PathLike):
        return str(Path(value).expanduser())
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return str(value)


__all__ = [
    "DYNAMIC_HOME_ENV",
    "LOCATION_ENV",
    "STATIC_HOME_ENV",
    "EnvValue",
    "Location",
    "asset_entrance",
    "asset_format",
    "asset_parameters",
    "asset_root",
    "context",
    "datasets_home",
    "dynamic_home",
    "filter_cache_roots",
    "location",
    "static_home",
    "train_home",
]
