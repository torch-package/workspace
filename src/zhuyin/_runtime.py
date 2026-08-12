"""Resolve workspace-private runtime implementations without loading them."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from anydataset import runtime as anydataset_runtime

from . import env


@dataclass(frozen=True)
class Entry[Implementation]:
    """One logical runtime entry and its neutral implementation."""

    key: str
    capability: Hashable
    base: Implementation


type EntryMap[Implementation] = Mapping[str, Entry[Implementation]]


class Overrides[Implementation]:
    """Immutable location and device overrides keyed by logical entry."""

    __slots__ = ("__device", "__location")

    def __init__(
        self,
        *,
        location: Mapping[
            env.Location,
            EntryMap[Implementation],
        ]
        | None = None,
        device: Mapping[
            str,
            EntryMap[Implementation],
        ]
        | None = None,
    ) -> None:
        self.__location = _location_overrides(location or {})
        self.__device = _device_overrides(device or {})

    @property
    def location(
        self,
    ) -> Mapping[env.Location, EntryMap[Implementation]]:
        return self.__location

    @property
    def device(self) -> Mapping[str, EntryMap[Implementation]]:
        return self.__device


@dataclass(frozen=True)
class Resolved[Implementation]:
    """Implementations frozen for the resolved worker devices and location."""

    devices: tuple[str, ...]
    implementations: tuple[Implementation, ...]
    location: env.Location


def resolve[Implementation](
    entry: Entry[Implementation],
    devices: anydataset_runtime.Devices = "auto",
    *,
    explicit: Entry[Implementation] | None = None,
    overrides: Overrides[Implementation] | None = None,
    location: env.Location | None = None,
) -> Resolved[Implementation]:
    """Freeze implementation selection for one execution boundary.

    Selection is independent for every resolved device and follows one order:
    explicit binding, exact device or device-family override, location
    override, then the entry's base implementation.
    """

    resolved_devices = anydataset_runtime.resolve_devices(devices)
    resolved_location = env.location() if location is None else location
    configured = overrides or Overrides()

    if explicit is not None:
        implementation = _implementation(entry, explicit, source="explicit")
        implementations = (implementation,) * len(resolved_devices)
    else:
        location_entry = configured.location.get(resolved_location, {}).get(entry.key)
        implementations = tuple(
            _select(
                entry,
                device=device,
                device_overrides=configured.device,
                location_entry=location_entry,
            )
            for device in resolved_devices
        )
    first = implementations[0]
    if any(implementation is not first for implementation in implementations[1:]):
        raise ValueError(
            f"entry {entry.key!r} resolves to different implementations across "
            f"devices {resolved_devices!r}; one execution request must use one implementation."
        )
    return Resolved(
        devices=resolved_devices,
        implementations=implementations,
        location=resolved_location,
    )


def _select[Implementation](
    entry: Entry[Implementation],
    *,
    device: str,
    device_overrides: Mapping[
        str,
        EntryMap[Implementation],
    ],
    location_entry: Entry[Implementation] | None,
) -> Implementation:
    family = device.partition(":")[0]
    for selector in dict.fromkeys((device, family)):
        override = device_overrides.get(selector, {}).get(entry.key)
        if override is not None:
            return _implementation(entry, override, source=f"device {selector!r}")
    if location_entry is not None:
        return _implementation(entry, location_entry, source="location")
    return entry.base


def _implementation[Implementation](
    entry: Entry[Implementation],
    override: Entry[Implementation],
    *,
    source: str,
) -> Implementation:
    if override.key != entry.key:
        raise ValueError(
            f"{source} override targets entry {override.key!r}; expected {entry.key!r}."
        )
    if override.capability != entry.capability:
        raise ValueError(
            f"{source} override for entry {entry.key!r} declares capability "
            f"{override.capability!r}; expected {entry.capability!r}."
        )
    return override.base


def _location_overrides[Implementation](
    source: Mapping[
        env.Location,
        EntryMap[Implementation],
    ],
) -> Mapping[env.Location, EntryMap[Implementation]]:
    frozen: dict[env.Location, EntryMap[Implementation]] = {}
    for location, entries in source.items():
        if not isinstance(location, env.Location):
            raise TypeError("location override keys must be Location values.")
        frozen[location] = _entries(entries, source=f"location {location.value!r}")
    return MappingProxyType(frozen)


def _device_overrides[Implementation](
    source: Mapping[
        str,
        EntryMap[Implementation],
    ],
) -> Mapping[str, EntryMap[Implementation]]:
    frozen: dict[str, EntryMap[Implementation]] = {}
    for device, entries in source.items():
        if not isinstance(device, str):
            raise TypeError("device override keys must be strings.")
        if not device:
            raise ValueError("device override keys must not be empty.")
        frozen[device] = _entries(entries, source=f"device {device!r}")
    return MappingProxyType(frozen)


def _entries[Implementation](
    entries: EntryMap[Implementation],
    *,
    source: str,
) -> EntryMap[Implementation]:
    frozen: dict[str, Entry[Implementation]] = {}
    for key, entry in entries.items():
        if key != entry.key:
            raise ValueError(
                f"{source} override mapping key {key!r} does not match "
                f"entry key {entry.key!r}."
            )
        frozen[key] = entry
    return MappingProxyType(frozen)


__all__ = ["Entry", "Overrides", "Resolved", "resolve"]
