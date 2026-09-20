"""Open a family's local ring with its payload slots on the scratch home.

A *ring* is the per-family fragment cache a compute machine keeps for a full
dataset store that lives on a large cloud disk. It is a three-slot
``anydataset.virtual_disk.VirtualDisk``: slot-0 and slot-1 rotate as
active/prefetch payload areas, and slot-2 holds the fixed metadata and cost
index. The ring root itself (``state.json``, ``state.lock`` and slot-2) must
live on the **permanent** home so its identity and cost data survive scratch
reclamation, while the two rotating payload slots must live on the
**scratch/dynamic** home.

The split is expressed with directory symlinks: ``<root>/slot-0`` and
``<root>/slot-1`` point at ``<scratch>/slot-0`` and ``<scratch>/slot-1``.
Rotation only swaps roles in ``state.json`` and clears ``<slot>/data``; it never
replaces the slot directory itself, so the symlinks survive every rotation.

``slot_bytes`` is an optional guardrail, not a reservation: slot-0/slot-1 are a
disposable cache that may be wiped between runs, while slot-2 (state + cost) is
permanent. When ``slot_bytes`` is omitted the upstream ``VirtualDisk`` default
applies. Because the scratch side can disappear out of band, ``open_ring`` also
reconciles the persisted state with the on-disk payloads and refuses to hand
back a reader for a committed chunk whose data is gone
(``RingScratchClearedError``); an empty scratch with no committed chunk is
simply recreated empty.

``anydataset.virtual_disk.VirtualDisk`` still owns slots, leases and quotas.
This module only resolves the two asset roots, creates and validates the
symlink split, checks the committed payloads, and opens the disk. It never
mutates ``state.json`` or deletes anything, and it never calls
``stage_chunk``/``rotate``. The normal stage/rotate cycle repairs a stale role
on the next publish.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from anydataset.virtual_disk import VirtualDisk, VirtualDiskError

from .env import asset_root

# Logical asset names: the permanent ring root and the scratch payload home.
RING_ASSET = "virtual_disk/home"
SCRATCH_ASSET = "virtual_disk/scratch"

# Payload slots that rotate between active and prefetch. Slot-2 is the fixed
# metadata/cost slot and stays a real directory below the permanent root.
_DATA_SLOTS = (0, 1)

# A family name is one path component below both homes.
FAMILY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

__all__ = [
    "FAMILY",
    "RING_ASSET",
    "SCRATCH_ASSET",
    "Ring",
    "RingScratchClearedError",
    "open_ring",
    "validate_family",
]


class RingScratchClearedError(VirtualDiskError):
    """A committed ring chunk's payload is gone from the disposable scratch home.

    Subclasses the upstream ``VirtualDiskError`` so callers that already handle
    virtual-disk lifecycle failures keep working. It means the scratch home was
    cleared out of band; the caller must re-stage the named chunk.
    """


@dataclass(frozen=True)
class Ring:
    """One family's opened ring and the two homes it spans.

    ``root`` is the permanent per-family ring root holding the state and slot-2;
    ``scratch`` is the per-family scratch root the payload slots point into;
    ``disk`` is the upstream handle that owns slots, leases and quotas.
    """

    family: str
    root: Path
    scratch: Path
    disk: VirtualDisk


def validate_family(family: str) -> str:
    """Return ``family`` if it is a valid single-component family name.

    A family names one directory below both homes, so it must be non-empty, start
    with an alphanumeric character and contain only ``[A-Za-z0-9._-]``; path
    separators and the ``..`` component are rejected.
    """

    if not isinstance(family, str) or FAMILY.fullmatch(family) is None or ".." in family:
        raise ValueError(
            "family must be non-empty and match [A-Za-z0-9][A-Za-z0-9._-]* "
            f"without '/' or '..', got {family!r}."
        )
    return family


def open_ring(family: str, *, slot_bytes: int | None = None) -> Ring:
    """Open one family's ring, creating the permanent/scratch symlink split.

    ``slot_bytes`` is an optional guardrail, not a reservation; it is declared
    as a caller-supplied asset parameter and must be a positive integer when
    given. Omitted, the upstream ``VirtualDisk`` default applies. The permanent
    root is ``asset_root("virtual_disk/home") / family`` and the scratch root is
    ``asset_root("virtual_disk/scratch") / family``. Both are created when
    absent, ``slot-0`` and ``slot-1`` are ensured to be directory symlinks into
    the scratch root, and only then is the upstream ``VirtualDisk`` opened.

    Opening an already-valid ring is idempotent: it reuses the existing
    symlinks and state and clears nothing. A real file/directory at a slot path,
    or a symlink that points somewhere other than the scratch slot, raises
    ``RuntimeError`` naming the expected target instead of being replaced.

    Because slot-0/slot-1 are a disposable cache, the persisted state is then
    reconciled with the payloads actually present: a state that commits an
    active/ready chunk whose ``<slot>/data`` is missing or empty raises
    ``RingScratchClearedError`` asking the caller to re-stage that chunk. An
    empty scratch with no committed chunk is recreated empty. Neither path
    rewrites ``state.json``; the normal stage/rotate cycle repairs a stale role.
    """

    validate_family(family)
    if slot_bytes is not None and (
        isinstance(slot_bytes, bool) or not isinstance(slot_bytes, int) or slot_bytes <= 0
    ):
        raise ValueError(f"slot_bytes must be a positive integer when given, got {slot_bytes!r}.")

    root = asset_root(RING_ASSET) / family
    scratch = asset_root(SCRATCH_ASSET) / family
    root.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    for slot_id in _DATA_SLOTS:
        target = scratch / f"slot-{slot_id}"
        target.mkdir(parents=True, exist_ok=True)
        _link_slot(root / f"slot-{slot_id}", target, root=root)
    disk = VirtualDisk(root) if slot_bytes is None else VirtualDisk(root, slot_bytes=slot_bytes)
    _reconcile(disk, family=family)
    return Ring(
        family=family,
        root=root,
        scratch=scratch,
        disk=disk,
    )


def _reconcile(disk: VirtualDisk, *, family: str) -> None:
    """Refuse a ring whose committed payload the disposable scratch lost."""

    status = disk.status()
    if status.active_chunk is not None:
        _require_payload(
            status.active_path,
            family=family,
            role="active",
            chunk_id=status.active_chunk,
        )
    if status.prefetch_ready and status.prefetch_chunk is not None:
        _require_payload(
            status.prefetch_path,
            family=family,
            role="prefetch",
            chunk_id=status.prefetch_chunk,
        )


def _require_payload(path: Path, *, family: str, role: str, chunk_id: str) -> None:
    """Raise when a committed slot's payload directory is missing or empty."""

    if path.is_dir() and any(path.iterdir()):
        return
    raise RingScratchClearedError(
        f"ring {family!r} state says the {role} slot holds chunk {chunk_id!r}, but "
        f"{path} is missing or empty: the scratch home was cleared out of band. "
        f"Re-stage chunk {chunk_id!r} before reading this ring."
    )


def _link_slot(link: Path, target: Path, *, root: Path) -> None:
    """Ensure ``link`` is a directory symlink to ``target`` without deleting it."""

    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        raise RuntimeError(
            f"{link} must be a directory symlink to {target}, but it points to "
            f"{link.readlink()}. The ring keeps slot-0/slot-1 payloads on the "
            f"scratch home and refuses to write staged data into the permanent "
            f"home {root}; remove that symlink and recreate it with: "
            f"ln -s {target} {link}"
        )
    if link.exists():
        kind = "directory" if link.is_dir() else "file"
        raise RuntimeError(
            f"{link} exists as a real {kind}, not a directory symlink to "
            f"{target}. The ring keeps slot-0/slot-1 payloads on the scratch "
            f"home and refuses to write staged data into the permanent home "
            f"{root}; move {link} aside and create the symlink with: "
            f"ln -s {target} {link}"
        )
    link.symlink_to(target, target_is_directory=True)
