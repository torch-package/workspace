"""Publish the chunk catalog beside a family's full canonical store.

A materialization job runs this entry once the full store is sealed. It
enumerates the store's own payload shard slots through the store's published
manifests, groups consecutive slots while their cumulative bytes stay under
``--chunk-bytes``, and publishes ``chunks.json`` with
``zhuyin.chunks.publish_chunk_catalog``. No shard or index format is invented
here and no store-internal file is parsed by hand: row ranges, order and bytes
come from the store's own manifest enumeration and shard files. A single slot
larger than the budget still forms its own chunk.

The chunk digest is the SHA-256 of the chunk's shard file bytes in catalog
order, because the artifact staged into a ring is exactly that file set;
``--dry-run`` only logs the plan and never digests or writes. ``--source``
inspects a different store root than the one that receives the catalog. Every
root comes from an argument, so the script holds no location-specific path.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anydataset.store import inspect_store

# The store's manifest reader is the upstream enumeration of its own shards;
# ``anydataset.store`` re-exports no public equivalent of it.
from anydataset.store.manifest.io import read_view_manifest
from anydataset.store.paths import view_shard_path
from anydataset.types import Modality, Role, View

from scripts._argparse import positive_int
from zhuyin.chunks import publish_chunk_catalog

LOG = logging.getLogger(__name__)

_READ_BLOCK = 1 << 20
_PROGRESS_EVERY = 64
ViewRef = tuple[Role, Modality, View]


@dataclass(frozen=True)
class Shard:
    """One store shard slot: a contiguous global row range and its payload bytes.

    ``bytes`` sums every view's shard file for the range, because a chunk stages
    the whole row range rather than one view. ``files`` names those shard files
    so the publisher can digest the chunk it describes.
    """

    first_index: int
    last_index: int
    bytes: int
    files: tuple[Path, ...] = ()

    @property
    def rows(self) -> int:
        return self.last_index - self.first_index + 1


def group_shards(shards: Sequence[Shard], *, chunk_bytes: int) -> tuple[tuple[Shard, ...], ...]:
    """Group consecutive shard slots under a cumulative byte budget.

    A single shard larger than the budget still forms its own chunk, so the
    result always covers the input in order and is never empty. Raises
    ``ValueError`` for an empty input, a non-positive budget, or shards that are
    not consecutive and increasing.
    """

    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer.")
    if not shards:
        raise ValueError("shards must not be empty.")

    groups: list[tuple[Shard, ...]] = []
    current: list[Shard] = []
    current_bytes = 0
    expected = shards[0].first_index
    for shard in shards:
        if shard.last_index < shard.first_index:
            raise ValueError(
                f"shard at {shard.first_index} ends at {shard.last_index} before it starts."
            )
        if shard.first_index != expected:
            raise ValueError(
                "shards must be consecutive and increasing: "
                f"expected first_index {expected}, got {shard.first_index}."
            )
        if current and current_bytes + shard.bytes > chunk_bytes:
            groups.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(shard)
        current_bytes += shard.bytes
        expected = shard.last_index + 1
    groups.append(tuple(current))
    return tuple(groups)


def enumerate_shards(source: Path) -> tuple[Shard, ...]:
    """Return the store's shard slots in global order, summing every view's bytes.

    Raises ``ValueError`` when the store cannot describe a family-level catalog:
    it publishes no shards, a view's shard does not cover a contiguous
    increasing row range, or its views roll at different row boundaries.
    """

    info = inspect_store(source)
    if not info.views:
        raise ValueError(f"{source} publishes no views to chunk.")
    per_view = {view: _view_shards(source, view) for view in info.views}
    reference = next(iter(per_view))
    ranges = tuple((first, last) for first, last, _ in per_view[reference])
    if not ranges:
        raise ValueError(f"{source} publishes no shards; there is nothing to chunk.")
    for view, shards in per_view.items():
        if tuple((first, last) for first, last, _ in shards) != ranges:
            raise ValueError(
                f"{source}: view {view!r} shards do not align with view {reference!r}; "
                "a family-level chunk needs one shared shard grid."
            )

    slots: list[Shard] = []
    expected = 0
    for slot, (first, last) in enumerate(ranges):
        if first != expected:
            raise ValueError(f"{source}: shard slots do not cover row {expected} contiguously.")
        files = tuple(per_view[view][slot][2] for view in per_view)
        slots.append(
            Shard(
                first_index=first,
                last_index=last,
                bytes=sum(path.stat().st_size for path in files),
                files=files,
            )
        )
        expected = last + 1
        if (slot + 1) % _PROGRESS_EVERY == 0:
            LOG.info("enumerated %s/%s shard slots", slot + 1, len(ranges))
    LOG.info(
        "store shards: views=%s shards=%s rows=%s",
        len(per_view),
        len(slots),
        expected,
    )
    return tuple(slots)


def publish(
    source: Path,
    root: Path,
    *,
    family: str,
    order: str,
    chunk_bytes: int,
    dry_run: bool = False,
) -> Path | None:
    """Publish the catalog for the store at ``source`` into ``root``.

    Returns the written path, or ``None`` for a dry run that only logs the plan.
    """

    shards = enumerate_shards(source)
    groups = group_shards(shards, chunk_bytes=chunk_bytes)
    LOG.info(
        "planned chunks=%s rows=%s bytes=%s",
        len(groups),
        shards[-1].last_index + 1,
        sum(shard.bytes for shard in shards),
    )
    if dry_run:
        for group in groups:
            LOG.info(
                "dry run chunk rows=%s..%s bytes=%s",
                group[0].first_index,
                group[-1].last_index,
                sum(shard.bytes for shard in group),
            )
        return None

    entries = [_entry(group) for group in groups]
    path = publish_chunk_catalog(root, family=family, order=order, chunks=entries)
    LOG.info("published %s chunks=%s", path, len(entries))
    return path


def _view_shards(root: Path, view: ViewRef) -> tuple[tuple[int, int, Path], ...]:
    """Return ``(first_index, last_index, shard_path)`` per shard, in row order."""

    indexes_by_shard: dict[str, list[int]] = {}
    order: list[str] = []
    for entry in read_view_manifest(root, view):
        indexes = indexes_by_shard.get(entry.shard)
        if indexes is None:
            indexes = []
            indexes_by_shard[entry.shard] = indexes
            order.append(entry.shard)
        indexes.append(entry.sample_index)

    shards: list[tuple[int, int, Path]] = []
    for shard in order:
        indexes = indexes_by_shard[shard]
        if indexes != list(range(indexes[0], indexes[-1] + 1)):
            raise ValueError(
                f"{root}: view {view!r} shard {shard!r} does not cover a contiguous row range."
            )
        shards.append((indexes[0], indexes[-1], view_shard_path(root, view, shard)))
    return tuple(shards)


def _entry(group: Sequence[Shard]) -> dict[str, object]:
    first = group[0].first_index
    last = group[-1].last_index
    return {
        "revision": f"chunk-{first:012d}",
        "rows": last - first + 1,
        "digest": _digest(group),
        "first_index": first,
        "last_index": last,
    }


def _digest(group: Sequence[Shard]) -> str:
    digest = hashlib.sha256()
    for shard in group:
        for path in shard.files:
            with path.open("rb") as stream:
                while block := stream.read(_READ_BLOCK):
                    digest.update(block)
    return digest.hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="full store root that receives chunks.json",
    )
    parser.add_argument(
        "--source",
        type=Path,
        help="store root to inspect; defaults to --root",
    )
    parser.add_argument("--family", required=True)
    parser.add_argument("--order", required=True, help="name of the stable global order")
    parser.add_argument("--chunk-bytes", type=positive_int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    publish(
        args.root if args.source is None else args.source,
        args.root,
        family=args.family,
        order=args.order,
        chunk_bytes=args.chunk_bytes,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
