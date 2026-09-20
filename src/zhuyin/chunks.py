"""Chunk catalog contract for datasets larger than one machine's local ring.

A family's full store lives on the cloud disk and is far larger than the
per-machine fixed ring. Next to that full store, a materialization job publishes
``chunks.json``: one entry per chunk with its revision, row count, content
digest and the inclusive ``first_index``/``last_index`` span it covers in the
family's stable global order. Readers use the catalog to decide which chunks a
requested global range needs; they never guess the order or infer it from the
directory layout.

The materialization job owns publishing the catalog atomically together with
the chunks it describes. This module validates that document on both sides:
:func:`load_chunk_catalog` reads it, and :func:`publish_chunk_catalog` validates
it and replaces it in one atomic step. It deliberately owns no download,
staging or lease logic: downloading a chunk into the ring and leasing the active
slot is ``anydataset.virtual_disk.VirtualDisk``, and writing chunks back into
the full store is a separate job, never a training entrance.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any, TypedDict

CHUNK_CATALOG = "chunks.json"
CATALOG_SCHEMA = 1

_CATALOG_FIELDS = frozenset({"schema", "family", "order", "total_rows", "chunks"})
_CHUNK_FIELDS = frozenset({"revision", "rows", "digest", "first_index", "last_index"})
_DIGEST = re.compile(r"[0-9a-f]{64}")


class ChunkEntry(TypedDict):
    """One chunk's identity and its span in the family's global order.

    ``first_index`` and ``last_index`` are inclusive positions in that order, so
    a chunk with ``rows == n`` spans ``first_index + n - 1 == last_index``.
    ``revision`` names the immutable chunk artifact the ``digest`` verifies.
    """

    revision: str
    rows: int
    digest: str
    first_index: int
    last_index: int


class ChunkCatalog(TypedDict):
    """The full store's published chunk catalog.

    ``order`` names the stable global order the indices refer to (for example
    ``sample_id``); ``chunks`` covers ``0..total_rows - 1`` contiguously and
    without overlap in catalog order.
    """

    schema: int
    family: str
    order: str
    total_rows: int
    chunks: tuple[ChunkEntry, ...]


def catalog_path(root: str | PathLike[str]) -> Path:
    """Return the chunk catalog path beside a family's full store root."""

    return Path(root).expanduser() / CHUNK_CATALOG


def load_chunk_catalog(root: str | PathLike[str]) -> ChunkCatalog:
    """Read and strictly validate the catalog published beside ``root``.

    Raises ``FileNotFoundError`` when no catalog has been published (the full
    store exists but its materialization job has not run), and
    ``ValueError``/``TypeError`` naming the offending field and chunk revision
    for any malformed or internally inconsistent document.
    """

    path = catalog_path(root)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{path} does not exist: the full store has no published chunk catalog."
        ) from error
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}.") from error
    return _catalog(document, path)


def publish_chunk_catalog(
    root: str | PathLike[str],
    *,
    family: str,
    order: str,
    chunks: Sequence[Mapping[str, object]],
    total_rows: int | None = None,
) -> Path:
    """Validate and atomically publish the catalog beside a family's full store.

    The whole document goes through ``_catalog`` -- the same path the reader
    uses -- before anything is written, so a malformed, non-contiguous or
    mistyped document raises the reader's own error and never creates or
    replaces ``chunks.json``. ``total_rows`` is derived from the last chunk's
    inclusive ``last_index`` when it is omitted; that is well defined only
    because the chunks must already cover ``0..total_rows - 1`` contiguously.

    Publication writes a temporary file in the catalog's directory, flushes and
    fsyncs it, then replaces ``chunks.json`` with one ``os.replace``. A failure
    before the replacement leaves the previous catalog untouched.
    """

    path = catalog_path(root)
    entries = list(chunks)
    if total_rows is None:
        total_rows = _entries(entries, path)[-1]["last_index"] + 1
    document: dict[str, object] = {
        "schema": CATALOG_SCHEMA,
        "family": family,
        "order": order,
        "total_rows": total_rows,
        "chunks": entries,
    }
    catalog = _catalog(document, path)
    encoded = (json.dumps(catalog, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    _publish(path, encoded)
    return path


def chunks_for(catalog: ChunkCatalog, first_index: int, last_index: int) -> tuple[ChunkEntry, ...]:
    """Return the chunks overlapping the inclusive range, in catalog order.

    Raises ``ValueError`` for an empty/inverted range or one that falls outside
    ``0..total_rows - 1``. A single index is a valid closed range.
    """

    total_rows = catalog["total_rows"]
    if first_index > last_index:
        raise ValueError(
            f"chunk range [{first_index}, {last_index}] is empty; "
            f"first_index must not exceed last_index."
        )
    if first_index < 0 or last_index >= total_rows:
        raise ValueError(
            f"chunk range [{first_index}, {last_index}] falls outside 0..{total_rows - 1}."
        )
    return tuple(
        chunk
        for chunk in catalog["chunks"]
        if chunk["first_index"] <= last_index and chunk["last_index"] >= first_index
    )


def _catalog(document: object, path: Path) -> ChunkCatalog:
    if not isinstance(document, Mapping):
        raise TypeError(f"{path} must contain a JSON object, got {type(document).__name__}.")
    missing = sorted(_CATALOG_FIELDS - set(document))
    if missing:
        raise ValueError(f"{path} is missing fields: {', '.join(missing)}.")
    unknown = sorted(set(document) - _CATALOG_FIELDS)
    if unknown:
        raise ValueError(f"{path} has unknown fields: {', '.join(unknown)}.")

    schema = _integer(document["schema"], field="schema", source=str(path), minimum=0)
    if schema != CATALOG_SCHEMA:
        raise ValueError(f"{path}: schema must be {CATALOG_SCHEMA}, got {schema}.")
    family = _string(document["family"], field="family", source=str(path))
    order = _string(document["order"], field="order", source=str(path))
    total_rows = _integer(document["total_rows"], field="total_rows", source=str(path), minimum=1)

    entries = document["chunks"]
    chunks = _entries(entries, path)
    covered = chunks[-1]["last_index"] + 1
    if covered != total_rows:
        raise ValueError(
            f"{path}: total_rows {total_rows} does not match the {covered} rows covered by chunks."
        )
    return ChunkCatalog(
        schema=schema,
        family=family,
        order=order,
        total_rows=total_rows,
        chunks=chunks,
    )


def _entries(value: object, path: Path) -> tuple[ChunkEntry, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{path}: chunks must be a list, got {type(value).__name__}.")
    if not value:
        raise ValueError(f"{path}: chunks must not be empty.")

    chunks: list[ChunkEntry] = []
    revisions: set[str] = set()
    expected = 0
    for index, raw in enumerate(value):
        chunk = _chunk(raw, source=f"{path} chunks[{index}]")
        revision = chunk["revision"]
        if revision in revisions:
            raise ValueError(f"{path}: duplicate chunk revision {revision!r}.")
        revisions.add(revision)
        if chunk["first_index"] != expected:
            if index == 0:
                raise ValueError(
                    f"{path}: chunk {revision!r} must start at index 0, got {chunk['first_index']}."
                )
            if chunk["first_index"] > expected:
                raise ValueError(
                    f"{path}: gap before chunk {revision!r}; first_index "
                    f"{chunk['first_index']} leaves {expected}..{chunk['first_index'] - 1} uncovered."
                )
            raise ValueError(
                f"{path}: chunk {revision!r} overlaps the previous chunk; first_index "
                f"{chunk['first_index']} but coverage already reaches {expected - 1}."
            )
        expected = chunk["last_index"] + 1
        chunks.append(chunk)
    return tuple(chunks)


def _publish(path: Path, encoded: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _chunk(value: object, *, source: str) -> ChunkEntry:
    if not isinstance(value, Mapping):
        raise TypeError(f"{source} must be a mapping, got {type(value).__name__}.")
    missing = sorted(_CHUNK_FIELDS - set(value))
    if missing:
        raise ValueError(f"{source} is missing fields: {', '.join(missing)}.")
    unknown = sorted(set(value) - _CHUNK_FIELDS)
    if unknown:
        raise ValueError(f"{source} has unknown fields: {', '.join(unknown)}.")

    revision = _string(value["revision"], field="revision", source=source)
    source = f"{source} chunk {revision!r}"
    rows = _integer(value["rows"], field="rows", source=source, minimum=1)
    first_index = _integer(value["first_index"], field="first_index", source=source, minimum=0)
    last_index = _integer(value["last_index"], field="last_index", source=source, minimum=0)
    if last_index < first_index:
        raise ValueError(f"{source}: last_index {last_index} precedes first_index {first_index}.")
    if rows != last_index - first_index + 1:
        raise ValueError(
            f"{source}: rows {rows} does not cover the span "
            f"{first_index}..{last_index} ({last_index - first_index + 1} rows)."
        )
    digest = _string(value["digest"], field="digest", source=source)
    if _DIGEST.fullmatch(digest) is None:
        raise ValueError(f"{source}: digest must be 64 lowercase hex characters, got {digest!r}.")
    return ChunkEntry(
        revision=revision,
        rows=rows,
        digest=digest,
        first_index=first_index,
        last_index=last_index,
    )


def _integer(value: Any, *, field: str, source: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{source}: {field} must be an integer, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{source}: {field} must be >= {minimum}, got {value}.")
    return value


def _string(value: Any, *, field: str, source: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{source}: {field} must be a non-empty string, got {value!r}.")
    return value


__all__ = [
    "CATALOG_SCHEMA",
    "CHUNK_CATALOG",
    "ChunkCatalog",
    "ChunkEntry",
    "catalog_path",
    "chunks_for",
    "load_chunk_catalog",
    "publish_chunk_catalog",
]
