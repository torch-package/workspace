"""Offline UniST selection publication and static random-access reading."""

from __future__ import annotations

import hashlib
import json
import mmap
import operator
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from anydataset.dataset import MapStyleABC

from zhuyin.env import datasets_home

UNIST_FILTER_REVISION = "all-fields-nonempty-v2"
_FORMAT_VERSION = 1
_UINT32_SIZE = 4
_INDEX_NAME = "indices.u32"
_MANIFEST_NAME = "manifest.json"
_TOKEN_FIELDS = (
    "source_glm",
    "target_glm",
    "source_bicodec",
    "target_bicodec",
    "bicodec_global",
)
_TEXT_AND_LANGUAGE_FIELDS = (
    "transcription",
    "translation",
    "src_lang",
    "tgt_lang",
)
_REQUIRED_FIELDS = _TOKEN_FIELDS + _TEXT_AND_LANGUAGE_FIELDS


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return False


def all_fields_nonempty(row: Any) -> bool:
    """Return whether every field required by the UniST parser is populated."""

    if not isinstance(row, Mapping):
        raise TypeError("UniST filter rows must be mappings.")
    return all(_nonempty(row.get(name)) for name in _REQUIRED_FIELDS)


@dataclass(frozen=True)
class PublishedManifest:
    """Small immutable contract for one published UniST index."""

    split: str
    revision: str
    source_spec_id: str
    total_count: int
    accepted_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "format_version": _FORMAT_VERSION,
            "filter_revision": UNIST_FILTER_REVISION,
            "split": self.split,
            "revision": self.revision,
            "source_spec_id": self.source_spec_id,
            "total_count": self.total_count,
            "accepted_count": self.accepted_count,
            "index_dtype": "uint32-le",
        }


class PublishedSelection(MapStyleABC):
    """Map-style view backed by a durable, memory-mapped index file."""

    def __init__(self, dataset: Any, index_path: Path, count: int) -> None:
        self._dataset = dataset
        self._index_path = index_path
        self._closed = False
        self._file = None
        self._indices = None
        try:
            self._file = index_path.open("rb")
            if count > 0:
                self._indices = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            file_size = os.fstat(self._file.fileno()).st_size
            if file_size != count * _UINT32_SIZE:
                raise ValueError("UniST index file size does not match its manifest.")
            self._count = count
        except BaseException:
            self.close()
            raise

    @property
    def dataset(self) -> Any:
        self._ensure_open()
        return self._dataset

    @property
    def index_path(self) -> Path:
        return self._index_path

    def __len__(self) -> int:
        self._ensure_open()
        return self._count

    def __getitem__(self, index: int) -> Any:
        self._ensure_open()
        return self._dataset[self._source_index(index)]

    def __getitems__(self, indexes: list[int]) -> list[Any]:
        return [self[index] for index in indexes]

    def cost_row(self, index: int) -> Any:
        return self._dataset.cost_row(self._source_index(index))

    def global_index(self, index: int) -> int:
        return self._source_index(index)

    def sample_id(self, index: int) -> str:
        return self._dataset.sample_id(self._source_index(index))

    def universe_id(self) -> str:
        return f"unist-selection:{self._dataset.spec.id}:{UNIST_FILTER_REVISION}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._indices is not None:
            self._indices.close()
        if self._file is not None:
            self._file.close()
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> PublishedSelection:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def _source_index(self, index: int) -> int:
        self._ensure_open()
        position = operator.index(index)
        position = position if position >= 0 else self._count + position
        if position < 0 or position >= self._count:
            raise IndexError("UniST published selection index out of range.")
        assert self._indices is not None
        return struct.unpack_from("<I", self._indices, position * _UINT32_SIZE)[0]

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("UniST published selection is closed.")


def _root(split: str, revision: str) -> Path:
    if split not in {"train", "validation", "test"}:
        raise ValueError("UniST split must be one of: test, train, validation.")
    digest = hashlib.sha256(revision.encode("utf-8")).hexdigest()[:16]
    return datasets_home() / "unist" / UNIST_FILTER_REVISION / digest / split


def _dataset(*, split: str, revision: str, parsed: bool) -> Any:
    from .unist import _dataset as create_dataset

    return create_dataset(split=split, revision=revision, parsed=parsed)


def read_manifest(*, split: str, revision: str) -> PublishedManifest:
    path = _root(split, revision) / _MANIFEST_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"UniST published filter is missing for split={split!r}, revision={revision!r}. "
            "Run the UniST offline produce job before training."
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("UniST published filter manifest must be a JSON object.")
    expected = {
        "format_version": _FORMAT_VERSION,
        "filter_revision": UNIST_FILTER_REVISION,
        "split": split,
        "revision": revision,
        "index_dtype": "uint32-le",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"UniST published filter manifest has invalid {key}.")
    source_spec_id = payload.get("source_spec_id")
    total_count = payload.get("total_count")
    accepted_count = payload.get("accepted_count")
    if (
        not isinstance(source_spec_id, str)
        or not source_spec_id
        or type(total_count) is not int
        or total_count < 0
        or type(accepted_count) is not int
        or accepted_count < 0
        or accepted_count > total_count
    ):
        raise ValueError("UniST published filter manifest has invalid counts or source identity.")
    return PublishedManifest(split, revision, source_spec_id, total_count, accepted_count)


def open_published(*, split: str, revision: str) -> PublishedSelection:
    """Open a complete fixed selection without executing a filter predicate."""

    manifest = read_manifest(split=split, revision=revision)
    dataset = _dataset(split=split, revision=revision, parsed=True)
    if dataset.spec.id != manifest.source_spec_id:
        dataset.close()
        raise ValueError("UniST published filter source revision does not match the loader.")
    if len(dataset) != manifest.total_count:
        dataset.close()
        raise ValueError("UniST published filter source row count does not match the loader.")
    return PublishedSelection(dataset, _root(split, revision) / _INDEX_NAME, manifest.accepted_count)


def publish(*, split: str, revision: str) -> PublishedManifest:
    """Scan the raw length sidecar once and atomically publish accepted indexes."""

    dataset = _dataset(split=split, revision=revision, parsed=False)
    source = dataset.dataset
    column_names = getattr(source, "column_names", ())
    root = _root(split, revision)
    root.parent.mkdir(parents=True, exist_ok=True)
    temporary = root.parent / f".{split}.indices.{os.getpid()}.tmp"
    temporary_manifest = root.parent / f".{split}.manifest.{os.getpid()}.tmp"
    temporary.unlink(missing_ok=True)
    temporary_manifest.unlink(missing_ok=True)
    accepted = 0
    total = len(source)
    try:
        with temporary.open("wb") as output:
            select_columns = getattr(source, "select_columns", None)
            selected_columns = _selection_columns(column_names)
            if callable(select_columns) and selected_columns is not None:
                selected = cast(Any, select_columns(selected_columns))
                offset = 0
                for batch in selected.iter(batch_size=1_000_000):
                    batch_size = len(batch[selected_columns[0]])
                    values = [
                        index
                        for index in range(offset, offset + batch_size)
                        if _batch_row_nonempty(batch, index - offset, selected_columns)
                    ]
                    if values:
                        if values[-1] > 0xFFFFFFFF:
                            raise ValueError("UniST source index exceeds uint32 range.")
                        output.write(struct.pack(f"<{len(values)}I", *values))
                        accepted += len(values)
                    offset += batch_size
                if offset != total:
                    raise ValueError("UniST source batch iteration changed its row count.")
            else:
                for index in range(total):
                    if all_fields_nonempty(source[index]):
                        output.write(struct.pack("<I", index))
                        accepted += 1
        manifest = PublishedManifest(split, revision, dataset.spec.id, total, accepted)
        root.mkdir(parents=True, exist_ok=True)
        temporary_manifest.write_text(
            json.dumps(manifest.as_dict(), ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, root / _INDEX_NAME)
        os.replace(temporary_manifest, root / _MANIFEST_NAME)
        return manifest
    finally:
        temporary.unlink(missing_ok=True)
        temporary_manifest.unlink(missing_ok=True)
        dataset.close()


def _selection_columns(column_names: Any) -> list[str] | None:
    names = set(column_names or ())
    columns: list[str] = []
    for field in _TOKEN_FIELDS:
        length_name = f"{field}_len"
        if field not in names:
            return None
        columns.append(length_name if length_name in names else field)
    columns.extend(_TEXT_AND_LANGUAGE_FIELDS)
    if not all(name in names for name in columns):
        return None
    return columns


def _batch_row_nonempty(
    batch: Mapping[str, Any],
    position: int,
    selected_columns: list[str],
) -> bool:
    for field, column in zip(
        _TOKEN_FIELDS,
        selected_columns[: len(_TOKEN_FIELDS)],
        strict=True,
    ):
        value = batch[column][position]
        if column == f"{field}_len":
            if value is None or value <= 0:
                return False
        elif not _nonempty(value):
            return False
    return all(
        _nonempty(batch[field][position]) for field in _TEXT_AND_LANGUAGE_FIELDS
    )


__all__ = [
    "PublishedManifest",
    "PublishedSelection",
    "UNIST_FILTER_REVISION",
    "all_fields_nonempty",
    "open_published",
    "publish",
    "read_manifest",
]
