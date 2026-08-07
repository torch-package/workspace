"""Read immutable source selections for one WMT19 Qwen-TTS speaker grid."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict, cast

from anydataset.dataset import IndexSelection, MapStyleABC
from anydataset.dataset.speaker import SpeakerAudioGrid
from anydataset.store.reader import read_store_manifest

from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_MANIFEST_NAME,
    load_speaker_grid_manifest,
    speaker_grid_manifest_path,
)

SCHEMA_VERSION = 1
SOURCE_INDICES_FILE = "source_indices.json"
AUDIT_FILE = "audit.json"
MANIFEST_FILE = "manifest.json"
READY_FILE = ".ready"
# Hidden so anydataset's role/modality/view discovery cannot treat artifacts as views.
SELECTIONS_DIR = ".selections"

_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class StoreIdentity(TypedDict):
    snapshot: str
    dataset_id: str
    sample_count: int
    provenance: dict[str, str]


class GridIdentity(TypedDict):
    manifest_path: str
    manifest_sha256: str
    source_count: int
    text_count: int
    speaker_count: int


class PayloadIdentity(TypedDict):
    path: str
    count: int
    sha256: str


class AuditIdentity(TypedDict):
    path: str
    sha256: str


class SelectionManifest(TypedDict):
    schema_version: int
    dataset: str
    revision: str
    split: str
    store: StoreIdentity
    grid: GridIdentity
    policy: dict[str, Any]
    selection: PayloadIdentity
    audit: AuditIdentity


def selection_dir(root: Path, revision: str, split: str) -> Path:
    """Return the immutable artifact directory under one physical grid store."""

    return (
        Path(root)
        / SELECTIONS_DIR
        / segment("revision", revision)
        / segment("split", split)
    )


def identity(
    root: Path,
    grid: SpeakerAudioGrid,
    *,
    split: str,
) -> tuple[StoreIdentity, GridIdentity]:
    """Fingerprint the physical store and its logical speaker-grid manifest."""

    root = Path(root)
    store = read_store_manifest(root)
    if store.split != split:
        raise ValueError(
            f"Qwen TTS speaker-grid store split {store.split!r} does not match {split!r}."
        )
    if store.sample_count != len(grid.cells):
        raise ValueError(
            "Qwen TTS speaker-grid logical cell count does not match its store manifest."
        )
    speaker_ids, row_specs = load_speaker_grid_manifest(root)
    if grid.speaker_ids != speaker_ids or grid.row_specs != row_specs:
        raise ValueError(
            "Qwen TTS speaker-grid logical axes do not match speaker_grid_manifest.jsonl."
        )
    manifest_path = speaker_grid_manifest_path(root)
    manifest_digest = file_sha256(manifest_path)
    return (
        {
            "snapshot": snapshot(root),
            "dataset_id": store.dataset_id,
            "sample_count": store.sample_count,
            "provenance": dict(store.provenance),
        },
        {
            "manifest_path": SPEAKER_GRID_MANIFEST_NAME,
            "manifest_sha256": manifest_digest,
            "source_count": len(grid.source_indices),
            "text_count": len(grid.text_roles),
            "speaker_count": len(grid.speaker_ids),
        },
    )


def apply(
    grid: SpeakerAudioGrid,
    *,
    root: Path,
    revision: str,
    split: str,
) -> SpeakerAudioGrid:
    """Apply one source selection while retaining complete text/speaker blocks."""

    manifest, source_indices, _audit = read(root, revision=revision, split=split)
    actual_store, actual_grid = identity(root, grid, split=split)
    _require_identity(manifest, actual_store, actual_grid)
    cells = grid.cells
    if not isinstance(cells, MapStyleABC):
        raise TypeError("Qwen TTS speaker-grid cells must be a MapStyleABC dataset.")

    positions = {source_index: index for index, source_index in enumerate(grid.source_indices)}
    selected_positions: list[int] = []
    previous = -1
    for source_index in source_indices:
        try:
            position = positions[source_index]
        except KeyError as error:
            raise ValueError(
                f"Qwen TTS grid selection contains unknown source index {source_index}."
            ) from error
        if position <= previous:
            raise ValueError(
                "Qwen TTS grid selection source indices must follow manifest order."
            )
        selected_positions.append(position)
        previous = position

    text_count = len(grid.text_roles)
    speaker_count = len(grid.speaker_ids)
    row_indices = tuple(
        position * text_count + text_offset
        for position in selected_positions
        for text_offset in range(text_count)
    )
    flat_indices = tuple(
        row_index * speaker_count + speaker_index
        for row_index in row_indices
        for speaker_index in range(speaker_count)
    )
    selected_cells = IndexSelection(cells, flat_indices)
    selected_rows = tuple(grid.row_specs[index] for index in row_indices)
    return SpeakerAudioGrid(
        selected_cells,
        grid.speaker_ids,
        text_ref=grid.text_ref,
        audio_ref=grid.audio_ref,
        row_specs=selected_rows,
    )


def read(
    root: Path,
    *,
    revision: str,
    split: str,
) -> tuple[SelectionManifest, tuple[int, ...], dict[str, Any]]:
    """Read and strictly validate a published grid source selection."""

    directory = selection_dir(root, revision, split)
    if not (directory / READY_FILE).is_file():
        raise FileNotFoundError(
            f"Qwen TTS grid selection {revision!r} for split {split!r} is not "
            f"published: {directory}"
        )
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
    if manifest["revision"] != revision:
        raise ValueError("Qwen TTS grid selection revision does not match its path.")
    if manifest["split"] != split:
        raise ValueError("Qwen TTS grid selection split does not match its path.")

    selected = manifest["selection"]
    selected_payload = (directory / selected["path"]).read_bytes()
    if hashlib.sha256(selected_payload).hexdigest() != selected["sha256"]:
        raise ValueError("Qwen TTS grid selection source indices checksum mismatch.")
    source_indices = validate_source_indices(json.loads(selected_payload))
    if len(source_indices) != selected["count"]:
        raise ValueError("Qwen TTS grid selection source count does not match its manifest.")

    audit_manifest = manifest["audit"]
    audit_payload = (directory / audit_manifest["path"]).read_bytes()
    if hashlib.sha256(audit_payload).hexdigest() != audit_manifest["sha256"]:
        raise ValueError("Qwen TTS grid selection audit checksum mismatch.")
    audit = json.loads(audit_payload)
    if not isinstance(audit, Mapping):
        raise TypeError("Qwen TTS grid selection audit must be a JSON object.")
    return manifest, source_indices, cast(dict[str, Any], dict(audit))


def validate_manifest(value: object) -> SelectionManifest:
    data = mapping(
        value,
        {
            "schema_version",
            "dataset",
            "revision",
            "split",
            "store",
            "grid",
            "policy",
            "selection",
            "audit",
        },
        "Qwen TTS grid selection manifest",
    )
    version = data["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("Qwen TTS grid selection schema_version mismatch.")
    if string(data["dataset"], "selection dataset") != "qwen_tts_speaker_grid":
        raise ValueError("Qwen TTS grid selection dataset mismatch.")
    revision = segment("revision", data["revision"])
    split = segment("split", data["split"])

    store_data = mapping(
        data["store"],
        {"snapshot", "dataset_id", "sample_count", "provenance"},
        "selection store",
    )
    store: StoreIdentity = {
        "snapshot": digest(store_data["snapshot"], "selection store snapshot"),
        "dataset_id": string(store_data["dataset_id"], "selection store dataset_id"),
        "sample_count": count(store_data["sample_count"], "selection store sample_count"),
        "provenance": provenance(store_data["provenance"]),
    }
    grid_data = mapping(
        data["grid"],
        {
            "manifest_path",
            "manifest_sha256",
            "source_count",
            "text_count",
            "speaker_count",
        },
        "selection grid",
    )
    manifest_path = string(grid_data["manifest_path"], "grid manifest path")
    if manifest_path != SPEAKER_GRID_MANIFEST_NAME:
        raise ValueError(
            f"grid manifest path must be {SPEAKER_GRID_MANIFEST_NAME!r}."
        )
    grid: GridIdentity = {
        "manifest_path": manifest_path,
        "manifest_sha256": digest(grid_data["manifest_sha256"], "grid manifest sha256"),
        "source_count": count(grid_data["source_count"], "grid source count"),
        "text_count": positive_count(grid_data["text_count"], "grid text count"),
        "speaker_count": positive_count(grid_data["speaker_count"], "grid speaker count"),
    }
    if store["sample_count"] != (
        grid["source_count"] * grid["text_count"] * grid["speaker_count"]
    ):
        raise ValueError("Qwen TTS grid selection dimensions do not match store sample_count.")

    policy = data["policy"]
    if not isinstance(policy, Mapping):
        raise TypeError("Qwen TTS grid selection policy must be a mapping.")
    selected = payload_identity(data["selection"], SOURCE_INDICES_FILE, with_count=True)
    if selected["count"] > grid["source_count"]:
        raise ValueError("Qwen TTS grid selection count exceeds grid source count.")
    audit = payload_identity(data["audit"], AUDIT_FILE, with_count=False)
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "qwen_tts_speaker_grid",
        "revision": revision,
        "split": split,
        "store": store,
        "grid": grid,
        "policy": cast(dict[str, Any], dict(policy)),
        "selection": cast(PayloadIdentity, selected),
        "audit": cast(AuditIdentity, audit),
    }


def validate_source_indices(value: object) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise TypeError("Qwen TTS grid source indices must be a JSON array.")
    output: list[int] = []
    seen: set[int] = set()
    for position, source_index in enumerate(value):
        if type(source_index) is not int:
            raise TypeError(f"source index {position} must be an integer.")
        if source_index < 0:
            raise ValueError(f"source index {position} must be non-negative.")
        if source_index in seen:
            raise ValueError("Qwen TTS grid source indices must not contain duplicates.")
        output.append(source_index)
        seen.add(source_index)
    return tuple(output)


def snapshot(root: Path) -> str:
    """Fingerprint the immutable anydataset manifests defining a store snapshot."""

    root = Path(root)
    read_store_manifest(root)
    paths = [root / "dataset.json", root / "samples.parquet"]
    paths.extend(sorted(root.glob("*/*/*/manifest.parquet")))
    digest_value = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest_value.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest_value.update(b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest_value.update(chunk)
        digest_value.update(b"\0")
    return digest_value.hexdigest()


def file_sha256(path: Path) -> str:
    digest_value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest_value.update(chunk)
    return digest_value.hexdigest()


def json_payload(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def segment(name: str, value: object) -> str:
    text = string(value, name)
    if _SEGMENT.fullmatch(text) is None:
        raise ValueError(f"{name} must be a safe path segment.")
    return text


def _require_identity(
    manifest: SelectionManifest,
    store: StoreIdentity,
    grid: GridIdentity,
) -> None:
    expected_store = manifest["store"]
    for field in ("dataset_id", "sample_count", "provenance"):
        if store[field] != expected_store[field]:
            raise ValueError(f"Qwen TTS grid selection store {field} mismatch.")
    if store["snapshot"] != expected_store["snapshot"]:
        raise ValueError("Qwen TTS grid selection does not match the store snapshot.")
    expected_grid = manifest["grid"]
    if grid["manifest_sha256"] != expected_grid["manifest_sha256"]:
        raise ValueError(
            "Qwen TTS grid selection does not match speaker_grid_manifest.jsonl."
        )
    for field in ("source_count", "text_count", "speaker_count"):
        if grid[field] != expected_grid[field]:
            raise ValueError(f"Qwen TTS grid selection {field} mismatch.")


def payload_identity(
    value: object,
    expected_path: str,
    *,
    with_count: bool,
) -> dict[str, Any]:
    fields = {"path", "sha256", "count"} if with_count else {"path", "sha256"}
    data = mapping(value, fields, f"{expected_path} identity")
    path = string(data["path"], f"{expected_path} path")
    if path != expected_path:
        raise ValueError(f"payload path must be {expected_path!r}.")
    result: dict[str, Any] = {
        "path": path,
        "sha256": digest(data["sha256"], f"{expected_path} sha256"),
    }
    if with_count:
        result["count"] = count(data["count"], f"{expected_path} count")
    return result


def mapping(value: object, keys: set[str], name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    actual = set(value)
    missing = keys - actual
    if missing:
        raise ValueError(f"{name} is missing field {min(missing)!r}.")
    extra = actual - keys
    if extra:
        raise ValueError(f"{name} has unsupported field {min(extra)!r}.")
    return cast(Mapping[str, object], value)


def string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    return value


def digest(value: object, name: str) -> str:
    text = string(value, name)
    if _DIGEST.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
    return text


def count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise TypeError(f"{name} must be a non-negative integer.")
    return value


def positive_count(value: object, name: str) -> int:
    resolved = count(value, name)
    if resolved == 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def provenance(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError("selection store provenance must be a mapping.")
    output: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError("selection store provenance keys must be non-empty strings.")
        output[key] = string(item, f"selection store provenance {key!r}")
    return output


__all__ = [
    "AUDIT_FILE",
    "MANIFEST_FILE",
    "READY_FILE",
    "SCHEMA_VERSION",
    "SOURCE_INDICES_FILE",
    "SelectionManifest",
    "apply",
    "file_sha256",
    "identity",
    "json_payload",
    "read",
    "segment",
    "selection_dir",
    "snapshot",
    "validate_manifest",
    "validate_source_indices",
]
