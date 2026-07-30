"""Read immutable WMT19 TTS selections bound to one physical store view."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict, cast

from anydataset.dataset import IndexSelection, MapStyleABC
from anydataset.store.reader import read_store_manifest

SCHEMA_VERSION = 1
INDICES_FILE = "indices.json"
MANIFEST_FILE = "manifest.json"
READY_FILE = ".ready"
SELECTIONS_DIR = "selections"

_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class StoreManifest(TypedDict):
    snapshot: str
    dataset_id: str
    sample_count: int
    provenance: dict[str, str]


class IndexManifest(TypedDict):
    path: str
    count: int
    sha256: str


class SelectionManifest(TypedDict):
    schema_version: int
    dataset: str
    store_dir: str
    revision: str
    split: str
    store: StoreManifest
    policy: dict[str, Any]
    selection: IndexManifest


def selection_dir(root: Path, store_dir: str, revision: str, split: str) -> Path:
    """Return the immutable artifact directory for one store-view selection."""

    return (
        Path(root)
        / SELECTIONS_DIR
        / _segment("store_dir", store_dir)
        / _segment("revision", revision)
        / _segment("split", split)
    )


def load(
    dataset: MapStyleABC,
    *,
    root: Path,
    store_dir: str,
    revision: str,
    split: str,
) -> IndexSelection:
    """Apply a published selection to the exact store view it was built from."""

    root = Path(root)
    manifest, indices = read(
        root,
        store_dir=store_dir,
        revision=revision,
        split=split,
    )
    selected_root = root / store_dir
    actual = read_store_manifest(selected_root)
    expected = manifest["store"]
    if actual.split != split:
        raise ValueError(
            f"WMT19 store {store_dir!r} split {actual.split!r} does not match {split!r}."
        )
    if actual.dataset_id != expected["dataset_id"]:
        raise ValueError("WMT19 selection store dataset_id mismatch.")
    if actual.sample_count != expected["sample_count"]:
        raise ValueError("WMT19 selection store sample_count mismatch.")
    if dict(actual.provenance) != expected["provenance"]:
        raise ValueError("WMT19 selection store provenance mismatch.")
    if snapshot(selected_root) != expected["snapshot"]:
        raise ValueError("WMT19 selection does not match the selected store snapshot.")
    if len(dataset) != actual.sample_count:
        raise ValueError("WMT19 logical dataset length does not match its store manifest.")
    return IndexSelection(dataset, indices)


def read(
    root: Path,
    *,
    store_dir: str,
    revision: str,
    split: str,
) -> tuple[SelectionManifest, tuple[int, ...]]:
    """Read and strictly validate one published selection artifact."""

    directory = selection_dir(root, store_dir, revision, split)
    if not (directory / READY_FILE).is_file():
        raise FileNotFoundError(
            f"WMT19 selection {revision!r} for store {store_dir!r} and split "
            f"{split!r} is not published: {directory}"
        )
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = validate_manifest(value)
    if manifest["store_dir"] != store_dir:
        raise ValueError("WMT19 selection manifest store_dir does not match its path.")
    if manifest["revision"] != revision:
        raise ValueError("WMT19 selection manifest revision does not match its path.")
    if manifest["split"] != split:
        raise ValueError("WMT19 selection manifest split does not match its path.")

    index_manifest = manifest["selection"]
    indices_path = directory / index_manifest["path"]
    payload = indices_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != index_manifest["sha256"]:
        raise ValueError("WMT19 selection indices checksum mismatch.")
    indices = _indices(json.loads(payload), manifest["store"]["sample_count"])
    if len(indices) != index_manifest["count"]:
        raise ValueError("WMT19 selection index count does not match its manifest.")
    return manifest, indices


def validate_manifest(value: object) -> SelectionManifest:
    """Validate and return the strict selection manifest shape."""

    data = _mapping(
        value,
        {
            "schema_version",
            "dataset",
            "store_dir",
            "revision",
            "split",
            "store",
            "policy",
            "selection",
        },
        "selection manifest",
    )
    version = data["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("WMT19 selection manifest schema_version mismatch.")
    if _string(data["dataset"], "selection dataset") != "wmt19_tts":
        raise ValueError("WMT19 selection manifest dataset mismatch.")
    store_dir = _segment("store_dir", data["store_dir"])
    revision = _segment("revision", data["revision"])
    split = _segment("split", data["split"])

    store = _mapping(
        data["store"],
        {"snapshot", "dataset_id", "sample_count", "provenance"},
        "selection store",
    )
    store_snapshot = _digest(store["snapshot"], "selection store snapshot")
    dataset_id = _string(store["dataset_id"], "selection store dataset_id")
    sample_count = _count(store["sample_count"], "selection store sample_count")
    provenance = _provenance(store["provenance"])

    selected = _mapping(
        data["selection"],
        {"path", "count", "sha256"},
        "selection indices",
    )
    path = _string(selected["path"], "selection indices path")
    if path != INDICES_FILE:
        raise ValueError(f"selection indices path must be {INDICES_FILE!r}.")
    selected_count = _count(selected["count"], "selection index count")
    if selected_count > sample_count:
        raise ValueError("selection index count exceeds the store sample count.")
    selected_digest = _digest(selected["sha256"], "selection indices sha256")

    policy = data["policy"]
    if not isinstance(policy, Mapping):
        raise TypeError("selection policy must be a mapping.")
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": "wmt19_tts",
        "store_dir": store_dir,
        "revision": revision,
        "split": split,
        "store": {
            "snapshot": store_snapshot,
            "dataset_id": dataset_id,
            "sample_count": sample_count,
            "provenance": provenance,
        },
        "policy": cast(dict[str, Any], dict(policy)),
        "selection": {
            "path": INDICES_FILE,
            "count": selected_count,
            "sha256": selected_digest,
        },
    }


def snapshot(root: Path) -> str:
    """Fingerprint the immutable manifests that define one store snapshot."""

    root = Path(root)
    read_store_manifest(root)
    paths = [root / "dataset.json", root / "samples.parquet"]
    paths.extend(sorted(root.glob("*/*/*/manifest.parquet")))
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def snapshot_id(store_dir: str, value: str) -> str:
    """Return a semantic identity for one immutable WMT19 store snapshot."""

    return f"wmt19_tts-{_segment('store_dir', store_dir)}-{_digest(value, 'snapshot')}"


def _indices(value: object, sample_count: int) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise TypeError("WMT19 selection indices must be a JSON array.")
    output: list[int] = []
    previous = -1
    for position, index in enumerate(value):
        if type(index) is not int:
            raise TypeError(f"WMT19 selection index {position} must be an integer.")
        if index <= previous:
            raise ValueError("WMT19 selection indices must be strictly increasing.")
        if index >= sample_count:
            raise ValueError("WMT19 selection index exceeds the store sample count.")
        output.append(index)
        previous = index
    return tuple(output)


def _provenance(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError("selection store provenance must be a mapping.")
    output: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError("selection store provenance keys must be non-empty strings.")
        output[key] = _string(item, f"selection store provenance {key!r}")
    return output


def _mapping(value: object, keys: set[str], name: str) -> Mapping[str, object]:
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


def _string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} must be a non-empty string.")
    return value


def _segment(name: str, value: object) -> str:
    text = _string(value, name)
    if _SEGMENT.fullmatch(text) is None:
        raise ValueError(f"{name} must be a safe path segment.")
    return text


def _digest(value: object, name: str) -> str:
    text = _string(value, name)
    if _DIGEST.fullmatch(text) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
    return text


def _count(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise TypeError(f"{name} must be a non-negative integer.")
    return value


__all__ = [
    "INDICES_FILE",
    "MANIFEST_FILE",
    "READY_FILE",
    "SCHEMA_VERSION",
    "SelectionManifest",
    "load",
    "read",
    "selection_dir",
    "snapshot",
    "snapshot_id",
    "validate_manifest",
]
