"""Read immutable source selections for one WMT19 Qwen-TTS speaker grid."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict, cast

from anydataset.store import inspect_store
from anydataset.store.manifest.schema import SampleManifestEntry
from anydataset.types import AudioMeta, AudioView, Modality

from zhuyin.datasets.wmt19._qwen_speaker_grid import LoadedQwenSpeakerGrid
from zhuyin.datasets.wmt19._qwen_tts_resource import (
    SPEAKER_GRID_MANIFEST_NAME,
    load_speaker_grid_manifest,
    speaker_grid_manifest_path,
)

SCHEMA_VERSION = 2
SOURCES_FILE = "sources.json"
AUDIT_FILE = "audit.json"
MANIFEST_FILE = "manifest.json"
READY_FILE = ".ready"
# Hidden so anydataset's role/modality/view discovery cannot treat artifacts as views.
SELECTIONS_DIR = ".selections"

_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class StoreIdentity(TypedDict):
    universe_id: str
    dataset_id: str
    sample_count: int
    provenance: dict[str, str]
    audio_views: list[str]


class GridIdentity(TypedDict):
    manifest_path: str
    manifest_sha256: str
    source_count: int
    text_count: int
    speaker_count: int
    source_lineage_sha256: str
    duration_sha256: str


class SourceIdentity(TypedDict):
    source_index: int
    sample_ids: list[str]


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
    grid: LoadedQwenSpeakerGrid,
    *,
    split: str,
) -> tuple[StoreIdentity, GridIdentity, tuple[SourceIdentity, ...]]:
    """Describe the opened logical universe and its speaker-grid lineage."""

    root = Path(root)
    store = inspect_store(root)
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
    universe_id = grid.cells.universe_id()
    if universe_id is None:
        raise ValueError(
            "Qwen TTS speaker-grid store does not expose a logical universe identity."
        )
    sources = source_identities(grid)
    durations = duration_identity(grid)
    return (
        {
            "universe_id": universe_id,
            "dataset_id": store.dataset_id,
            "sample_count": store.sample_count,
            "provenance": dict(store.provenance),
            "audio_views": sorted(
                view.value
                for _role, modality, view in store.views
                if modality is Modality.AUDIO
            ),
        },
        {
            "manifest_path": SPEAKER_GRID_MANIFEST_NAME,
            "manifest_sha256": manifest_digest,
            "source_count": len(grid.source_indices),
            "text_count": len(grid.text_roles),
            "speaker_count": len(grid.speaker_ids),
            "source_lineage_sha256": hashlib.sha256(json_payload(sources)).hexdigest(),
            "duration_sha256": hashlib.sha256(json_payload(durations)).hexdigest(),
        },
        sources,
    )


def apply(
    grid: LoadedQwenSpeakerGrid,
    *,
    root: Path,
    revision: str,
    split: str,
) -> LoadedQwenSpeakerGrid:
    """Apply one source selection while retaining complete text/speaker blocks."""

    manifest, selected_sources, _audit = read(root, revision=revision, split=split)
    actual_store, actual_grid, actual_sources = identity(root, grid, split=split)
    validate_target(manifest, actual_store, actual_grid)
    return grid.subset(rebase_sources(selected_sources, actual_sources))


def read(
    root: Path,
    *,
    revision: str,
    split: str,
) -> tuple[SelectionManifest, tuple[SourceIdentity, ...], dict[str, Any]]:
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
        raise ValueError("Qwen TTS grid selection sources checksum mismatch.")
    sources = validate_sources(json.loads(selected_payload))
    if len(sources) != selected["count"]:
        raise ValueError("Qwen TTS grid selection source count does not match its manifest.")

    audit_manifest = manifest["audit"]
    audit_payload = (directory / audit_manifest["path"]).read_bytes()
    if hashlib.sha256(audit_payload).hexdigest() != audit_manifest["sha256"]:
        raise ValueError("Qwen TTS grid selection audit checksum mismatch.")
    audit = json.loads(audit_payload)
    if not isinstance(audit, Mapping):
        raise TypeError("Qwen TTS grid selection audit must be a JSON object.")
    return manifest, sources, cast(dict[str, Any], dict(audit))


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
    if type(version) is int and version == 1:
        raise ValueError(
            "Qwen TTS grid selection schema_version 1 cannot be loaded or overwritten; "
            "publish schema_version 2 under a new revision."
        )
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported Qwen TTS grid selection schema_version {version!r}; "
            f"expected {SCHEMA_VERSION}."
        )
    if string(data["dataset"], "selection dataset") != "qwen_tts_speaker_grid":
        raise ValueError("Qwen TTS grid selection dataset mismatch.")
    revision = segment("revision", data["revision"])
    split = segment("split", data["split"])

    store_data = mapping(
        data["store"],
        {"universe_id", "dataset_id", "sample_count", "provenance", "audio_views"},
        "selection store",
    )
    store: StoreIdentity = {
        "universe_id": string(store_data["universe_id"], "selection store universe_id"),
        "dataset_id": string(store_data["dataset_id"], "selection store dataset_id"),
        "sample_count": count(store_data["sample_count"], "selection store sample_count"),
        "provenance": provenance(store_data["provenance"]),
        "audio_views": audio_views(store_data["audio_views"]),
    }
    validate_waveform_store(store)
    grid_data = mapping(
        data["grid"],
        {
            "manifest_path",
            "manifest_sha256",
            "source_count",
            "text_count",
            "speaker_count",
            "source_lineage_sha256",
            "duration_sha256",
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
        "source_lineage_sha256": digest(
            grid_data["source_lineage_sha256"], "grid source lineage sha256"
        ),
        "duration_sha256": digest(
            grid_data["duration_sha256"], "grid duration sha256"
        ),
    }
    if store["sample_count"] != (
        grid["source_count"] * grid["text_count"] * grid["speaker_count"]
    ):
        raise ValueError("Qwen TTS grid selection dimensions do not match store sample_count.")

    policy = data["policy"]
    if not isinstance(policy, Mapping):
        raise TypeError("Qwen TTS grid selection policy must be a mapping.")
    selected = payload_identity(data["selection"], SOURCES_FILE, with_count=True)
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


def source_identities(grid: LoadedQwenSpeakerGrid) -> tuple[SourceIdentity, ...]:
    """Return ordered source rectangles using AnyDataset sample lineage."""

    cells_per_source = len(grid.text_roles) * len(grid.speaker_ids)
    output: list[SourceIdentity] = []
    seen: set[str] = set()
    for position, source_index in enumerate(grid.source_indices):
        start = position * cells_per_source
        sample_ids = [
            grid.cells.sample_id(start + offset) for offset in range(cells_per_source)
        ]
        duplicates = seen.intersection(sample_ids)
        if duplicates:
            raise ValueError(
                f"Qwen TTS grid sample id {min(duplicates)!r} belongs to multiple sources."
            )
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError(
                f"Qwen TTS grid source {source_index} contains duplicate sample ids."
            )
        seen.update(sample_ids)
        output.append({"source_index": source_index, "sample_ids": sample_ids})
    return tuple(output)


def duration_identity(grid: LoadedQwenSpeakerGrid) -> tuple[tuple[str, float], ...]:
    """Return ordered sample lineage and canonical duration metadata."""

    return tuple(
        (grid.cells.sample_id(index), duration_seconds(grid, index))
        for index in range(len(grid.cells))
    )


def duration_seconds(grid: LoadedQwenSpeakerGrid, index: int) -> float:
    """Read and validate one grid cell duration without loading its payload."""

    value = grid.cells.cost_row(index)
    if not isinstance(value, SampleManifestEntry):
        raise TypeError(
            f"Qwen TTS grid cost_row({index}) must return SampleManifestEntry."
        )
    entry = value.item(grid.audio_ref)
    if entry is None:
        raise ValueError(f"Qwen TTS grid cell {index} is missing audio metadata.")
    raw = entry[1].get(AudioMeta.DURATION.value)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(
            f"Qwen TTS grid cell {index} AudioMeta.DURATION must be numeric."
        )
    duration = float(raw)
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError(
            f"Qwen TTS grid cell {index} AudioMeta.DURATION must be finite and non-negative."
        )
    return duration


def validate_source_indices(value: object) -> tuple[int, ...]:
    """Validate source positions supplied by the WMT19 selection workflow."""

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


def validate_sources(value: object) -> tuple[SourceIdentity, ...]:
    if not isinstance(value, list):
        raise TypeError("Qwen TTS grid sources must be a JSON array.")
    output: list[SourceIdentity] = []
    source_indices: set[int] = set()
    sample_ids: set[str] = set()
    for position, raw in enumerate(value):
        data = mapping(raw, {"source_index", "sample_ids"}, f"source {position}")
        source_index = count(data["source_index"], f"source {position} index")
        if source_index in source_indices:
            raise ValueError("Qwen TTS grid sources must not contain duplicate indices.")
        raw_sample_ids = data["sample_ids"]
        if not isinstance(raw_sample_ids, list) or not raw_sample_ids:
            raise TypeError(f"source {position} sample_ids must be a non-empty JSON array.")
        resolved = [
            string(sample_id, f"source {position} sample id")
            for sample_id in raw_sample_ids
        ]
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"source {position} sample_ids must be unique.")
        duplicates = sample_ids.intersection(resolved)
        if duplicates:
            raise ValueError(
                f"sample id {min(duplicates)!r} belongs to multiple selected sources."
            )
        source_indices.add(source_index)
        sample_ids.update(resolved)
        output.append({"source_index": source_index, "sample_ids": resolved})
    return tuple(output)


def rebase_sources(
    selected: tuple[SourceIdentity, ...],
    available: tuple[SourceIdentity, ...],
) -> tuple[int, ...]:
    """Project source membership onto the current opened grid by sample lineage."""

    positions = {tuple(source["sample_ids"]): source["source_index"] for source in available}
    output: list[int] = []
    for source in selected:
        sample_ids = tuple(source["sample_ids"])
        try:
            source_index = positions[sample_ids]
        except KeyError as error:
            raise ValueError(
                f"Qwen TTS grid is missing selected source lineage {sample_ids[0]!r}."
            ) from error
        output.append(source_index)
    return tuple(output)


def file_sha256(path: Path) -> str:
    digest_value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest_value.update(chunk)
    return digest_value.hexdigest()


def json_payload(value: object) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def segment(name: str, value: object) -> str:
    text = string(value, name)
    if _SEGMENT.fullmatch(text) is None:
        raise ValueError(f"{name} must be a safe path segment.")
    return text


def validate_waveform_store(store: StoreIdentity) -> None:
    """Require the canonical waveform/file view that owns grid selections."""

    if store["audio_views"] not in ([AudioView.FILE.value], [AudioView.WAVEFORM.value]):
        raise ValueError(
            "Qwen TTS grid selections can only be published from a canonical "
            "waveform/file store."
        )


def validate_target(
    manifest: SelectionManifest,
    store: StoreIdentity,
    grid: GridIdentity,
) -> None:
    """Require the canonical source universe or one direct tokenizer child."""

    source_universe = manifest["store"]["universe_id"]
    if store["universe_id"] != source_universe:
        if not is_direct_child(manifest, store):
            raise ValueError(
                "Qwen TTS grid selection target is neither its canonical waveform "
                "universe nor a direct tokenizer child."
            )
    elif store["audio_views"] != manifest["store"]["audio_views"]:
        raise ValueError(
            "Qwen TTS grid selection exact universe exposes a different audio view."
        )
    if store["sample_count"] != manifest["store"]["sample_count"]:
        raise ValueError("Qwen TTS grid selection store sample_count mismatch.")
    expected_grid = manifest["grid"]
    if grid["manifest_sha256"] != expected_grid["manifest_sha256"]:
        raise ValueError(
            "Qwen TTS grid selection does not match speaker_grid_manifest.jsonl."
        )
    for field in (
        "source_count",
        "text_count",
        "speaker_count",
        "source_lineage_sha256",
        "duration_sha256",
    ):
        if grid[field] != expected_grid[field]:
            raise ValueError(f"Qwen TTS grid selection {field} mismatch.")


def is_direct_child(manifest: SelectionManifest, store: StoreIdentity) -> bool:
    tokenizer_views = {
        AudioView.BICODEC.value,
        AudioView.GLM4.value,
        AudioView.LONGCAT.value,
    }
    return (
        store["universe_id"] != manifest["store"]["universe_id"]
        and store["provenance"].get("input_id")
        == manifest["store"]["universe_id"]
        and len(store["audio_views"]) == 1
        and store["audio_views"][0] in tokenizer_views
    )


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


def audio_views(value: object) -> list[str]:
    if not isinstance(value, list) or not value:
        raise TypeError("selection store audio_views must be a non-empty JSON array.")
    output = [string(item, "selection store audio view") for item in value]
    if output != sorted(set(output)):
        raise ValueError("selection store audio_views must be sorted and unique.")
    known = {view.value for view in AudioView}
    unknown = set(output) - known
    if unknown:
        raise ValueError(f"unknown selection store audio view {min(unknown)!r}.")
    return output


__all__ = [
    "AUDIT_FILE",
    "MANIFEST_FILE",
    "READY_FILE",
    "SCHEMA_VERSION",
    "SOURCES_FILE",
    "SourceIdentity",
    "SelectionManifest",
    "apply",
    "duration_identity",
    "duration_seconds",
    "file_sha256",
    "identity",
    "is_direct_child",
    "json_payload",
    "read",
    "segment",
    "selection_dir",
    "rebase_sources",
    "source_identities",
    "validate_manifest",
    "validate_source_indices",
    "validate_sources",
    "validate_target",
    "validate_waveform_store",
]
