"""Append-only sharded storage for cached GLM encoder 50 Hz layer states.

Written alongside Emilia original-waveform pre-VQ materialization so layer-aux
training can skip live Whisper FE + encoder and read teacher layers by sample ID.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from anytrain.audio.codec.shards import (
    ShardWriter,
    atomic_json,
    read_index,
)
from torch import Tensor

from ._concat_shard_cache import ConcatShardCache

MANIFEST_NAME = "manifest.json"
INDEX_NAME = "index.jsonl"
SHARD_DIRECTORY = "shards"
ARTIFACT_SCHEMA = "zhuyin-glm4-teacher-layers-v1"
STORAGE_FORMAT = "torch-concatenated-shard-v1"
_FEATURE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class TeacherLayerTarget:
    """One sample's unpadded 50 Hz teacher layers keyed by 1-indexed depth."""

    sample_id: str
    layers: Mapping[int, Tensor]
    layer_length: int

    def __post_init__(self) -> None:
        _sample_id(self.sample_id)
        length = _positive_integer(self.layer_length, "layer_length")
        if not self.layers:
            raise ValueError("layers must not be empty.")
        feature_dim: int | None = None
        for layer_id, value in self.layers.items():
            _positive_integer(layer_id, "layer_id")
            if not isinstance(value, Tensor) or value.ndim != 2:
                raise ValueError(f"layer {layer_id} must have shape [time, feature].")
            if value.shape[0] != length:
                raise ValueError(f"layer {layer_id} time must equal layer_length.")
            if value.shape[1] <= 0:
                raise ValueError(f"layer {layer_id} feature dimension must be positive.")
            if feature_dim is None:
                feature_dim = int(value.shape[1])
            elif int(value.shape[1]) != feature_dim:
                raise ValueError("all teacher layers must share the feature dimension.")
            if not value.is_floating_point() or value.is_complex():
                raise TypeError(f"layer {layer_id} must use a real floating-point dtype.")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"layer {layer_id} contains NaN or infinity.")


@dataclass(frozen=True)
class TeacherLayerAppendRecord:
    """One sample plus extraction evidence for the append-only index."""

    target: TeacherLayerTarget
    source_index: int
    semantic_length: int

    def __post_init__(self) -> None:
        _non_negative_integer(self.source_index, "source_index")
        _positive_integer(self.semantic_length, "semantic_length")


@dataclass(frozen=True)
class TeacherLayerMaterializationStatus:
    """Committed prefix coverage for one teacher-layer artifact root."""

    output_dir: Path
    available_source_samples: int
    completed_samples: int
    sealed: bool

    @property
    def pending_samples(self) -> int:
        return max(self.available_source_samples - self.completed_samples, 0)

    def to_dict(self) -> dict[str, object]:
        return {
            "output_dir": str(self.output_dir),
            "available_source_samples": self.available_source_samples,
            "completed_samples": self.completed_samples,
            "pending_samples": self.pending_samples,
            "sealed": self.sealed,
        }


class TeacherLayerStore:
    """Read-only sample-ID adapter over committed teacher-layer shards."""

    def __init__(self, root: str | Path, *, limit: int | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.manifest = _read_manifest(self.root / MANIFEST_NAME)
        self.layer_ids = tuple(
            int(value)
            for value in self.manifest["layers"]["ids"]  # type: ignore[index]
        )
        self._rows = read_index(self.root / INDEX_NAME)
        if limit is not None:
            if type(limit) is not int or not 0 <= limit <= len(self._rows):
                raise ValueError("reader prefix must be within the committed index.")
            self._rows = self._rows[:limit]
        self._by_id: dict[str, Mapping[str, object]] = {}
        for row in self._rows:
            sample_id = _sample_id(row.get("sample_id"))
            if sample_id in self._by_id:
                raise ValueError(f"duplicate teacher-layer sample_id {sample_id!r}.")
            self._by_id[sample_id] = row
        self._shard_cache = ConcatShardCache()
        self._expected_keys = frozenset(
            {f"layer_{layer_id}" for layer_id in self.layer_ids} | {"offsets", "lengths"}
        )

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and sample_id in self._by_id

    def get(self, sample_id: str) -> TeacherLayerTarget:
        resolved = _sample_id(sample_id)
        try:
            row = self._by_id[resolved]
        except KeyError as exc:
            raise KeyError(f"teacher-layer artifact has no sample_id {resolved!r}.") from exc
        shard = self._load_shard(row)
        offset = _non_negative_integer(row.get("offset"), "index offset")
        length = _positive_integer(row.get("layer_length"), "index layer_length")
        boundaries = (shard["offsets"][:-1] == offset) & (shard["lengths"] == length)
        if not bool(boundaries.any()):
            raise ValueError(
                "teacher-layer index offset/length does not identify one complete shard record."
            )
        layers = {
            layer_id: shard[f"layer_{layer_id}"][offset : offset + length].clone()
            for layer_id in self.layer_ids
        }
        return TeacherLayerTarget(resolved, layers, length)

    def _load_shard(self, row: Mapping[str, object]) -> Mapping[str, Tensor]:
        relative = row.get("shard")
        if not isinstance(relative, str) or not relative:
            raise ValueError("teacher-layer index shard path must be a non-empty string.")
        return self._shard_cache.get(
            self.root / relative,
            expected_keys=self._expected_keys,
            validate=lambda payload: _validate_shard(payload, self.layer_ids),
        )


class TeacherLayerWriter(ShardWriter):
    """Exclusive append-only writer for one teacher-layer artifact root."""

    def __init__(self, root: str | Path, manifest: Mapping[str, object]) -> None:
        super().__init__(root)
        try:
            _validate_manifest(manifest)
            self.manifest = _initialize_manifest(self.root, manifest)
            self.layer_ids = tuple(
                int(value)
                for value in self.manifest["layers"]["ids"]  # type: ignore[index]
            )
        except BaseException:
            self.close()
            raise

    def append(self, records: Sequence[TeacherLayerAppendRecord]) -> None:
        if not records:
            raise ValueError("teacher-layer append records must not be empty.")
        feature_dtype_name = self.manifest["feature"]["dtype"]  # type: ignore[index]
        feature_dtype = _FEATURE_DTYPES[feature_dtype_name]
        feature_dim = _positive_integer(
            self.manifest["feature"]["dimension"],  # type: ignore[index]
            "manifest feature dimension",
        )
        normalized: list[TeacherLayerAppendRecord] = []
        for position, record in enumerate(records):
            if not isinstance(record, TeacherLayerAppendRecord):
                raise TypeError("teacher-layer writer accepts TeacherLayerAppendRecord values.")
            expected_index = self._next_source_index + position
            if record.source_index != expected_index:
                raise ValueError(
                    "teacher-layer append must extend the contiguous source prefix: "
                    f"expected source_index={expected_index}, got {record.source_index}."
                )
            if record.target.sample_id in self._sample_ids:
                raise ValueError(
                    f"teacher-layer sample_id {record.target.sample_id!r} is already committed."
                )
            if tuple(sorted(record.target.layers)) != tuple(sorted(self.layer_ids)):
                raise ValueError(
                    f"record layers {sorted(record.target.layers)} do not match "
                    f"manifest layer ids {list(self.layer_ids)}."
                )
            stored = {
                layer_id: value.detach().to(dtype=feature_dtype, device="cpu").contiguous()
                for layer_id, value in record.target.layers.items()
            }
            for layer_id, value in stored.items():
                if value.shape[1] != feature_dim:
                    raise ValueError(
                        f"layer {layer_id} feature dimension must be {feature_dim}, "
                        f"got {value.shape[1]}."
                    )
            normalized.append(
                TeacherLayerAppendRecord(
                    target=TeacherLayerTarget(
                        record.target.sample_id,
                        stored,
                        record.target.layer_length,
                    ),
                    source_index=record.source_index,
                    semantic_length=record.semantic_length,
                )
            )

        lengths = torch.tensor(
            [record.target.layer_length for record in normalized],
            dtype=torch.long,
        )
        offsets = torch.cat(
            (torch.zeros(1, dtype=torch.long), lengths.cumsum(dim=0)),
            dim=0,
        )
        payload: dict[str, Tensor] = {
            "offsets": offsets,
            "lengths": lengths,
        }
        for layer_id in self.layer_ids:
            payload[f"layer_{layer_id}"] = torch.cat(
                [record.target.layers[layer_id] for record in normalized],
                dim=0,
            )
        _validate_shard(payload, self.layer_ids)
        relative, shard_sha = self.write_shard(payload)
        index_rows = []
        for position, record in enumerate(normalized):
            index_rows.append(
                {
                    "sample_id": record.target.sample_id,
                    "source_index": record.source_index,
                    "shard": relative,
                    "shard_sha256": shard_sha,
                    "offset": int(offsets[position].item()),
                    "layer_length": record.target.layer_length,
                    "semantic_length": record.semantic_length,
                }
            )
        self.commit(index_rows)

    def __enter__(self) -> TeacherLayerWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def _initialize_manifest(
    root: Path,
    candidate: Mapping[str, object],
) -> Mapping[str, object]:
    path = root / MANIFEST_NAME
    if path.is_file():
        existing = _read_manifest(path)
        if _manifest_identity(existing) != _manifest_identity(candidate):
            raise ValueError("existing teacher-layer artifact manifest identity differs.")
        return existing
    atomic_json(path, candidate)
    return _read_manifest(path)


def _manifest_identity(value: Mapping[str, object]) -> object:
    # Ignore writer provenance so tooling-only source edits can resume.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    if isinstance(normalized, dict):
        normalized.pop("materializer", None)
    return normalized


def _validate_manifest(value: Mapping[str, object]) -> None:
    if not isinstance(value, Mapping) or value.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"teacher-layer manifest schema must be {ARTIFACT_SCHEMA!r}.")
    layers = value.get("layers")
    if not isinstance(layers, Mapping):
        raise ValueError("teacher-layer manifest requires a layers mapping.")
    ids = layers.get("ids")
    if not isinstance(ids, list) or not ids:
        raise ValueError("teacher-layer layers.ids must be a non-empty list.")
    parsed = tuple(int(item) for item in ids)
    if tuple(sorted(set(parsed))) != tuple(sorted(parsed)):
        raise ValueError("teacher-layer layers.ids must be unique.")
    if any(item <= 0 for item in parsed):
        raise ValueError("teacher-layer layers.ids must be positive.")
    feature = value.get("feature")
    if not isinstance(feature, Mapping):
        raise ValueError("teacher-layer manifest requires a feature mapping.")
    if feature.get("dtype") not in _FEATURE_DTYPES:
        raise ValueError("teacher-layer feature dtype must be float32, float16, or bfloat16.")
    _positive_integer(feature.get("dimension"), "feature dimension")
    storage = value.get("storage")
    if not isinstance(storage, Mapping):
        raise ValueError("teacher-layer manifest requires a storage mapping.")
    if storage.get("format") != STORAGE_FORMAT or storage.get("append_only") is not True:
        raise ValueError("teacher-layer storage must use the append-only sharded contract.")
    json.dumps(value, allow_nan=False)


def _read_manifest(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"teacher-layer manifest does not exist: {path}.") from exc
    if not isinstance(value, Mapping):
        raise ValueError("teacher-layer manifest must contain a JSON object.")
    _validate_manifest(value)
    return value


def _validate_shard(payload: Mapping[str, Tensor], layer_ids: Sequence[int]) -> None:
    expected = frozenset({f"layer_{layer_id}" for layer_id in layer_ids} | {"offsets", "lengths"})
    if frozenset(payload) != expected:
        raise ValueError(f"teacher-layer shard keys must be {sorted(expected)}.")
    lengths = payload["lengths"]
    offsets = payload["offsets"]
    if lengths.ndim != 1 or offsets.ndim != 1:
        raise ValueError("teacher-layer offsets/lengths must be 1-D.")
    if offsets.numel() != lengths.numel() + 1:
        raise ValueError("teacher-layer offsets must be one longer than lengths.")
    total = int(lengths.sum().item())
    for layer_id in layer_ids:
        features = payload[f"layer_{layer_id}"]
        if features.ndim != 2 or features.shape[0] != total:
            raise ValueError(f"layer_{layer_id} must concatenate to sum(lengths) frames.")


def _sample_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("sample_id must be a non-empty string.")
    return value


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _non_negative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


__all__ = [
    "ARTIFACT_SCHEMA",
    "INDEX_NAME",
    "MANIFEST_NAME",
    "STORAGE_FORMAT",
    "TeacherLayerAppendRecord",
    "TeacherLayerMaterializationStatus",
    "TeacherLayerStore",
    "TeacherLayerTarget",
    "TeacherLayerWriter",
]
