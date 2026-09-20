"""Append-only sharded storage for GLM-4 Whisper input_features."""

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
ARTIFACT_SCHEMA = "zhuyin-glm4-input-features-v1"
STORAGE_FORMAT = "torch-concatenated-shard-v1"
_FEATURE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_SHARD_KEYS = frozenset({"input_features", "offsets", "lengths"})


@dataclass(frozen=True)
class GLM4InputFeatures:
    """One logical Whisper mel sample resolved by stable source sample ID."""

    sample_id: str
    input_features: Tensor
    feature_length: int

    def __post_init__(self) -> None:
        _sample_id(self.sample_id)
        features = self.input_features
        if not isinstance(features, Tensor) or features.ndim != 2:
            raise ValueError("input_features must have shape [mel_bins, time].")
        if not features.is_floating_point() or features.is_complex():
            raise TypeError("input_features must be real floating-point values.")
        length = _positive_integer(self.feature_length, "feature_length")
        if features.shape[1] != length:
            raise ValueError("input_features time dimension must equal feature_length.")
        if features.shape[0] <= 0:
            raise ValueError("input_features mel dimension must be positive.")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("input_features contain NaN or infinity.")


@dataclass(frozen=True)
class GLM4InputFeaturesAppendRecord:
    """One trimmed mel row plus extraction evidence for the append-only index."""

    features: GLM4InputFeatures
    source_index: int
    semantic_length: int

    def __post_init__(self) -> None:
        _non_negative_integer(self.source_index, "source_index")
        _positive_integer(self.semantic_length, "semantic_length")


@dataclass(frozen=True)
class GLM4InputFeaturesIndexRecord:
    """Public audit metadata for one indexed logical sample."""

    sample_id: str
    source_index: int
    semantic_length: int
    feature_length: int


@dataclass(frozen=True)
class GLM4InputFeaturesMaterializationStatus:
    """Committed prefix coverage for one input-features artifact root."""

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


class GLM4InputFeaturesStore:
    """Read-only sample-ID adapter over a committed input-features prefix."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.manifest = _read_manifest(self.root / MANIFEST_NAME)
        self._rows = read_index(self.root / INDEX_NAME)
        self._by_id: dict[str, Mapping[str, object]] = {}
        for row in self._rows:
            sample_id = _sample_id(row.get("sample_id"))
            if sample_id in self._by_id:
                raise ValueError(f"duplicate input-features sample_id {sample_id!r}.")
            self._by_id[sample_id] = row
        self._shard_cache = ConcatShardCache()

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and sample_id in self._by_id

    def get(self, sample_id: str) -> GLM4InputFeatures:
        resolved = _sample_id(sample_id)
        try:
            row = self._by_id[resolved]
        except KeyError as exc:
            raise KeyError(f"input-features artifact has no sample_id {resolved!r}.") from exc
        shard = self._load_shard(row)
        offset = _non_negative_integer(row.get("offset"), "index offset")
        length = _positive_integer(row.get("feature_length"), "index feature_length")
        boundaries = (shard["offsets"][:-1] == offset) & (shard["lengths"] == length)
        if not bool(boundaries.any()):
            raise ValueError(
                "input-features index offset/length does not identify one shard record."
            )
        features = shard["input_features"][:, offset : offset + length].clone()
        expected_bins = _positive_integer(
            self.manifest["feature"]["mel_bins"],  # type: ignore[index]
            "manifest mel_bins",
        )
        if features.shape[0] != expected_bins:
            raise ValueError("input-features shard mel dimension differs from manifest.")
        return GLM4InputFeatures(resolved, features, length)

    def records(self) -> tuple[GLM4InputFeaturesIndexRecord, ...]:
        return tuple(
            GLM4InputFeaturesIndexRecord(
                sample_id=_sample_id(row.get("sample_id")),
                source_index=_non_negative_integer(row.get("source_index"), "source_index"),
                semantic_length=_positive_integer(row.get("semantic_length"), "semantic_length"),
                feature_length=_positive_integer(row.get("feature_length"), "feature_length"),
            )
            for row in self._rows
        )

    def _load_shard(self, row: Mapping[str, object]) -> Mapping[str, Tensor]:
        relative = row.get("shard")
        if not isinstance(relative, str) or not relative:
            raise ValueError("input-features index shard path must be a non-empty string.")
        # Hot path trusts the committed index checksum recorded at write time.
        # Re-hashing every shard switch dominated training I/O on NFS.
        return self._shard_cache.get(
            self.root / relative,
            expected_keys=_SHARD_KEYS,
            validate=_validate_shard,
        )


class GLM4InputFeaturesWriter(ShardWriter):
    """Exclusive append-only shard writer bound to one immutable manifest."""

    def __init__(self, root: str | Path, manifest: Mapping[str, object]) -> None:
        super().__init__(root)
        try:
            _validate_manifest(manifest)
            self.manifest = _initialize_manifest(self.root, manifest)
        except BaseException:
            self.close()
            raise

    def append(self, records: Sequence[GLM4InputFeaturesAppendRecord]) -> None:
        if not records:
            raise ValueError("input-features append records must not be empty.")
        feature_dtype_name = self.manifest["feature"]["dtype"]  # type: ignore[index]
        feature_dtype = _FEATURE_DTYPES[feature_dtype_name]
        mel_bins = _positive_integer(
            self.manifest["feature"]["mel_bins"],  # type: ignore[index]
            "manifest mel_bins",
        )
        normalized: list[GLM4InputFeaturesAppendRecord] = []
        for position, record in enumerate(records):
            if not isinstance(record, GLM4InputFeaturesAppendRecord):
                raise TypeError("input-features writer accepts GLM4InputFeaturesAppendRecord.")
            expected_index = self._next_source_index + position
            if record.source_index != expected_index:
                raise ValueError(
                    "input-features append must extend the contiguous source prefix: "
                    f"expected source_index={expected_index}, got {record.source_index}."
                )
            if record.features.sample_id in self._sample_ids:
                raise ValueError(
                    f"input-features sample_id {record.features.sample_id!r} is already committed."
                )
            stored = (
                record.features.input_features.detach()
                .to(dtype=feature_dtype, device="cpu")
                .contiguous()
            )
            if stored.shape[0] != mel_bins:
                raise ValueError(
                    f"input-features mel dimension must be {mel_bins}, got {stored.shape[0]}."
                )
            normalized.append(
                GLM4InputFeaturesAppendRecord(
                    features=GLM4InputFeatures(
                        record.features.sample_id,
                        stored,
                        record.features.feature_length,
                    ),
                    source_index=record.source_index,
                    semantic_length=record.semantic_length,
                )
            )
        lengths = torch.tensor(
            [record.features.feature_length for record in normalized],
            dtype=torch.long,
        )
        offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(dim=0)), dim=0)
        payload = {
            "input_features": torch.cat(
                [record.features.input_features for record in normalized], dim=1
            ),
            "offsets": offsets,
            "lengths": lengths,
        }
        _validate_shard(payload)
        relative, shard_sha = self.write_shard(payload)
        index_rows = []
        for position, record in enumerate(normalized):
            index_rows.append(
                {
                    "sample_id": record.features.sample_id,
                    "source_index": record.source_index,
                    "shard": relative,
                    "shard_sha256": shard_sha,
                    "offset": int(offsets[position].item()),
                    "feature_length": record.features.feature_length,
                    "semantic_length": record.semantic_length,
                }
            )
        self.commit(index_rows)

    def __enter__(self) -> GLM4InputFeaturesWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def _validate_manifest(value: Mapping[str, object]) -> None:
    if value.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError("input-features manifest schema mismatch.")
    feature = value.get("feature")
    if not isinstance(feature, Mapping):
        raise ValueError("input-features manifest feature metadata is missing.")
    dtype = feature.get("dtype")
    if dtype not in _FEATURE_DTYPES:
        raise ValueError("input-features manifest feature dtype is unsupported.")
    _positive_integer(feature.get("mel_bins"), "manifest mel_bins")


def _initialize_manifest(root: Path, manifest: Mapping[str, object]) -> Mapping[str, object]:
    path = root / MANIFEST_NAME
    if path.exists():
        existing = _read_manifest(path)
        if {k: v for k, v in existing.items() if k != "materializer"} != {
            k: v for k, v in manifest.items() if k != "materializer"
        }:
            raise ValueError("input-features manifest differs from the committed artifact.")
        return existing
    atomic_json(path, manifest)
    return manifest


def _read_manifest(path: Path) -> Mapping[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"input-features manifest not found: {path}.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("input-features manifest must be a JSON object.")
    _validate_manifest(payload)
    return payload


def _validate_shard(value: Mapping[str, Tensor]) -> None:
    if frozenset(value) != _SHARD_KEYS:
        raise ValueError("input-features shard keys differ from the storage contract.")
    features = value["input_features"]
    offsets = value["offsets"]
    lengths = value["lengths"]
    if features.ndim != 2 or not features.is_floating_point() or features.is_complex():
        raise ValueError("shard input_features must be real [mel_bins, time] values.")
    if offsets.ndim != 1 or lengths.ndim != 1 or offsets.numel() != lengths.numel() + 1:
        raise ValueError("shard offsets/lengths do not describe one sample sequence.")
    if offsets.dtype != torch.long or lengths.dtype != torch.long:
        raise TypeError("shard offsets and lengths must use torch.long.")
    if int(offsets[0].item()) != 0 or not torch.equal(offsets[1:] - offsets[:-1], lengths):
        raise ValueError("shard offsets are not the cumulative feature lengths.")
    if int(offsets[-1].item()) != features.shape[1]:
        raise ValueError("shard input_features time dimension does not match offsets.")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("shard input_features contain NaN or infinity.")


def _sample_id(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("sample_id must be a non-empty string.")
    return value


def _positive_integer(value: object, name: str) -> int:
    resolved = _non_negative_integer(value, name)
    if resolved == 0:
        raise ValueError(f"{name} must be positive.")
    return resolved


def _non_negative_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must not be negative.")
    return value


__all__ = [
    "ARTIFACT_SCHEMA",
    "GLM4InputFeatures",
    "GLM4InputFeaturesAppendRecord",
    "GLM4InputFeaturesIndexRecord",
    "GLM4InputFeaturesMaterializationStatus",
    "GLM4InputFeaturesStore",
    "GLM4InputFeaturesWriter",
    "INDEX_NAME",
    "MANIFEST_NAME",
    "STORAGE_FORMAT",
]
