"""Append-only sharded storage for continuous pre-VQ distillation targets.

Each immutable ``.pt`` shard contains concatenated feature and ID tensors plus
offsets.  ``index.jsonl`` is append-only and maps stable source ``sample_id``
values to slices inside those shards.  The public reader returns logical
records and intentionally hides shard names and offsets from downstream model
code.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from anytrain.audio.codec.shards import (
    ShardWriter,
    atomic_json,
    read_index,
)
from torch import Tensor, nn

from ._concat_shard_cache import ConcatShardCache
from .glm4_pre_vq import codebook_sha256, official_codebook_ids

MANIFEST_NAME = "manifest.json"
INDEX_NAME = "index.jsonl"
SHARD_DIRECTORY = "shards"
ARTIFACT_SCHEMA = "zhuyin-glm4-pre-vq-v1"
STORAGE_FORMAT = "torch-concatenated-shard-v1"
_FEATURE_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_SHARD_KEYS = frozenset({"target_features", "target_ids", "offsets", "lengths"})


@dataclass(frozen=True)
class PreVQTarget:
    """One logical continuous target resolved independently of disk layout."""

    sample_id: str
    target_features: Tensor
    target_ids: Tensor
    target_length: int

    def __post_init__(self) -> None:
        _sample_id(self.sample_id)
        if not isinstance(self.target_features, Tensor) or self.target_features.ndim != 2:
            raise ValueError("target_features must have shape [length, feature].")
        if not self.target_features.is_floating_point() or self.target_features.is_complex():
            raise TypeError("target_features must be real floating-point values.")
        if not isinstance(self.target_ids, Tensor) or self.target_ids.ndim != 1:
            raise ValueError("target_ids must have shape [length].")
        if (
            self.target_ids.dtype is torch.bool
            or self.target_ids.is_floating_point()
            or self.target_ids.is_complex()
        ):
            raise TypeError("target_ids must contain integer IDs.")
        length = _non_negative_integer(self.target_length, "target_length")
        if length == 0:
            raise ValueError("target_length must be positive.")
        if self.target_features.shape[0] != length or self.target_ids.shape[0] != length:
            raise ValueError("feature and ID lengths must equal target_length.")
        if self.target_features.shape[1] <= 0:
            raise ValueError("target feature dimension must be positive.")
        if not bool(torch.isfinite(self.target_features).all()):
            raise ValueError("target_features contain NaN or infinity.")
        if bool((self.target_ids < 0).any()):
            raise ValueError("target_ids must not contain negative IDs.")


@dataclass(frozen=True)
class PreVQAppendRecord:
    """One target plus extraction evidence retained in the append-only index."""

    target: PreVQTarget
    source_index: int
    semantic_length: int
    token_length: int

    def __post_init__(self) -> None:
        _non_negative_integer(self.source_index, "source_index")
        _positive_integer(self.semantic_length, "semantic_length")
        token_length = _positive_integer(self.token_length, "token_length")
        if token_length != self.target.target_length:
            raise ValueError("token_length must equal the aligned pre-VQ target length.")


@dataclass(frozen=True)
class PreVQIndexRecord:
    """Public audit metadata for one indexed logical sample."""

    sample_id: str
    source_index: int
    semantic_length: int
    pre_vq_length: int
    token_length: int


@dataclass(frozen=True)
class PreVQMaterializationStatus:
    """Committed prefix coverage for one pre-VQ artifact root."""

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


class PreVQTargetStore:
    """Read-only sample-ID adapter over a committed pre-VQ artifact prefix."""

    def __init__(self, root: str | Path, *, limit: int | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.manifest = _read_manifest(self.root / MANIFEST_NAME)
        self._rows = read_index(self.root / INDEX_NAME)
        if limit is not None:
            if type(limit) is not int or not 0 <= limit <= len(self._rows):
                raise ValueError("reader prefix must be within the committed index.")
            self._rows = self._rows[:limit]
        self._by_id: dict[str, Mapping[str, object]] = {}
        for row in self._rows:
            sample_id = _sample_id(row.get("sample_id"))
            if sample_id in self._by_id:
                raise ValueError(f"duplicate pre-VQ sample_id {sample_id!r}.")
            self._by_id[sample_id] = row
        self._shard_cache = ConcatShardCache()

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, sample_id: object) -> bool:
        return isinstance(sample_id, str) and sample_id in self._by_id

    def get(self, sample_id: str) -> PreVQTarget:
        """Resolve one logical target by its stable source sample ID."""

        resolved = _sample_id(sample_id)
        try:
            row = self._by_id[resolved]
        except KeyError as exc:
            raise KeyError(f"pre-VQ artifact has no sample_id {resolved!r}.") from exc
        shard = self._load_shard(row)
        offset = _non_negative_integer(row.get("offset"), "index offset")
        length = _positive_integer(row.get("target_length"), "index target_length")
        boundaries = (shard["offsets"][:-1] == offset) & (shard["lengths"] == length)
        if not bool(boundaries.any()):
            raise ValueError(
                "pre-VQ index offset/length does not identify one complete shard record."
            )
        features = shard["target_features"][offset : offset + length].clone()
        ids = shard["target_ids"][offset : offset + length].clone()
        target = PreVQTarget(resolved, features, ids, length)
        expected_dim = _positive_integer(
            self.manifest["feature"]["dimension"],  # type: ignore[index]
            "manifest feature dimension",
        )
        if target.target_features.shape[1] != expected_dim:
            raise ValueError("pre-VQ shard feature dimension differs from its manifest.")
        return target

    def records(self) -> tuple[PreVQIndexRecord, ...]:
        """Return lightweight length evidence without loading feature shards."""

        return tuple(
            PreVQIndexRecord(
                sample_id=_sample_id(row.get("sample_id")),
                source_index=_non_negative_integer(row.get("source_index"), "source_index"),
                semantic_length=_positive_integer(row.get("semantic_length"), "semantic_length"),
                pre_vq_length=_positive_integer(row.get("target_length"), "target_length"),
                token_length=_positive_integer(row.get("token_length"), "token_length"),
            )
            for row in self._rows
        )

    def verify(self, codebook: Tensor, *, model: nn.Module) -> dict[str, object]:
        """Verify every finite stored frame against official GLM quantization IDs."""

        expected_sha = self.manifest["glm"]["codebook_sha256"]  # type: ignore[index]
        observed_sha = codebook_sha256(codebook)
        if observed_sha != expected_sha:
            raise ValueError(
                "GLM codebook SHA256 differs from the pre-VQ manifest: "
                f"expected {expected_sha}, observed {observed_sha}."
            )
        frames = 0
        for row in self.records():
            target = self.get(row.sample_id)
            observed = official_codebook_ids(target.target_features, codebook, model)
            if not torch.equal(observed, target.target_ids):
                mismatches = int((observed != target.target_ids).sum().item())
                raise ValueError(
                    f"stored pre-VQ IDs differ for {row.sample_id!r}: "
                    f"{mismatches}/{target.target_length}."
                )
            frames += target.target_length
        return {
            "samples": len(self),
            "frames": frames,
            "codebook_sha256": observed_sha,
            "finite": True,
            "ids_exact": True,
        }

    def _load_shard(self, row: Mapping[str, object]) -> Mapping[str, Tensor]:
        relative = row.get("shard")
        if not isinstance(relative, str) or not relative:
            raise ValueError("pre-VQ index shard path must be a non-empty string.")
        # Hot path trusts the committed index checksum recorded at write time.
        # Re-hashing every shard switch dominated training I/O on NFS.
        return self._shard_cache.get(
            self.root / relative,
            expected_keys=_SHARD_KEYS,
            validate=_validate_shard,
        )


class PreVQTargetWriter(ShardWriter):
    """Exclusive append-only shard writer bound to one immutable manifest."""

    def __init__(
        self,
        root: str | Path,
        manifest: Mapping[str, object],
        codebook: Tensor,
        *,
        model: nn.Module,
    ) -> None:
        super().__init__(root)
        try:
            _validate_manifest(manifest)
            self.manifest = _initialize_manifest(self.root, manifest)
            expected_sha = self.manifest["glm"]["codebook_sha256"]  # type: ignore[index]
            observed_sha = codebook_sha256(codebook)
            if observed_sha != expected_sha:
                raise ValueError("writer codebook SHA256 differs from the artifact manifest.")
            self.codebook = codebook.detach().float().contiguous()
            if not isinstance(model, nn.Module):
                raise TypeError("pre-VQ writer requires the GLM encoder module.")
            self._model = model
        except BaseException:
            self.close()
            raise

    def append(self, records: Sequence[PreVQAppendRecord]) -> None:
        """Atomically publish one immutable multi-utterance shard and its index rows."""

        if not records:
            raise ValueError("pre-VQ append records must not be empty.")
        feature_dtype_name = self.manifest["feature"]["dtype"]  # type: ignore[index]
        feature_dtype = _FEATURE_DTYPES[feature_dtype_name]
        feature_dim = _positive_integer(
            self.manifest["feature"]["dimension"],  # type: ignore[index]
            "manifest feature dimension",
        )
        normalized: list[PreVQAppendRecord] = []
        for position, record in enumerate(records):
            if not isinstance(record, PreVQAppendRecord):
                raise TypeError("pre-VQ writer accepts PreVQAppendRecord values.")
            expected_index = self._next_source_index + position
            if record.source_index != expected_index:
                raise ValueError(
                    "pre-VQ append must extend the contiguous source prefix: "
                    f"expected source_index={expected_index}, got {record.source_index}."
                )
            if record.target.sample_id in self._sample_ids:
                raise ValueError(
                    f"pre-VQ sample_id {record.target.sample_id!r} is already committed."
                )
            stored_features = (
                record.target.target_features.detach()
                .to(
                    dtype=feature_dtype,
                    device="cpu",
                )
                .contiguous()
            )
            if stored_features.shape[1] != feature_dim:
                raise ValueError(
                    f"pre-VQ feature dimension must be {feature_dim}, "
                    f"got {stored_features.shape[1]}."
                )
            stored_ids = (
                record.target.target_ids.detach()
                .to(
                    dtype=torch.long,
                    device="cpu",
                )
                .contiguous()
            )
            normalized.append(
                PreVQAppendRecord(
                    target=PreVQTarget(
                        record.target.sample_id,
                        stored_features,
                        stored_ids,
                        record.target.target_length,
                    ),
                    source_index=record.source_index,
                    semantic_length=record.semantic_length,
                    token_length=record.token_length,
                )
            )

        lengths = torch.tensor(
            [record.target.target_length for record in normalized],
            dtype=torch.long,
        )
        offsets = torch.cat(
            (torch.zeros(1, dtype=torch.long), lengths.cumsum(dim=0)),
            dim=0,
        )
        payload = {
            "target_features": torch.cat(
                [record.target.target_features for record in normalized], dim=0
            ),
            "target_ids": torch.cat([record.target.target_ids for record in normalized], dim=0),
            "offsets": offsets,
            "lengths": lengths,
        }
        _validate_shard(payload)
        observed_ids = official_codebook_ids(
            payload["target_features"],
            self.codebook,
            self._model,
        )
        if not torch.equal(observed_ids, payload["target_ids"]):
            mismatches = int((observed_ids != payload["target_ids"]).sum().item())
            raise ValueError(
                "requested storage dtype changes nearest-codebook IDs for the pending "
                f"shard: {mismatches}/{payload['target_ids'].numel()} mismatches. "
                "Use float32 or materialize a separately validated half-precision artifact."
            )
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
                    "target_length": record.target.target_length,
                    "semantic_length": record.semantic_length,
                    "token_length": record.token_length,
                }
            )
        self.commit(index_rows)

    def __enter__(self) -> PreVQTargetWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


def audit_length_contract(
    records: Sequence[PreVQIndexRecord],
) -> dict[str, object]:
    """Report real T%4 evidence and infer a rule only when all residues agree."""

    if not records:
        raise ValueError("length audit requires at least one pre-VQ record.")
    residues: dict[int, list[PreVQIndexRecord]] = {value: [] for value in range(4)}
    for record in records:
        if record.pre_vq_length != record.token_length:
            raise ValueError(
                f"pre-VQ/token length mismatch for {record.sample_id!r}: "
                f"{record.pre_vq_length} != {record.token_length}."
            )
        residues[record.semantic_length % 4].append(record)
    candidates = {
        "floor(T/4)": lambda value: value // 4,
        "(T+2)//4": lambda value: (value + 2) // 4,
        "ceil(T/4)": lambda value: (value + 3) // 4,
    }
    covered = all(residues[value] for value in range(4))
    matching = [
        name
        for name, function in candidates.items()
        if all(function(record.semantic_length) == record.pre_vq_length for record in records)
    ]
    inferred = matching[0] if covered and len(matching) == 1 else None
    return {
        "samples": len(records),
        "all_residues_covered": covered,
        "inferred_rule": inferred,
        "matching_candidate_rules": matching,
        "residues": {
            str(residue): {
                "count": len(values),
                "examples": [
                    {
                        "sample_id": record.sample_id,
                        "semantic_len": record.semantic_length,
                        "pre_vq_len": record.pre_vq_length,
                        "token_len": record.token_length,
                    }
                    for record in values[:16]
                ],
                "observed_delta_from_floor": sorted(
                    {record.pre_vq_length - record.semantic_length // 4 for record in values}
                ),
            }
            for residue, values in residues.items()
        },
    }


def _initialize_manifest(
    root: Path,
    candidate: Mapping[str, object],
) -> Mapping[str, object]:
    path = root / MANIFEST_NAME
    if path.is_file():
        existing = _read_manifest(path)
        if _manifest_identity(existing) != _manifest_identity(candidate):
            raise ValueError("existing pre-VQ artifact manifest identity differs.")
        return existing
    atomic_json(path, candidate)
    return _read_manifest(path)


def _manifest_identity(value: Mapping[str, object]) -> object:
    # Ignore writer provenance so tooling-only source edits (permissions,
    # logging) can resume an existing artifact. Semantic contract fields remain.
    normalized = json.loads(json.dumps(value, allow_nan=False))
    if isinstance(normalized, dict):
        normalized.pop("materializer", None)
    return normalized


def _validate_manifest(value: Mapping[str, object]) -> None:
    if not isinstance(value, Mapping) or value.get("schema") != ARTIFACT_SCHEMA:
        raise ValueError(f"pre-VQ manifest schema must be {ARTIFACT_SCHEMA!r}.")
    for section, fields in {
        "source": (
            "dataset",
            "split",
            "role",
            "revision",
            "sample_identity_scheme",
            "identity",
        ),
        "bicodec": ("repo", "revision", "decoder_revision"),
        "glm": (
            "repo",
            "revision",
            "source_revision",
            "codebook_sha256",
            "codebook_dtype",
        ),
        "extraction": ("point", "implementation_id"),
        "feature": ("dtype", "dimension"),
        "materializer": ("code_revision", "code_sha256", "created_at"),
        "storage": ("format", "append_only"),
    }.items():
        mapping = value.get(section)
        if not isinstance(mapping, Mapping):
            raise ValueError(f"pre-VQ manifest requires a {section!r} mapping.")
        missing = tuple(field for field in fields if field not in mapping)
        if missing:
            raise ValueError(f"pre-VQ manifest {section!r} is missing: {', '.join(missing)}.")
    target_definition = value.get("target_definition")
    if target_definition not in {"reconstructed", "original"}:
        raise ValueError("target_definition must be 'reconstructed' or 'original'.")
    feature = cast(Mapping[str, object], value["feature"])
    if feature.get("dtype") not in _FEATURE_DTYPES:
        raise ValueError("pre-VQ feature dtype must be float32, float16, or bfloat16.")
    _positive_integer(feature.get("dimension"), "feature dimension")
    glm = cast(Mapping[str, object], value["glm"])
    digest = glm.get("codebook_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("pre-VQ codebook_sha256 must be a 64-character digest.")
    storage = cast(Mapping[str, object], value["storage"])
    if storage.get("format") != STORAGE_FORMAT or storage.get("append_only") is not True:
        raise ValueError("pre-VQ storage must use the append-only sharded contract.")
    json.dumps(value, allow_nan=False)


def _read_manifest(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"pre-VQ manifest does not exist: {path}.") from exc
    if not isinstance(value, Mapping):
        raise ValueError("pre-VQ manifest must contain a JSON object.")
    _validate_manifest(value)
    return value


def _validate_shard(value: Mapping[str, Tensor]) -> None:
    if frozenset(value) != _SHARD_KEYS:
        raise ValueError("pre-VQ shard keys differ from the storage contract.")
    features = value["target_features"]
    ids = value["target_ids"]
    offsets = value["offsets"]
    lengths = value["lengths"]
    if features.ndim != 2 or not features.is_floating_point() or features.is_complex():
        raise ValueError("shard target_features must be real [frame, feature] values.")
    if ids.ndim != 1 or ids.dtype is torch.bool or ids.is_floating_point() or ids.is_complex():
        raise ValueError("shard target_ids must be integer [frame] values.")
    if offsets.ndim != 1 or lengths.ndim != 1 or offsets.numel() != lengths.numel() + 1:
        raise ValueError("shard offsets/lengths do not describe one sample sequence.")
    if offsets.dtype != torch.long or lengths.dtype != torch.long:
        raise TypeError("shard offsets and lengths must use torch.long.")
    if int(offsets[0].item()) != 0 or not torch.equal(offsets[1:] - offsets[:-1], lengths):
        raise ValueError("shard offsets are not the cumulative target lengths.")
    if int(offsets[-1].item()) != features.shape[0] or features.shape[0] != ids.shape[0]:
        raise ValueError("shard frame tensors do not match their final offset.")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("shard target_features contain NaN or infinity.")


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
    "INDEX_NAME",
    "MANIFEST_NAME",
    "PreVQAppendRecord",
    "PreVQIndexRecord",
    "PreVQMaterializationStatus",
    "PreVQTarget",
    "PreVQTargetStore",
    "PreVQTargetWriter",
    "STORAGE_FORMAT",
    "audit_length_contract",
]
