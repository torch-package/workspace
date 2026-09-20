"""Resolve and validate published audio-token BPE artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast

from zhuyin._audio_tokenizer_bindings import audio_tokenizer_binding
from zhuyin.env import asset_root

if TYPE_CHECKING:
    from anytrain.audio.bpe import CodecBPE, CodecBPETrainerSpec


AUDIO_BPE_HOME_ENV = "AUDIO_BPE_HOME"
LEGACY_BPE_HOME_ENV = "BPE_CACHE_DIR"
STATE_FILE = "codec_bpe.json"
MANIFEST_FILE = "meta.json"
MANIFEST_VERSION = 1
SOURCE_ID_VERSION = "audio-bpe-source-v1"
STATE_FORMAT = "anytrain-codec-bpe-state-v1"

DEFAULT_TOKENIZER = "longcat"
DEFAULT_STREAM = "semantic"
DEFAULT_VOCAB_SIZE = 100_000
DEFAULT_MIN_FREQUENCY = 0
DEFAULT_MAX_TOKEN_LENGTH: int | None = None


@dataclass(frozen=True)
class Artifact:
    """One immutable audio-token BPE artifact contract."""

    tokenizer: str = DEFAULT_TOKENIZER
    stream: str = DEFAULT_STREAM
    requested_vocab_size: int = DEFAULT_VOCAB_SIZE
    min_frequency: int = DEFAULT_MIN_FREQUENCY
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH
    sample_limit: int | None = None

    def __post_init__(self) -> None:
        _segment(self.tokenizer, name="tokenizer")
        _segment(self.stream, name="stream")
        _integer(self.requested_vocab_size, name="requested_vocab_size", minimum=1)
        _integer(self.min_frequency, name="min_frequency", minimum=0)
        if self.max_token_length is not None:
            _integer(self.max_token_length, name="max_token_length", minimum=1)
        if self.sample_limit is not None:
            _integer(self.sample_limit, name="sample_limit", minimum=1)
        self._stream_spec()

    @property
    def codebook_sizes(self) -> tuple[int, ...]:
        """Derive the selected stream vocabulary from the pinned tokenizer."""

        return (self._stream_spec().vocab_size,)

    @property
    def name(self) -> str:
        vocab = (
            f"{self.requested_vocab_size // 1000}k"
            if self.requested_vocab_size % 1000 == 0
            else str(self.requested_vocab_size)
        )
        maxlen = "none" if self.max_token_length is None else str(self.max_token_length)
        codebooks = "x".join(str(size) for size in self.codebook_sizes)
        name = (
            f"vocab_{vocab}_minfreq_{self.min_frequency}_"
            f"maxlen_{maxlen}_codes_{codebooks}"
        )
        if self.sample_limit is not None:
            return f"{name}_samples_{self.sample_limit}"
        return name

    def path(self, *, root: str | PathLike[str] | None = None) -> Path:
        """Resolve the stable physical path for this known artifact."""

        if self.tokenizer == "longcat" and self.stream == "semantic":
            relative = Path(self.tokenizer) / self.name
        else:
            relative = Path(self.tokenizer) / self.stream / self.name
        return _root(root) / relative

    def load(
        self,
        *,
        codec_bpe: type[CodecBPE] | None = None,
        root: str | PathLike[str] | None = None,
        source: Mapping[str, object] | None = None,
        trainer: CodecBPETrainerSpec | None = None,
    ) -> CodecBPE:
        """Validate provenance before lazily loading the AnyTrain tokenizer."""

        if codec_bpe is None:
            from anytrain.audio.bpe import CodecBPE

            codec_bpe = CodecBPE
        artifact_dir = self.path(root=root)
        manifest = self.validate_manifest(
            artifact_dir,
            source=source,
            trainer=trainer,
        )
        bpe = codec_bpe.from_pretrained(artifact_dir)
        if tuple(bpe.codebook_sizes) != self.codebook_sizes:
            raise ValueError("audio BPE state codebook sizes do not match the artifact.")
        actual_vocab_size = manifest["artifact"]["actual_vocab_size"]
        if isinstance(actual_vocab_size, bool) or not isinstance(actual_vocab_size, int):
            raise TypeError("manifest actual_vocab_size must be an integer.")
        if actual_vocab_size < 1:
            raise ValueError("manifest actual_vocab_size must be at least 1.")
        if bpe.vocab_size != actual_vocab_size:
            raise ValueError("audio BPE state vocabulary does not match the manifest.")
        return bpe

    def validate_manifest(
        self,
        artifact_dir: str | Path,
        *,
        source: Mapping[str, object] | None = None,
        trainer: CodecBPETrainerSpec | None = None,
    ) -> dict[str, Any]:
        """Validate artifact, source, and trainer contracts without deserializing state."""

        root = Path(artifact_dir).expanduser()
        state_path = root / STATE_FILE
        manifest_path = root / MANIFEST_FILE
        if not state_path.is_file():
            raise FileNotFoundError(state_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path}; migrate the legacy audio BPE metadata before loading."
            )
        with manifest_path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        manifest = _manifest(value)
        expected_artifact = self._manifest_artifact(
            actual_vocab_size=manifest["artifact"]["actual_vocab_size"]
        )
        if manifest["artifact"] != expected_artifact:
            raise ValueError("audio BPE manifest artifact contract does not match.")
        _validate_state(manifest["state"], state_path)

        observed_source = manifest["source"]
        _validate_source(observed_source)
        if source is not None and observed_source != source_contract(source):
            raise ValueError("audio BPE manifest source contract does not match.")

        observed_trainer = _trainer(manifest["trainer"])
        if (
            observed_trainer.vocab_size != self.requested_vocab_size
            or observed_trainer.min_frequency != self.min_frequency
            or observed_trainer.max_token_length != self.max_token_length
        ):
            raise ValueError("audio BPE manifest trainer parameters do not match.")
        if trainer is not None and observed_trainer != trainer:
            raise ValueError("audio BPE manifest trainer contract does not match.")
        return manifest

    def write_manifest(
        self,
        artifact_dir: str | Path,
        *,
        actual_vocab_size: int,
        source: Mapping[str, object],
        trainer: CodecBPETrainerSpec,
    ) -> Path:
        """Atomically write the complete versioned workspace manifest."""

        from anytrain.audio.bpe import CodecBPETrainerSpec

        if not isinstance(trainer, CodecBPETrainerSpec):
            raise TypeError("trainer must be a CodecBPETrainerSpec.")
        if (
            trainer.vocab_size != self.requested_vocab_size
            or trainer.min_frequency != self.min_frequency
            or trainer.max_token_length != self.max_token_length
        ):
            raise ValueError("trainer parameters do not match the audio BPE artifact.")
        payload = {
            "schema_version": MANIFEST_VERSION,
            "artifact": self._manifest_artifact(actual_vocab_size=actual_vocab_size),
            "state": _state_contract(Path(artifact_dir).expanduser() / STATE_FILE),
            "source": source_contract(source),
            "trainer": _trainer_dict(trainer),
        }
        target = Path(artifact_dir).expanduser() / MANIFEST_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        ) + "\n"
        with TemporaryDirectory(prefix=f".{target.name}.", dir=target.parent) as temporary:
            staged = Path(temporary) / target.name
            staged.write_text(encoded, encoding="utf-8")
            os.replace(staged, target)
        return target

    def _stream_spec(self) -> Any:
        binding = audio_tokenizer_binding(self.tokenizer)
        for stream in binding.spec.streams:
            if stream.name == self.stream:
                return stream
        available = ", ".join(stream.name for stream in binding.spec.streams)
        raise ValueError(
            f"tokenizer {self.tokenizer!r} has no stream {self.stream!r}; "
            f"available streams: {available}."
        )

    def _manifest_artifact(self, *, actual_vocab_size: object) -> dict[str, object]:
        return {
            "tokenizer": self.tokenizer,
            "tokenizer_id": audio_tokenizer_binding(self.tokenizer).provider_id,
            "stream": self.stream,
            "codebook_sizes": list(self.codebook_sizes),
            "requested_vocab_size": self.requested_vocab_size,
            "actual_vocab_size": _positive_integer(
                actual_vocab_size,
                name="actual_vocab_size",
            ),
            "min_frequency": self.min_frequency,
            "max_token_length": self.max_token_length,
            "sample_limit": self.sample_limit,
        }


def source_contract(value: Mapping[str, object]) -> dict[str, object]:
    """Return a JSON-safe source contract with a self-verifying identity."""

    if not isinstance(value, Mapping):
        raise TypeError("audio BPE source contract must be a mapping.")
    fields = {key: item for key, item in value.items() if key != "identity"}
    if not fields:
        raise ValueError("audio BPE source contract must not be empty.")
    normalized = cast(dict[str, object], _json_value(fields, name="source"))
    normalized["identity"] = _identity(SOURCE_ID_VERSION, normalized)
    return normalized


def _manifest(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("audio BPE manifest must be a JSON object.")
    expected = {"schema_version", "artifact", "state", "source", "trainer"}
    if set(value) != expected:
        raise ValueError("audio BPE manifest fields do not match schema version 1.")
    schema_version = value["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TypeError("audio BPE manifest schema_version must be an integer.")
    if schema_version != MANIFEST_VERSION:
        raise ValueError(
            f"unsupported audio BPE manifest schema_version {schema_version!r}."
        )
    for name in ("artifact", "state", "source", "trainer"):
        if not isinstance(value[name], Mapping):
            raise TypeError(f"audio BPE manifest {name} must be an object.")
    return cast(dict[str, Any], value)


def _state_contract(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size < 1:
        raise ValueError("audio BPE state must not be empty.")
    return {
        "format": STATE_FORMAT,
        "path": STATE_FILE,
        "bytes": size,
        "sha256": _file_sha256(path),
    }


def _validate_state(value: Mapping[str, object], path: Path) -> None:
    expected = {"format", "path", "bytes", "sha256"}
    if set(value) != expected:
        raise ValueError("audio BPE state manifest fields do not match.")
    if value["format"] != STATE_FORMAT:
        raise ValueError("audio BPE state format does not match.")
    if value["path"] != STATE_FILE:
        raise ValueError("audio BPE state path does not match.")
    size = _positive_integer(value["bytes"], name="state bytes")
    if path.stat().st_size != size:
        raise ValueError("audio BPE state size does not match the manifest.")
    digest = value["sha256"]
    if not isinstance(digest, str):
        raise TypeError("audio BPE state sha256 must be a string.")
    if digest != _file_sha256(path):
        raise ValueError("audio BPE state sha256 does not match the manifest.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _validate_source(value: Mapping[str, object]) -> None:
    identity = value.get("identity")
    if not isinstance(identity, str) or not identity:
        raise ValueError("audio BPE source manifest requires identity.")
    expected = source_contract(value)["identity"]
    if identity != expected:
        raise ValueError("audio BPE source identity does not match its contract.")


def _trainer(value: Mapping[str, object]) -> CodecBPETrainerSpec:
    expected = {
        "identity",
        "vocab_size",
        "min_frequency",
        "max_token_length",
        "max_frames",
        "tokenizers_version",
    }
    if set(value) != expected:
        raise ValueError("audio BPE trainer manifest fields do not match.")
    from anytrain.audio.bpe import CodecBPETrainerSpec

    trainer = CodecBPETrainerSpec(
        vocab_size=_positive_integer(value["vocab_size"], name="trainer vocab_size"),
        min_frequency=_integer_value(
            value["min_frequency"],
            name="trainer min_frequency",
            minimum=0,
        ),
        max_token_length=_optional_positive_integer(
            value["max_token_length"],
            name="trainer max_token_length",
        ),
        max_frames=_optional_positive_integer(
            value["max_frames"],
            name="trainer max_frames",
        ),
        tokenizers_version=_string(value["tokenizers_version"], name="tokenizers_version"),
    )
    if value["identity"] != trainer.identity:
        raise ValueError("audio BPE trainer identity does not match its contract.")
    return trainer


def _trainer_dict(trainer: CodecBPETrainerSpec) -> dict[str, object]:
    return {
        "identity": trainer.identity,
        "vocab_size": trainer.vocab_size,
        "min_frequency": trainer.min_frequency,
        "max_token_length": trainer.max_token_length,
        "max_frames": trainer.max_frames,
        "tokenizers_version": trainer.tokenizers_version,
    }


def _root(value: str | PathLike[str] | None) -> Path:
    if value is not None:
        return Path(value).expanduser()
    configured = os.environ.get(AUDIO_BPE_HOME_ENV)
    if configured is not None:
        if not configured:
            raise ValueError(f"{AUDIO_BPE_HOME_ENV} must not be empty.")
        return Path(configured).expanduser()
    if LEGACY_BPE_HOME_ENV in os.environ:
        raise RuntimeError(
            f"{LEGACY_BPE_HOME_ENV} is no longer supported; migrate to "
            f"{AUDIO_BPE_HOME_ENV}."
        )
    return asset_root("audio_bpe")


def _identity(prefix: str, payload: object) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(encoded).hexdigest()}"


def _json_value(value: object, *, name: str) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"audio BPE {name} must not contain NaN or infinity.")
        return value
    if isinstance(value, Mapping):
        output: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"audio BPE {name} keys must be non-empty strings.")
            output[key] = _json_value(item, name=name)
        return output
    if isinstance(value, (list, tuple)):
        return [_json_value(item, name=name) for item in value]
    raise TypeError(f"audio BPE {name} must contain JSON-compatible values.")


def _segment(value: object, *, name: str) -> str:
    result = _string(value, name=name)
    if result in {".", ".."} or "/" in result or "\\" in result or "\0" in result:
        raise ValueError(f"{name} must be one path segment.")
    return result


def _string(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value:
        raise ValueError(f"{name} must not be empty.")
    return value


def _integer(value: object, *, name: str, minimum: int) -> None:
    _integer_value(value, name=name, minimum=minimum)


def _integer_value(value: object, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _positive_integer(value: object, *, name: str) -> int:
    return _integer_value(value, name=name, minimum=1)


def _optional_positive_integer(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    return _positive_integer(value, name=name)


__all__ = ["Artifact"]
