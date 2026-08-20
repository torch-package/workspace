"""Pinned, idempotent model artifacts used by workspace resources.

Declaring an :class:`Artifact`, resolving its path, and inspecting its status
are read-only operations. Only :meth:`Artifact.ensure` may create directories
or download data.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import suppress
from dataclasses import asdict, dataclass
from enum import StrEnum, auto
from os import PathLike
from pathlib import Path
from typing import Any, Protocol

from zhuyin.env import static_home

MODELS_HOME_ENV = "MODELS_HOME"
MANIFEST_FILENAME = ".workspace-model.json"
_HUGGINGFACE_METADATA_DIR = Path(".cache/huggingface")
_MANIFEST_SCHEMA = 1
_NAME = re.compile(r"[a-z0-9][a-z0-9-]*")
_REVISION = re.compile(r"[0-9a-f]{40}")


class ArtifactError(RuntimeError):
    """Base error for a workspace model artifact."""


class ArtifactConflictError(ArtifactError):
    """An existing target does not contain the declared artifact."""


class ArtifactDownloadError(ArtifactError):
    """A download failed before an artifact could be published."""


class ArtifactState(StrEnum):
    """Durable state of an artifact target."""

    MISSING = auto()
    READY = auto()
    INCOMPLETE = auto()
    CONFLICT = auto()


@dataclass(frozen=True)
class ArtifactManifest:
    """Identity stored inside one atomically published artifact directory."""

    schema: int
    name: str
    repo: str
    revision: str


@dataclass(frozen=True)
class ArtifactStatus:
    """Read-only status of one resolved artifact target."""

    state: ArtifactState
    path: Path
    manifest: ArtifactManifest | None = None
    detail: str | None = None

    @property
    def ready(self) -> bool:
        """Return whether the complete declared artifact is published."""

        return self.state is ArtifactState.READY


class Downloader(Protocol):
    """Snapshot downloader accepted by :meth:`Artifact.ensure`."""

    def __call__(
        self,
        *,
        repo_id: str,
        revision: str,
        local_dir: str,
        cache_dir: str | None,
        local_files_only: bool,
    ) -> str | PathLike[str]: ...


@dataclass(frozen=True)
class Artifact:
    """Immutable logical name, Hub repository, and pinned commit declaration."""

    name: str
    repo: str
    revision: str

    @classmethod
    def custom(cls, prefix: str, repo: str, revision: str) -> Artifact:
        """Declare a pinned custom repo without sharing a path with another repo."""

        if not isinstance(prefix, str) or _NAME.fullmatch(prefix) is None:
            raise ValueError(
                "artifact custom prefix must contain lowercase letters, digits, and hyphens."
            )
        if not isinstance(repo, str):
            raise ValueError("artifact repo must be a non-empty 'owner/name' id.")
        repo_digest = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:12]
        return cls(f"{prefix}-custom-{repo_digest}", repo, revision)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME.fullmatch(self.name) is None:
            raise ValueError(
                "artifact name must contain lowercase letters, digits, and hyphens."
            )
        if (
            not isinstance(self.repo, str)
            or self.repo != self.repo.strip()
            or self.repo.count("/") != 1
            or any(not segment for segment in self.repo.split("/"))
        ):
            raise ValueError("artifact repo must be a non-empty 'owner/name' id.")
        if not isinstance(self.revision, str) or _REVISION.fullmatch(self.revision) is None:
            raise ValueError(
                "artifact revision must be a lowercase 40-character commit hash."
            )

    @property
    def manifest(self) -> ArtifactManifest:
        """Return the canonical ready-manifest identity."""

        return ArtifactManifest(
            schema=_MANIFEST_SCHEMA,
            name=self.name,
            repo=self.repo,
            revision=self.revision,
        )

    def path(
        self,
        *,
        root: str | PathLike[str] | None = None,
        path: str | PathLike[str] | None = None,
    ) -> Path:
        """Purely resolve the canonical or explicitly overridden target path."""

        if root is not None and path is not None:
            raise TypeError("artifact root and explicit path cannot both be passed.")
        if path is not None:
            return Path(path).expanduser().resolve()
        base = models_home() if root is None else Path(root).expanduser().resolve()
        return base / self.name / self.revision

    def status(
        self,
        *,
        root: str | PathLike[str] | None = None,
        path: str | PathLike[str] | None = None,
    ) -> ArtifactStatus:
        """Inspect one target without creating paths, downloading, or loading a model."""

        target = self.path(root=root, path=path)
        if not target.exists():
            return ArtifactStatus(ArtifactState.MISSING, target)
        if not target.is_dir():
            return ArtifactStatus(
                ArtifactState.CONFLICT,
                target,
                detail="artifact target exists but is not a directory.",
            )
        manifest_path = target / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return ArtifactStatus(
                ArtifactState.INCOMPLETE,
                target,
                detail=f"artifact target has no {MANIFEST_FILENAME} ready manifest.",
            )
        try:
            manifest = _load_manifest(manifest_path)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return ArtifactStatus(
                ArtifactState.INCOMPLETE,
                target,
                detail=f"artifact ready manifest is invalid: {exc}",
            )
        if manifest != self.manifest:
            return ArtifactStatus(
                ArtifactState.CONFLICT,
                target,
                manifest=manifest,
                detail=(
                    "artifact manifest identity differs from the declaration: "
                    f"expected {self.manifest!r}, observed {manifest!r}."
                ),
            )
        if not _has_payload(target):
            return ArtifactStatus(
                ArtifactState.INCOMPLETE,
                target,
                manifest=manifest,
                detail="artifact target contains a ready manifest but no model payload.",
            )
        return ArtifactStatus(ArtifactState.READY, target, manifest=manifest)

    def ensure(
        self,
        *,
        root: str | PathLike[str] | None = None,
        path: str | PathLike[str] | None = None,
        cache_dir: str | PathLike[str] | None = None,
        local_files_only: bool = False,
        downloader: Downloader | None = None,
    ) -> Path:
        """Return a ready local snapshot, downloading and publishing it if missing."""

        if not isinstance(local_files_only, bool):
            raise TypeError("local_files_only must be a boolean.")
        target = self.path(root=root, path=path)
        initial = self.status(path=target)
        if initial.ready:
            return target
        if initial.state is not ArtifactState.MISSING:
            raise ArtifactConflictError(_status_error(initial))

        target.parent.mkdir(parents=True, exist_ok=True)
        lock_path = target.with_name(f".{target.name}.lock")
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            current = self.status(path=target)
            if current.ready:
                return target
            if current.state is not ArtifactState.MISSING:
                raise ArtifactConflictError(_status_error(current))
            _remove_stale_downloads(target)
            return self._download(
                target,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                downloader=_huggingface_download if downloader is None else downloader,
            )
        finally:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def _download(
        self,
        target: Path,
        *,
        cache_dir: str | PathLike[str] | None,
        local_files_only: bool,
        downloader: Downloader,
    ) -> Path:
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{target.name}.download-",
                dir=target.parent,
            )
        )
        resolved_cache = (
            None if cache_dir is None else str(Path(cache_dir).expanduser().resolve())
        )
        try:
            downloader(
                repo_id=self.repo,
                revision=self.revision,
                local_dir=str(staging),
                cache_dir=resolved_cache,
                local_files_only=local_files_only,
            )
            _remove_download_metadata(staging)
            if not _has_payload(staging):
                raise ArtifactDownloadError(
                    f"downloader produced no model payload for artifact {self.name!r}."
                )
            _write_manifest(staging / MANIFEST_FILENAME, self.manifest)
            os.replace(staging, target)
            published = self.status(path=target)
            if not published.ready:
                raise ArtifactDownloadError(
                    f"published artifact {self.name!r} is not ready: {_status_error(published)}"
                )
            return target
        except ImportError:
            raise
        except Exception as exc:
            mode = "offline" if local_files_only else "online"
            raise ArtifactDownloadError(
                f"failed to ensure {mode} artifact {self.name!r} "
                f"({self.repo}@{self.revision}): {exc}"
            ) from exc
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def models_home() -> Path:
    """Purely resolve the canonical model publication root."""

    value = os.environ.get(MODELS_HOME_ENV)
    if value is not None:
        if not value:
            raise ValueError(f"{MODELS_HOME_ENV} must not be empty.")
        return Path(value).expanduser().resolve()
    return static_home() / "models"


def _huggingface_download(
    *,
    repo_id: str,
    revision: str,
    local_dir: str,
    cache_dir: str | None,
    local_files_only: bool,
) -> str:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading workspace model artifacts requires huggingface-hub."
        ) from exc
    snapshot = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    shutil.copytree(snapshot, local_dir, dirs_exist_ok=True)
    return local_dir


def _load_manifest(path: Path) -> ArtifactManifest:
    with path.open(encoding="utf-8") as stream:
        value: Any = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError("manifest must be a JSON object.")
    expected = {"schema", "name", "repo", "revision"}
    if set(value) != expected:
        raise ValueError(f"manifest fields must be exactly {sorted(expected)!r}.")
    schema = value["schema"]
    name = value["name"]
    repo = value["repo"]
    revision = value["revision"]
    if isinstance(schema, bool) or not isinstance(schema, int):
        raise TypeError("manifest schema must be an integer.")
    if not all(isinstance(item, str) for item in (name, repo, revision)):
        raise TypeError("manifest name, repo, and revision must be strings.")
    return ArtifactManifest(schema, name, repo, revision)


def _write_manifest(path: Path, manifest: ArtifactManifest) -> None:
    encoded = json.dumps(
        asdict(manifest),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _has_payload(path: Path) -> bool:
    for item in path.iterdir():
        if item.name == MANIFEST_FILENAME:
            continue
        if (
            item.name == _HUGGINGFACE_METADATA_DIR.parts[0]
            and item.is_dir()
            and not item.is_symlink()
            and all(
                child.name == _HUGGINGFACE_METADATA_DIR.parts[1]
                for child in item.iterdir()
            )
        ):
            continue
        return True
    return False


def _remove_download_metadata(path: Path) -> None:
    cache = path / _HUGGINGFACE_METADATA_DIR.parts[0]
    if not cache.is_dir() or cache.is_symlink():
        return
    metadata = path / _HUGGINGFACE_METADATA_DIR
    if metadata.is_dir() and not metadata.is_symlink():
        shutil.rmtree(metadata)
    elif metadata.exists() or metadata.is_symlink():
        metadata.unlink()
    with suppress(OSError):
        cache.rmdir()


def _remove_stale_downloads(target: Path) -> None:
    prefix = f".{target.name}.download-"
    for path in target.parent.iterdir():
        if not path.name.startswith(prefix):
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()


def _status_error(status: ArtifactStatus) -> str:
    detail = status.detail or "artifact is not ready."
    return f"{status.path}: {detail}"


QWEN_TTS = Artifact(
    "qwen3-tts-customvoice",
    "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    "0c0e3051f131929182e2c023b9537f8b1c68adfe",
)
QWEN_TRANSLATION = Artifact(
    "qwen3-0-6b",
    "Qwen/Qwen3-0.6B",
    "c1899de289a04d12100db370d81485cdf75e47ca",
)
COSYVOICE2 = Artifact(
    "cosyvoice2-0-5b",
    "FunAudioLLM/CosyVoice2-0.5B",
    "eec1ae6c79877dbd9379285cf8789c9e0879293d",
)
COSYVOICE3 = Artifact(
    "cosyvoice3-0-5b-2512",
    "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
    "29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
)
SPARK_TTS = Artifact(
    "spark-tts-0-5b",
    "SparkAudio/Spark-TTS-0.5B",
    "642071559bfc6346c2359d19dcb6be3f9dd8a05d",
)
BICODEC = Artifact(
    "bicodec",
    "SparkAudio/Spark-TTS-0.5B",
    "642071559bfc6346c2359d19dcb6be3f9dd8a05d",
)
LONGCAT_AUDIO_CODEC = Artifact(
    "longcat-audio-codec",
    "meituan-longcat/LongCat-Audio-Codec",
    "5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
)
GLM4_VOICE_TOKENIZER = Artifact(
    "glm4-voice-tokenizer",
    "zai-org/glm-4-voice-tokenizer",
    "a5f2404e63c84e92f5238908e1706316324ebafa",
)
MOSS_TTS = Artifact(
    "moss-tts-v1-5",
    "OpenMOSS-Team/MOSS-TTS-v1.5",
    "cdd3b911b1585e3f2dbc7775ef10f9926f58850a",
)
MOSS_AUDIO_TOKENIZER = Artifact(
    "moss-audio-tokenizer",
    "OpenMOSS-Team/MOSS-Audio-Tokenizer",
    "3cd226ba2947efa357ef453bcad111b6eafba782",
)
WMT19_GEC = Artifact(
    "wmt19-gec",
    "shibing624/mengzi-t5-base-chinese-correction",
    "e770b823df9e3ca89759f45685e5ed248236dcfb",
)
WMT19_COLA = Artifact(
    "wmt19-cola",
    "textattack/roberta-base-CoLA",
    "3ccf3a400f2fa75ff257eac171047603ffbe84f1",
)
WMT19_BICLEANER = Artifact(
    "wmt19-bicleaner-en-zh",
    "bitextor/bicleaner-ai-full-en-zh",
    "7bed823cb30402e331d3d653b3898bbc1b38a386",
)


__all__ = [
    "BICODEC",
    "COSYVOICE2",
    "COSYVOICE3",
    "GLM4_VOICE_TOKENIZER",
    "LONGCAT_AUDIO_CODEC",
    "MANIFEST_FILENAME",
    "MODELS_HOME_ENV",
    "MOSS_AUDIO_TOKENIZER",
    "MOSS_TTS",
    "QWEN_TTS",
    "QWEN_TRANSLATION",
    "SPARK_TTS",
    "WMT19_COLA",
    "WMT19_BICLEANER",
    "WMT19_GEC",
    "Artifact",
    "ArtifactConflictError",
    "ArtifactDownloadError",
    "ArtifactError",
    "ArtifactManifest",
    "ArtifactState",
    "ArtifactStatus",
    "Downloader",
    "models_home",
]
