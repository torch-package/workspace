"""Workspace model-artifact-backed audio tokenizer provider factories."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anydataset.provider import (
    AudioTokenizerProvider,
    AudioTokenizerSpec,
    PinnedAudioTokenizerFactory,
)
from anydataset.types import AudioView

from zhuyin.models import BICODEC, GLM4_VOICE_TOKENIZER, LONGCAT_AUDIO_CODEC, Artifact

_GLM4_SOURCE_ROOT_ENV = "GLM4_VOICE_SOURCE_ROOT"


@dataclass(frozen=True)
class ArtifactAudioTokenizerFactory:
    """Validate shared semantics, ensure weights, and load from the local artifact."""

    descriptor: PinnedAudioTokenizerFactory
    artifact: Artifact
    non_blocking: bool = False

    @property
    def preset(self) -> str:
        return self.descriptor.preset

    def __post_init__(self) -> None:
        if self.descriptor.artifact != self.artifact.repo:
            raise ValueError("audio tokenizer descriptor and model repo must match.")
        if not isinstance(self.non_blocking, bool):
            raise TypeError("audio tokenizer non_blocking must be a bool.")

    @property
    def provider_id(self) -> str:
        return self.descriptor.provider_id

    @property
    def output(self) -> AudioView:
        return self.descriptor.output

    @property
    def spec(self) -> AudioTokenizerSpec:
        return self.descriptor.spec

    def __call__(self, device: str) -> AudioTokenizerProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("audio tokenizer device must be a non-empty string.")
        code_spec, identity = self._validated_contract()
        source = self.artifact.ensure()

        if self.descriptor.preset == "bicodec":
            from anytrain.audio.codec.bicodec.codec import BiCodec
            from anytrain.audio.codec.bicodec.tokenizer import represent_tokenizer

            bicodec_options: dict[str, Any] = {
                "model_dir": source,
                "revision": self.artifact.revision,
                "device": device,
                "local_files_only": True,
                "non_blocking": self.non_blocking,
            }
            backend = BiCodec.from_pretrained(**bicodec_options)
        elif self.descriptor.preset == "longcat":
            from anytrain.audio.codec.longcat.codec import LongCat
            from anytrain.audio.codec.longcat.tokenizer import represent_tokenizer

            backend = LongCat.from_pretrained(
                cache_dir=_longcat_runtime_dir(source, self.artifact),
                revision=self.artifact.revision,
                device=device,
                local_files_only=True,
            )
        elif self.descriptor.preset == "glm4":
            source_root = os.environ.get(_GLM4_SOURCE_ROOT_ENV)
            if not source_root:
                raise RuntimeError(
                    "GLM-4 online tokenization requires GLM4_VOICE_SOURCE_ROOT "
                    "for its source-code runtime checkout."
                )
            from anytrain.audio.codec.glm4.codec import GLM4Tokenizer
            from anytrain.audio.codec.glm4.tokenizer import represent_tokenizer

            backend = GLM4Tokenizer.from_pretrained(
                source_root=source_root,
                model_name_or_path=source,
                revision=self.artifact.revision,
                device=device,
                local_files_only=True,
            )
        else:
            raise ValueError(
                f"unsupported workspace audio tokenizer {self.descriptor.preset!r}."
            )
        tokenizer = represent_tokenizer(backend, code_spec, identity)
        return AudioTokenizerProvider(tokenizer, self.descriptor.output)

    def _validated_contract(self) -> tuple[Any, Any]:
        try:
            from anytrain.audio.codec import (
                audio_backend_identity,
                audio_spec,
            )
        except ImportError as exc:
            raise ImportError(
                f"Producing {self.descriptor.preset!r} audio tokens requires "
                "AnyTrain's audio tokenizer runtime."
            ) from exc

        identity = audio_backend_identity(self.descriptor.preset)
        observed_identity = (
            identity.preset,
            identity.artifact,
            identity.revision,
        )
        expected_identity = (
            self.descriptor.preset,
            self.descriptor.artifact,
            self.descriptor.revision,
        )
        if observed_identity != expected_identity:
            raise RuntimeError(
                f"Registered {self.descriptor.preset!r} audio tokenizer identity "
                f"does not match the pinned contract: expected {expected_identity!r}, "
                f"got {observed_identity!r}."
            )
        code_spec = audio_spec(self.descriptor.preset)
        observed_spec = AudioTokenizerSpec.from_code_spec(code_spec)
        if observed_spec != self.descriptor.spec:
            raise RuntimeError(
                f"Registered {self.descriptor.preset!r} audio tokenizer spec does "
                f"not match the pinned contract: expected {self.descriptor.spec!r}, "
                f"got {observed_spec!r}."
            )
        return code_spec, identity


@dataclass(frozen=True)
class RegistryAudioTokenizerFactory:
    """Load a pinned backend whose assets are owned by the AnyTrain registry."""

    descriptor: PinnedAudioTokenizerFactory

    @property
    def preset(self) -> str:
        return self.descriptor.preset

    @property
    def provider_id(self) -> str:
        return self.descriptor.provider_id

    @property
    def output(self) -> AudioView:
        return self.descriptor.output

    @property
    def spec(self) -> AudioTokenizerSpec:
        return self.descriptor.spec

    def __call__(self, device: str) -> AudioTokenizerProvider:
        return self.descriptor(device)


def artifact_audio_tokenizer_factory(
    descriptor: PinnedAudioTokenizerFactory,
) -> ArtifactAudioTokenizerFactory:
    """Bind one published descriptor to its workspace artifact declaration."""
    return ArtifactAudioTokenizerFactory(descriptor, _artifact(descriptor))


def audio_tokenizer_runtime_factory(
    descriptor: PinnedAudioTokenizerFactory,
    *,
    non_blocking: bool = False,
) -> ArtifactAudioTokenizerFactory | RegistryAudioTokenizerFactory:
    """Bind a descriptor to the workspace or registry-owned asset loader."""

    if descriptor.preset == "dac":
        if non_blocking:
            raise ValueError("non_blocking is only supported by the BiCodec runtime.")
        return RegistryAudioTokenizerFactory(descriptor)
    if non_blocking and descriptor.preset != "bicodec":
        raise ValueError("non_blocking is only supported by the BiCodec runtime.")
    return ArtifactAudioTokenizerFactory(descriptor, _artifact(descriptor), non_blocking)


def _artifact(descriptor: PinnedAudioTokenizerFactory) -> Artifact:
    artifacts = {
        "bicodec": BICODEC,
        "glm4": GLM4_VOICE_TOKENIZER,
        "longcat": LONGCAT_AUDIO_CODEC,
    }
    try:
        return artifacts[descriptor.preset]
    except KeyError as exc:
        raise ValueError(
            f"unsupported workspace audio tokenizer {descriptor.preset!r}."
        ) from exc


def _longcat_runtime_dir(source: Path, artifact: Artifact) -> Path:
    """Prepare LongCat's mutable configs beside, never inside, the artifact."""

    checkpoints = source / "ckpts"
    if not checkpoints.is_dir():
        raise FileNotFoundError(
            f"LongCat artifact checkpoint directory does not exist: {checkpoints}"
        )
    from anytrain.env import anytrain_home

    source_digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:12]
    root = (
        anytrain_home()
        / "workspace-model-runtime"
        / artifact.name
        / artifact.revision
        / source_digest
    )
    root.mkdir(parents=True, exist_ok=True)
    link = root / "ckpts"
    try:
        link.symlink_to(checkpoints.resolve(), target_is_directory=True)
    except FileExistsError:
        if not link.is_symlink() or link.resolve() != checkpoints.resolve():
            raise RuntimeError(
                f"LongCat runtime checkpoint link conflicts with its artifact: {link}"
            ) from None
    return root


__all__ = [
    "ArtifactAudioTokenizerFactory",
    "RegistryAudioTokenizerFactory",
    "artifact_audio_tokenizer_factory",
    "audio_tokenizer_runtime_factory",
]
