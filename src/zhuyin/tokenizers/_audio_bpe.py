"""Shared private loading path for audio-token BPE implementations."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anytrain.audio.bpe import CodecBPE, CodecBPETrainerSpec

    from .audio_bpe import Artifact


def load(
    artifact: Artifact,
    *,
    codec_bpe: type[CodecBPE],
    root: str | PathLike[str] | None = None,
    source: Mapping[str, object] | None = None,
    trainer: CodecBPETrainerSpec | None = None,
) -> CodecBPE:
    """Validate and load one artifact through a selected implementation."""

    artifact_dir = artifact.path(root=root)
    manifest = artifact.validate_manifest(
        artifact_dir,
        source=source,
        trainer=trainer,
    )
    bpe = codec_bpe.from_pretrained(artifact_dir)
    if tuple(bpe.codebook_sizes) != artifact.codebook_sizes:
        raise ValueError("audio BPE state codebook sizes do not match the artifact.")
    actual_vocab_size = manifest["artifact"]["actual_vocab_size"]
    if isinstance(actual_vocab_size, bool) or not isinstance(actual_vocab_size, int):
        raise TypeError("manifest actual_vocab_size must be an integer.")
    if actual_vocab_size < 1:
        raise ValueError("manifest actual_vocab_size must be at least 1.")
    if bpe.vocab_size != actual_vocab_size:
        raise ValueError("audio BPE state vocabulary does not match the manifest.")
    return bpe


__all__ = ["load"]
