"""Shared resolution for public audio tokenizer entrances and observers."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from .tokenizers._codec_bpe_artifact import (
    DEFAULT_CODEBOOK_SIZES,
    DEFAULT_CODEC_NAME,
    DEFAULT_MAX_TOKEN_LENGTH,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_VOCAB_SIZE,
    CodecBPEConfig,
)
from .tokenizers.codec_bpe import codec_bpe_path

_CODECS = (DEFAULT_CODEC_NAME,)


def bpe_path(
    codec: str,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH,
    codebook_sizes: tuple[int, ...] = DEFAULT_CODEBOOK_SIZES,
    sample_limit: int | None = None,
    root: str | PathLike[str] | None = None,
) -> Path:
    """Resolve one supported codec BPE artifact without loading it."""

    if not isinstance(codec, str):
        raise TypeError("Audio tokenizer codec must be a string.")
    if codec not in _CODECS:
        available = ", ".join(_CODECS)
        raise ValueError(
            f"Unsupported audio tokenizer codec {codec!r}; available codecs: {available}."
        )

    config = CodecBPEConfig(
        codec_name=codec,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_token_length=max_token_length,
        codebook_sizes=codebook_sizes,
        sample_limit=sample_limit,
    )
    return codec_bpe_path(root=root, artifact=config.path)


__all__ = ["bpe_path"]
