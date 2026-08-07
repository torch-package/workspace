"""Public entrances for workspace-published audio tokenizer artifacts."""

from __future__ import annotations

from os import PathLike
from typing import TYPE_CHECKING

from . import _audio_tokenizers
from .tokenizers import codec_bpe as _codec_bpe
from .tokenizers._codec_bpe_artifact import (
    DEFAULT_CODEBOOK_SIZES,
    DEFAULT_MAX_TOKEN_LENGTH,
    DEFAULT_MIN_FREQUENCY,
    DEFAULT_VOCAB_SIZE,
)

if TYPE_CHECKING:
    from anytrain.audio.bpe import CodecBPE


def bpe(
    codec: str,
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH,
    codebook_sizes: tuple[int, ...] = DEFAULT_CODEBOOK_SIZES,
    sample_limit: int | None = None,
    root: str | PathLike[str] | None = None,
) -> CodecBPE:
    """Load one prepared BPE artifact for a named audio tokenizer codec."""

    path = _audio_tokenizers.bpe_path(
        codec,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_token_length=max_token_length,
        codebook_sizes=codebook_sizes,
        sample_limit=sample_limit,
        root=root,
    )
    return _codec_bpe.codec_bpe(path)


__all__ = ["bpe"]
