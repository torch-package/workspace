"""Codec BPE training defaults and artifact naming."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_CODEC_NAME = "longcat"
DEFAULT_VOCAB_SIZE = 100_000
DEFAULT_MIN_FREQUENCY = 0
DEFAULT_MAX_TOKEN_LENGTH = None
DEFAULT_CODEBOOK_SIZES = (8192,)


@dataclass(frozen=True)
class CodecBPEConfig:
    """Parameters that identify one prepared CodecBPE artifact."""

    codec_name: str = DEFAULT_CODEC_NAME
    vocab_size: int = DEFAULT_VOCAB_SIZE
    min_frequency: int = DEFAULT_MIN_FREQUENCY
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH
    codebook_sizes: tuple[int, ...] = DEFAULT_CODEBOOK_SIZES
    sample_limit: int | None = None

    def __post_init__(self) -> None:
        _path_segment("codec_name", self.codec_name)
        _integer("vocab_size", self.vocab_size, minimum=1)
        _integer("min_frequency", self.min_frequency, minimum=0)
        if self.max_token_length is not None:
            _integer("max_token_length", self.max_token_length, minimum=1)
        if not isinstance(self.codebook_sizes, tuple):
            raise TypeError("codebook_sizes must be a tuple of positive integers.")
        if not self.codebook_sizes:
            raise ValueError("codebook_sizes must not be empty.")
        for size in self.codebook_sizes:
            _integer("codebook_sizes item", size, minimum=1)
        if self.sample_limit is not None:
            _integer("sample_limit", self.sample_limit, minimum=1)

    @property
    def name(self) -> str:
        """Return the parameter-only leaf name used in logical asset trees."""

        name = artifact_name(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            max_token_length=self.max_token_length,
            codebook_sizes=self.codebook_sizes,
        )
        if self.sample_limit is None:
            return name
        return f"{name}_samples_{self.sample_limit}"

    @property
    def path(self) -> Path:
        """Return the artifact path relative to the configured BPE root."""

        return Path(self.codec_name) / self.name


def artifact_name(
    *,
    vocab_size: int,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH,
    codebook_sizes: tuple[int, ...],
) -> str:
    """Return the directory name for one codec BPE training configuration."""

    vocab = f"{vocab_size // 1000}k" if vocab_size % 1000 == 0 else str(vocab_size)
    codebooks = "x".join(str(size) for size in codebook_sizes)
    maxlen = "none" if max_token_length is None else str(max_token_length)
    return f"vocab_{vocab}_minfreq_{min_frequency}_maxlen_{maxlen}_codes_{codebooks}"


def artifact_path(
    *,
    codec_name: str = DEFAULT_CODEC_NAME,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = DEFAULT_MIN_FREQUENCY,
    max_token_length: int | None = DEFAULT_MAX_TOKEN_LENGTH,
    codebook_sizes: tuple[int, ...] = DEFAULT_CODEBOOK_SIZES,
    sample_limit: int | None = None,
) -> Path:
    """Return the artifact path relative to the BPE root."""

    config = CodecBPEConfig(
        codec_name=codec_name,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_token_length=max_token_length,
        codebook_sizes=codebook_sizes,
        sample_limit=sample_limit,
    )
    return config.path


def _path_segment(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\0" in value:
        raise ValueError(f"{name} must be one non-empty path segment.")


def _integer(name: str, value: object, *, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")


DEFAULT_CONFIG = CodecBPEConfig()
CONFIGS = tuple(
    CodecBPEConfig(vocab_size=vocab_size)
    for vocab_size in (DEFAULT_VOCAB_SIZE, 10_000, 1_000)
)
DEFAULT_ARTIFACT = DEFAULT_CONFIG.path
