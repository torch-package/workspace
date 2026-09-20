"""Read-only source identity and committed feature-index helpers."""

from __future__ import annotations

from pathlib import Path

from anytrain.audio.codec.shards import index_bytes


def dataset_sample_id(dataset: object, index: int) -> str:
    method = getattr(dataset, "sample_id", None)
    if not callable(method):
        raise TypeError("pre-VQ source dataset must expose sample_id().")
    value = method(index)
    if not isinstance(value, str) or not value:
        raise ValueError("pre-VQ source sample_id() must return a non-empty string.")
    return value


def index_count(path: Path) -> int:
    return index_bytes(path).count(b"\n")


def close(value: object) -> None:
    close_method = getattr(value, "close", None)
    if callable(close_method):
        close_method()
