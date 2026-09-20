"""Canonical atomic report I/O shared by workspace workflows."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def write_json(path: str | Path, value: Any) -> None:
    """Atomically publish one deterministic, strict JSON report."""

    encoded = (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    _write_text(Path(path), encoded)


def write_jsonl(path: str | Path, values: Iterable[Any]) -> None:
    """Atomically publish deterministic, strict JSON Lines records."""

    encoded = "".join(
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for value in values
    )
    _write_text(Path(path), encoded)


def write_bytes(path: str | Path, value: bytes) -> None:
    """Atomically publish one durable binary sidecar."""

    if not isinstance(value, bytes):
        raise TypeError("binary sidecar value must be bytes")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        _fsync_directory(output.parent)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_text(output: Path, encoded: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
        _fsync_directory(output.parent)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


__all__ = ["write_bytes", "write_json", "write_jsonl"]


def print_event(value: Mapping[str, object]) -> None:
    """Flush one strict JSON progress event to stdout."""
    print(json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True), flush=True)
